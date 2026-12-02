"""Cross-encoder reranker backed by sentence-transformers."""
from __future__ import annotations

import inspect
import logging
import threading
import time
from typing import Any, Literal, Sequence

import numpy as np

logger = logging.getLogger("coordinator.rerank.cross_encoder")

NormalizationMode = Literal["sigmoid", "minmax"]


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid mapping logits to (0, 1)."""
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _minmax(logits: np.ndarray) -> np.ndarray:
    """Normalize logits into [0, 1] within a single call.

    Note:
        Min-max scores are relative to the passages in a single ``score()`` call
        and are **not comparable across different queries**. When all logits in
        a call are identical (zero spread), returns 0.5 for every passage.
    """
    lo = float(np.min(logits))
    hi = float(np.max(logits))
    span = hi - lo
    if span <= 1e-12:
        return np.full_like(logits, 0.5, dtype=np.float64)
    return (logits - lo) / span


class CrossEncoderReranker:
    """Lazy-loading cross-encoder reranker producing scores in [0, 1].

    Implements the ``Reranker`` protocol using ``sentence_transformers.CrossEncoder``.
    """

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 512,
        normalization: NormalizationMode = "sigmoid",
        *,
        local_files_only: bool = True,
        cache_dir: str | None = None,
        _model_instance: Any | None = None,
    ) -> None:
        """Configure the reranker without loading model weights yet.

        Args:
            model: Hugging Face model ID or local filesystem path.
            device: Torch device string (e.g. ``"cpu"``, ``"cuda"``).
            batch_size: Inference batch size passed to ``CrossEncoder.predict``.
            max_length: Maximum token sequence length for truncation.
            normalization: Score normalization mode (``"sigmoid"`` or ``"minmax"``).
                Note that ``"minmax"`` scores are normalized within each call and
                are not comparable across queries.
            local_files_only: If True, never make network calls when loading weights.
            cache_dir: Optional local cache directory for Hugging Face models.
            _model_instance: Optional pre-built model (or test stub) injected directly.
        """
        if normalization not in ("sigmoid", "minmax"):
            raise ValueError(
                f"Unsupported normalization mode {normalization!r}; "
                "expected 'sigmoid' or 'minmax'."
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if max_length < 16:
            raise ValueError(f"max_length must be >= 16, got {max_length}")

        self.model_name: str = model
        self.name: str = f"cross_encoder:{model}"
        self.device: str = device
        self.batch_size: int = batch_size
        self.max_length: int = max_length
        self.normalization: NormalizationMode = normalization
        self.local_files_only: bool = local_files_only
        self.cache_dir: str | None = cache_dir

        self._model: Any | None = _model_instance
        self._load_lock = threading.Lock()
        self._identity_activation: Any | None = None

    def _load_model(self) -> Any:
        """Instantiate ``sentence_transformers.CrossEncoder`` from local cache."""
        from sentence_transformers import CrossEncoder

        sig_params = set(inspect.signature(CrossEncoder.__init__).parameters)
        kwargs: dict[str, Any] = {
            "max_length": self.max_length,
            "device": self.device,
        }

        if "local_files_only" in sig_params:
            kwargs["local_files_only"] = self.local_files_only
        else:
            kwargs["automodel_args"] = {"local_files_only": self.local_files_only}
            kwargs["tokenizer_args"] = {"local_files_only": self.local_files_only}

        if self.cache_dir is not None:
            if "cache_dir" in sig_params:
                kwargs["cache_dir"] = self.cache_dir
            else:
                kwargs.setdefault("automodel_args", {})["cache_dir"] = self.cache_dir
                kwargs.setdefault("tokenizer_args", {})["cache_dir"] = self.cache_dir

        return CrossEncoder(self.model_name, **kwargs)

    def _ensure_loaded(self) -> Any:
        """Lazily load the model once in a thread-safe manner and log load time."""
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                t0 = time.perf_counter()
                self._model = self._load_model()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded CrossEncoder reranker '%s' on device '%s' in %.1f ms",
                    self.model_name,
                    self.device,
                    elapsed_ms,
                )
        return self._model

    def _predict_logits(self, model: Any, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Run model prediction and return a 1-D float64 array of raw logits."""
        predict_fn = model.predict
        sig_params = set(inspect.signature(predict_fn).parameters)

        call_kwargs: dict[str, Any] = {}
        if "batch_size" in sig_params:
            call_kwargs["batch_size"] = self.batch_size
        if "show_progress_bar" in sig_params:
            call_kwargs["show_progress_bar"] = False
        if "activation_fct" in sig_params:
            if self._identity_activation is None:
                try:
                    import torch

                    self._identity_activation = torch.nn.Identity()
                except Exception:
                    self._identity_activation = lambda x: x
            call_kwargs["activation_fct"] = self._identity_activation

        raw = predict_fn(pairs, **call_kwargs)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim != 1:
            raise ValueError(
                f"Expected 1-D logits from CrossEncoder.predict, got shape {arr.shape}"
            )

        if arr.shape[0] != len(pairs):
            raise ValueError(
                f"CrossEncoder.predict returned {arr.shape[0]} scores for "
                f"{len(pairs)} pairs"
            )
        return arr

    def _normalize(self, logits: np.ndarray) -> np.ndarray:
        """Map raw logits to [0, 1] using the configured normalization mode."""
        if self.normalization == "sigmoid":
            return _sigmoid(logits)
        return _minmax(logits)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Score each (query, passage) pair and return values in [0, 1].

        Duplicate passages within a single call are cached by ``hash(text)`` so
        they are only evaluated once by the underlying model.

        Args:
            query: User query string.
            passages: Sequence of candidate passage strings.

        Returns:
            List of float scores in ``[0, 1]`` aligned with ``passages``.

        Raises:
            TypeError: If ``query`` or any element in ``passages`` is not a ``str``.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__}")
        if isinstance(passages, (str, bytes)):
            raise TypeError("passages must be a sequence of str, not a single str/bytes")

        passage_list = list(passages)
        if not passage_list:
            return []

        for idx, passage in enumerate(passage_list):
            if not isinstance(passage, str):
                raise TypeError(
                    f"passages[{idx}] must be str, got {type(passage).__name__}"
                )

        # Per-call deduplication keyed by hash(text) so duplicate chunks are
        # scored once without retaining a global cross-query cache.
        unique_hashes: list[int] = []
        unique_passages: list[str] = []
        seen: set[int] = set()
        passage_hashes: list[int] = []

        for text in passage_list:
            text_hash = hash(text)
            passage_hashes.append(text_hash)
            if text_hash not in seen:
                seen.add(text_hash)
                unique_hashes.append(text_hash)
                unique_passages.append(text)

        model = self._ensure_loaded()
        pairs = [(query, text) for text in unique_passages]
        logits = self._predict_logits(model, pairs)
        normalized = self._normalize(logits)

        score_cache: dict[int, float] = {
            text_hash: float(score)
            for text_hash, score in zip(unique_hashes, normalized)
        }
        return [score_cache[text_hash] for text_hash in passage_hashes]