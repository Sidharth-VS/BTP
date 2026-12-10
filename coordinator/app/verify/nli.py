"""NLI cross-encoder wrapper for contradiction and entailment verification."""
from __future__ import annotations

import inspect
import logging
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np

logger = logging.getLogger("coordinator.verify.nli")

CANONICAL_NLI_LABELS: tuple[str, str, str] = ("contradiction", "entailment", "neutral")


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax for a 2-D float64 array of logits."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    denom = np.sum(exp_vals, axis=-1, keepdims=True)
    return exp_vals / denom


def _resolve_label_mapping(model: Any) -> dict[str, int]:
    """Read ``id2label`` from a Hugging Face / Sentence-Transformers model config.

    Supports both ``model.model.config.id2label`` (Sentence-Transformers
    ``CrossEncoder``) and ``model.config.id2label`` (lightweight test stubs),
    accepting either ``int`` or numeric ``str`` keys and arbitrary label casing.

    Returns:
        Mapping from canonical label name (``contradiction``, ``entailment``,
        ``neutral``) to its logit column index.

    Raises:
        ValueError: If ``id2label`` is missing or lacks any canonical NLI label.
    """
    inner_model = getattr(model, "model", None)
    config = getattr(inner_model, "config", None) or getattr(model, "config", None)
    id2label = getattr(config, "id2label", None)

    if not isinstance(id2label, Mapping) or not id2label:
        raise ValueError(
            "NLI model config does not expose a non-empty 'id2label' mapping; "
            "cannot determine contradiction/entailment/neutral logit order safely."
        )

    label_to_idx: dict[str, int] = {}
    for raw_idx, raw_label in id2label.items():
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid non-integer id2label key {raw_idx!r} in NLI model config"
            ) from exc
        if idx < 0:
            raise ValueError(
                f"Invalid negative id2label index {idx} in NLI model config"
            )
        normalized = str(raw_label).strip().lower()
        if normalized in CANONICAL_NLI_LABELS:
            label_to_idx[normalized] = idx

    missing = [lbl for lbl in CANONICAL_NLI_LABELS if lbl not in label_to_idx]
    if missing:
        raise ValueError(
            f"NLI model id2label is missing canonical labels {missing}; "
            f"found id2label={dict(id2label)!r}"
        )

    return label_to_idx


class NLIModel:
    """Lazy-loading NLI cross-encoder producing softmax label probability dicts.

    Wraps ``sentence_transformers.CrossEncoder`` (defaulting to
    ``cross-encoder/nli-deberta-v3-base``) and maps output logits dynamically
    via ``id2label`` so label order is never hardcoded.
    """

    def __init__(
        self,
        model: str = "cross-encoder/nli-deberta-v3-base",
        device: str = "cpu",
        max_length: int = 384,
        batch_size: int = 32,
        *,
        local_files_only: bool = True,
        cache_dir: str | None = None,
        _model_instance: Any | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if max_length < 16:
            raise ValueError(f"max_length must be >= 16, got {max_length}")

        self.model_name: str = model
        self.name: str = f"nli:{model}"
        self.device: str = device
        self.max_length: int = max_length
        self.batch_size: int = batch_size
        self.local_files_only: bool = local_files_only
        self.cache_dir: str | None = cache_dir

        self._model: Any | None = _model_instance
        self._label_to_idx: dict[str, int] | None = (
            _resolve_label_mapping(_model_instance)
            if _model_instance is not None
            else None
        )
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

    def _ensure_loaded(self) -> tuple[Any, dict[str, int]]:
        """Lazily load model weights and resolve ``id2label`` once, thread-safely."""
        if self._model is not None and self._label_to_idx is not None:
            return self._model, self._label_to_idx

        with self._load_lock:
            if self._model is None:
                t0 = time.perf_counter()
                loaded = self._load_model()
                label_map = _resolve_label_mapping(loaded)
                self._model = loaded
                self._label_to_idx = label_map
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded NLI model '%s' on device '%s' in %.1f ms (labels=%s)",
                    self.model_name,
                    self.device,
                    elapsed_ms,
                    label_map,
                )
            elif self._label_to_idx is None:
                self._label_to_idx = _resolve_label_mapping(self._model)

        return self._model, self._label_to_idx

    def truncate_text(self, text: str, max_length: int | None = None) -> str:
        """Truncate ``text`` to at most ``max_length`` tokens.

        Uses the loaded model's tokenizer when available; falls back to
        whitespace-token truncation for stubs or before model load.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        limit = self.max_length if max_length is None else max_length
        if limit < 1:
            raise ValueError(f"max_length must be >= 1, got {limit}")
        if not text:
            return text

        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
            try:
                token_ids = tokenizer.encode(text, add_special_tokens=False)
                if len(token_ids) <= limit:
                    return text
                return str(
                    tokenizer.decode(token_ids[:limit], skip_special_tokens=True)
                ).strip()
            except Exception:
                # Fall back to whitespace splitting if a custom tokenizer lacks standard kwargs.
                pass

        words = text.split()
        if len(words) <= limit:
            return text
        return " ".join(words[:limit])

    def _predict_logits(self, model: Any, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Run raw-logit inference and return a 2-D float64 array of shape (N, C)."""
        predict_fn = model.predict
        sig_params = set(inspect.signature(predict_fn).parameters)

        call_kwargs: dict[str, Any] = {}
        if "batch_size" in sig_params:
            call_kwargs["batch_size"] = self.batch_size
        if "show_progress_bar" in sig_params:
            call_kwargs["show_progress_bar"] = False
        if "apply_softmax" in sig_params:
            call_kwargs["apply_softmax"] = False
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
        if arr.ndim == 1 and len(pairs) == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(
                f"Expected 2-D logits from NLI CrossEncoder.predict, got shape {arr.shape}"
            )

        if arr.shape[0] != len(pairs):
            raise ValueError(
                f"NLI CrossEncoder.predict returned {arr.shape[0]} rows for {len(pairs)} pairs"
            )
        return arr

    def predict(
        self, pairs: Sequence[tuple[str, str]]
    ) -> list[dict[str, float]]:
        """Score ``(premise, hypothesis)`` pairs and return softmax label probabilities.

        Args:
            pairs: Sequence of ``(premise, hypothesis)`` string pairs.

        Returns:
            List of dicts with keys ``"contradiction"``, ``"entailment"``, and
            ``"neutral"``, each summing to 1.0 (within floating-point tolerance).

        Raises:
            TypeError: If any pair is malformed or contains non-string text.
        """
        pair_list = list(pairs)
        if not pair_list:
            return []

        validated: list[tuple[str, str]] = []
        for idx, pair in enumerate(pair_list):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TypeError(
                    f"pairs[{idx}] must be a 2-tuple of (premise, hypothesis) strings"
                )
            premise, hypothesis = pair
            if not isinstance(premise, str) or not isinstance(hypothesis, str):
                raise TypeError(
                    f"pairs[{idx}] elements must be str, got "
                    f"({type(premise).__name__}, {type(hypothesis).__name__})"
                )
            validated.append((premise, hypothesis))

        model, label_to_idx = self._ensure_loaded()
        truncated_pairs = [
            (
                self.truncate_text(premise, self.max_length),
                self.truncate_text(hypothesis, self.max_length),
            )
            for premise, hypothesis in validated
        ]

        logits = self._predict_logits(model, truncated_pairs)
        max_required_idx = max(label_to_idx.values())
        if logits.shape[1] <= max_required_idx:
            raise ValueError(
                f"NLI model returned {logits.shape[1]} logit columns, but id2label "
                f"requires index {max_required_idx}"
            )

        probs = _softmax(logits)
        c_idx = label_to_idx["contradiction"]
        e_idx = label_to_idx["entailment"]
        n_idx = label_to_idx["neutral"]

        return [
            {
                "contradiction": float(row[c_idx]),
                "entailment": float(row[e_idx]),
                "neutral": float(row[n_idx]),
            }
            for row in probs
        ]