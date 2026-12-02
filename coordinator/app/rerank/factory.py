"""Factory for constructing the configured reranker."""
from __future__ import annotations

from coordinator.app.rerank.base import Reranker
from coordinator.app.rerank.cross_encoder import CrossEncoderReranker
from shared.config import JudgeConfig, RerankConfig


def build_reranker(config: JudgeConfig | RerankConfig) -> Reranker | None:
    """Build a reranker instance from config, or return None when disabled.

    Args:
        config: Either the top-level ``JudgeConfig`` or a ``RerankConfig`` block.

    Returns:
        A configured ``Reranker`` instance, or ``None`` if ``rerank.enabled`` is False.

    Raises:
        NotImplementedError: If ``backend`` is ``"onnx"`` (deferred optional backend).
    """
    rerank_cfg = config.rerank if isinstance(config, JudgeConfig) else config
    if not rerank_cfg.enabled:
        return None

    if rerank_cfg.backend == "sentence_transformers":
        return CrossEncoderReranker(
            model=rerank_cfg.model,
            device=rerank_cfg.device,
            batch_size=rerank_cfg.batch_size,
            max_length=rerank_cfg.max_length,
            normalization=rerank_cfg.normalization,
            local_files_only=rerank_cfg.local_files_only,
            cache_dir=rerank_cfg.cache_dir,
        )

    if rerank_cfg.backend == "onnx":
        raise NotImplementedError(
            "ONNX reranker backend is optional and not yet implemented; "
            "set rerank.backend to 'sentence_transformers'."
        )

    raise ValueError(f"Unsupported reranker backend: {rerank_cfg.backend!r}")