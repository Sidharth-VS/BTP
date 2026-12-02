"""Factory for constructing the configured reranker."""
from __future__ import annotations

from coordinator.app.rerank.base import Reranker
from shared.config import JudgeConfig, RerankConfig


def build_reranker(config: JudgeConfig | RerankConfig) -> Reranker | None:
    """Build a reranker instance from config, or return None when disabled.

    Args:
        config: Either the top-level ``JudgeConfig`` or a ``RerankConfig`` block.

    Returns:
        A configured ``Reranker`` instance, or ``None`` if ``rerank.enabled`` is False.
    """
    rerank_cfg = config.rerank if isinstance(config, JudgeConfig) else config
    if not rerank_cfg.enabled:
        return None
    raise NotImplementedError(
        "CrossEncoderReranker implementation is scheduled for Task 3."
    )