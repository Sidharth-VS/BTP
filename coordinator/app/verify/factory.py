"""Factory for constructing the configured verifier cascade."""
from __future__ import annotations

from coordinator.app.verify.cascade import Cascade
from shared.config import JudgeConfig, VerifierConfig


def build_cascade(config: JudgeConfig | VerifierConfig) -> Cascade | None:
    """Build a verifier Cascade from config, or return None when disabled.

    Args:
        config: Either the top-level ``JudgeConfig`` or a ``VerifierConfig`` block.

    Returns:
        A configured ``Cascade`` instance, or ``None`` if ``verifier.enabled`` is False.
    """
    verifier_cfg = config.verifier if isinstance(config, JudgeConfig) else config
    if not verifier_cfg.enabled:
        return None
    raise NotImplementedError(
        "Verifier stages and Cascade runner are scheduled for Tasks 5-6."
    )