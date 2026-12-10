"""Factory for constructing the verification cascade."""
from __future__ import annotations

from coordinator.app.verify.cascade import Cascade
from coordinator.app.verify.stages import (
    IntegrityStage,
    OutlierStage,
    RelevanceGateStage,
    Stage,
)
from shared.config import JudgeConfig, VerifierConfig


def build_cascade(config: JudgeConfig | VerifierConfig) -> Cascade | None:
    """Build a Cascade from config, or return None when verification is disabled.

    Args:
        config: Either the top-level ``JudgeConfig`` or a ``VerifierConfig`` block.

    Returns:
        A configured ``Cascade`` instance, or ``None`` if ``verifier.enabled`` is False.

    Raises:
        NotImplementedError: If ``verifier.nli.enabled`` is True before Task 6.
    """
    verifier_cfg = config.verifier if isinstance(config, JudgeConfig) else config
    if not verifier_cfg.enabled:
        return None

    stages: list[Stage] = []
    if verifier_cfg.integrity.enabled:
        stages.append(IntegrityStage(verifier_cfg.integrity))
    if verifier_cfg.outlier.enabled:
        stages.append(OutlierStage(verifier_cfg.outlier))
    if verifier_cfg.relevance_gate.enabled:
        stages.append(RelevanceGateStage(verifier_cfg.relevance_gate))
    if verifier_cfg.nli.enabled:
        raise NotImplementedError(
            "NLIStage is scheduled for Task 6; set verifier.nli.enabled to false."
        )

    return Cascade(stages=stages, config=verifier_cfg)