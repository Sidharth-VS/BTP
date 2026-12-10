"""Factory for constructing the verification cascade."""
from __future__ import annotations

from coordinator.app.verify.cascade import Cascade
from coordinator.app.verify.stages import (
    IntegrityStage,
    NLIStage,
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
    """
    verifier_cfg = config.verifier if isinstance(config, JudgeConfig) else config
    if not verifier_cfg.enabled:
        return None

    device = config.rerank.device if isinstance(config, JudgeConfig) else "cpu"

    stages: list[Stage] = []
    if verifier_cfg.integrity.enabled:
        stages.append(IntegrityStage(verifier_cfg.integrity))
    if verifier_cfg.outlier.enabled:
        stages.append(OutlierStage(verifier_cfg.outlier))
    if verifier_cfg.relevance_gate.enabled:
        stages.append(RelevanceGateStage(verifier_cfg.relevance_gate))
    if verifier_cfg.nli.enabled:
        stages.append(NLIStage(verifier_cfg.nli, device=device))

    return Cascade(stages=stages, config=verifier_cfg)