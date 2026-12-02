"""Coordinator-side cascaded evidence verifier package."""
from coordinator.app.verify.cascade import Cascade
from coordinator.app.verify.factory import build_cascade
from coordinator.app.verify.stages import Stage
from coordinator.app.verify.types import (
    Candidate,
    CascadeContext,
    CascadeResult,
    StageResult,
    Verdict,
)

__all__ = [
    "Candidate",
    "Cascade",
    "CascadeContext",
    "CascadeResult",
    "Stage",
    "StageResult",
    "Verdict",
    "build_cascade",
]