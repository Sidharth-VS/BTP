"""Coordinator-side cascaded evidence verification package."""

from coordinator.app.verify.cascade import Cascade
from coordinator.app.verify.factory import build_cascade
from coordinator.app.verify.nli import NLIModel
from coordinator.app.verify.node_stats import NodeStatsStore, WelfordStats
from coordinator.app.verify.metrics import VerifierMetrics
from coordinator.app.verify.stages import (
    IntegrityStage,
    NLIStage,
    OutlierStage,
    RelevanceGateStage,
    Stage,
)
from coordinator.app.verify.types import (
    Candidate,
    CascadeContext,
    CascadeResult,
    StageResult,
    Verdict,
)
from coordinator.app.verify.ranking import (
    RankedCandidate,
    RankingResult,
    rank_candidates,
)

__all__ = [
    "Candidate",
    "Cascade",
    "CascadeContext",
    "CascadeResult",
    "IntegrityStage",
    "NLIModel",
    "NLIStage",
    "NodeStatsStore",
    "OutlierStage",
    "RelevanceGateStage",
    "Stage",
    "StageResult",
    "Verdict",
    "WelfordStats",
    "build_cascade",
    "RankedCandidate",
    "RankingResult",
    "rank_candidates",
    "VerifierMetrics"
]
