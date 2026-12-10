"""Data types for the cascaded evidence verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from shared.config import VerifierConfig


class Verdict(str, Enum):
    """Verification outcome for a retrieved candidate chunk."""

    ACCEPT = "accept"        # confident good, exit cascade
    REJECT = "reject"        # confident bad, exit cascade, drop chunk
    UNCERTAIN = "uncertain"  # pass to next stage


@dataclass
class Candidate:
    """A single retrieved chunk entering the reranker and verifier cascade."""

    idx: int  # position in the merged candidate list
    text: str
    node_id: str
    node_trust: float
    retrieval_score: float
    returned_embedding: list[float] | None
    recomputed_embedding: list[float] | None = None  # coordinator re-embedding of text
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageResult:
    """Output produced by a single verifier stage for one candidate."""

    verdict: Verdict
    confidence: float  # in [0, 1]; confidence in the verdict
    stage: str         # stage name
    reason: str = ""
    features: dict[str, Any] = field(default_factory=dict)


@dataclass
class CascadeResult:
    """Aggregated cascade verdicts, stage counts, and timings for a query."""

    results: dict[int, StageResult]  # keyed by Candidate.idx; final result per candidate
    stage_counts: dict[str, int]     # how many candidates each stage processed
    timings_ms: dict[str, float]


@dataclass
class CascadeContext:
    """Shared context passed into every verifier stage during a query."""

    config: VerifierConfig
    node_stats: Any = None
    all_candidates: list[Candidate] = field(default_factory=list)
    accepted_candidates: list[Candidate] = field(default_factory=list)
    node_trust: dict[str, float] = field(default_factory=dict)
    node_centroids: dict[str, Any] = field(default_factory=dict)
    embedding_dim: int | None = None
    flagged_indices: set[int] = field(default_factory=set)