"""Evidence ranking integration combining retrieval/rerank scores, trust, and verifier confidence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from coordinator.app.verify.types import Candidate, CascadeResult, StageResult, Verdict

RankingMode = Literal["legacy", "rerank"]


@dataclass(frozen=True)
class RankedCandidate:
    """A surviving (non-rejected) candidate paired with its verifier result and final rank score."""

    candidate: Candidate
    stage_result: StageResult | None
    rank_score: float


@dataclass(frozen=True)
class RankingResult:
    """Outcome of dropping rejected candidates and ranking surviving evidence for a query."""

    ranked: list[RankedCandidate]
    rejected_count: int
    all_rejected: bool
    effective_mode: RankingMode


def rank_candidates(
    candidates: Sequence[Candidate],
    cascade_result: CascadeResult | None = None,
    ranking_mode: RankingMode = "legacy",
) -> RankingResult:
    """Drop all REJECT candidates and rank surviving candidates according to ``ranking_mode``.

    Modes:
        * ``legacy``: ``max(retrieval_score * node_trust, 0.0)`` (unchanged legacy behavior).
        * ``rerank``: ``max(rerank_score * node_trust * verifier_confidence, 0.0)``, where
          ``verifier_confidence`` defaults to ``1.0`` when verification is disabled or
          failed open. If any surviving candidate has ``rerank_score is None``, the entire
          query falls back to ``legacy`` so retrieval and cross-encoder scales are never mixed.

    Args:
        candidates: Candidate chunks retrieved for the current query.
        cascade_result: Optional output from the verifier cascade.
        ranking_mode: Configured ranking mode (``"legacy"`` or ``"rerank"``).

    Returns:
        ``RankingResult`` with surviving candidates sorted descending by ``rank_score``,
        ``rejected_count``, ``all_rejected``, and ``effective_mode``.
    """
    surviving: list[tuple[Candidate, StageResult | None]] = []
    rejected_count = 0

    for cand in candidates:
        vres = (
            cascade_result.results.get(cand.idx)
            if cascade_result is not None
            else None
        )
        if vres is not None and vres.verdict is Verdict.REJECT:
            rejected_count += 1
            continue
        surviving.append((cand, vres))

    all_rejected = bool(candidates) and len(surviving) == 0

    # Never mix rerank and legacy score scales within the same query.
    use_rerank = (
        ranking_mode == "rerank"
        and bool(surviving)
        and all(cand.rerank_score is not None for cand, _ in surviving)
    )
    effective_mode: RankingMode = "rerank" if use_rerank else "legacy"

    ranked: list[RankedCandidate] = []
    for cand, vres in surviving:
        if use_rerank and cand.rerank_score is not None:
            verifier_conf = float(vres.confidence) if vres is not None else 1.0
            rank_score = max(
                float(cand.rerank_score) * float(cand.node_trust) * verifier_conf,
                0.0,
            )
        else:
            rank_score = max(float(cand.retrieval_score) * float(cand.node_trust), 0.0)

        ranked.append(
            RankedCandidate(
                candidate=cand,
                stage_result=vres,
                rank_score=rank_score,
            )
        )

    ranked.sort(key=lambda item: item.rank_score, reverse=True)

    return RankingResult(
        ranked=ranked,
        rejected_count=rejected_count,
        all_rejected=all_rejected,
        effective_mode=effective_mode,
    )