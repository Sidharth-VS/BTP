"""Verification cascade stages 0-2 (cheap, zero-ML-model checks)."""
from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
import numpy as np

from coordinator.app.verify.node_stats import NodeStatsStore, WelfordStats
from coordinator.app.verify.types import Candidate, CascadeContext, StageResult, Verdict
from shared.config import IntegrityStageConfig, OutlierStageConfig, RelevanceGateConfig

@runtime_checkable
class Stage(Protocol):
    """Protocol implemented by each stage in the verification cascade."""

    name: str
    def run(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> dict[int, StageResult]:
        """Return a result for every candidate passed in."""
        ...


def _to_1d_finite_vector(vec: Any) -> np.ndarray | None:
    """Convert ``vec`` to a non-empty 1-D finite float64 array, or return None."""
    if vec is None:
        return None
    try:
        arr = np.asarray(vec, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size == 0:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return cosine similarity in [-1, 1], or None if either vector has zero norm."""
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return None
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(sim, -1.0, 1.0))


def _nearest_centroid_distance(embedding: np.ndarray, centroid_entry: Any) -> float | None:
    """Compute minimum cosine distance (1 - cosine) from ``embedding`` to 1-D or 2-D centroid(s)."""
    if centroid_entry is None:
        return None
    try:
        arr = np.asarray(centroid_entry, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if arr.ndim == 1:
        if arr.size != embedding.size or not np.all(np.isfinite(arr)):
            return None
        sim = _cosine_similarity(embedding, arr)
        return (1.0 - sim) if sim is not None else None

    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == embedding.size:
        distances: list[float] = []
        for row in arr:
            if not np.all(np.isfinite(row)):
                continue
            sim = _cosine_similarity(embedding, row)
            if sim is not None:
                distances.append(1.0 - sim)
        return min(distances) if distances else None

    return None


class IntegrityStage:
    """Stage 0: cheap text & embedding integrity checks."""

    name: str = "integrity"
    def __init__(self, config: IntegrityStageConfig | None = None) -> None:
        self.config = config
    def run(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> dict[int, StageResult]:
        cfg = self.config or ctx.config.integrity
        results: dict[int, StageResult] = {}

        for cand in candidates:
            # 1. Text presence and length checks
            if not isinstance(cand.text, str) or not cand.text.strip():
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=1.0,
                    stage=self.name,
                    reason="empty_text",
                )
                continue

            if len(cand.text) > cfg.max_chars:
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=1.0,
                    stage=self.name,
                    reason="text_exceeds_max_chars",
                    features={"char_len": len(cand.text), "max_chars": cfg.max_chars},
                )
                continue

            # 2. Returned embedding presence, finiteness, and dimension check
            returned = _to_1d_finite_vector(cand.returned_embedding)
            if returned is None:
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=1.0,
                    stage=self.name,
                    reason="invalid_or_missing_returned_embedding",
                )
                continue

            recomputed = _to_1d_finite_vector(cand.recomputed_embedding)
            expected_dim = ctx.embedding_dim
            if expected_dim is None and recomputed is not None:
                expected_dim = int(recomputed.size)

            if expected_dim is not None and int(returned.size) != expected_dim:
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=1.0,
                    stage=self.name,
                    reason="embedding_dim_mismatch",
                    features={
                        "returned_dim": int(returned.size),
                        "expected_dim": expected_dim,
                    },
                )
                continue

            if recomputed is not None and int(recomputed.size) != int(returned.size):
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=1.0,
                    stage=self.name,
                    reason="embedding_dim_mismatch",
                    features={
                        "returned_dim": int(returned.size),
                        "expected_dim": int(recomputed.size),
                    },
                )
                continue

            # 3. Cosine agreement between returned and coordinator-recomputed embeddings
            cos_sim: float | None = None
            if recomputed is not None:
                cos_sim = _cosine_similarity(returned, recomputed)
                if cos_sim is None:
                    results[cand.idx] = StageResult(
                        verdict=Verdict.REJECT,
                        confidence=1.0,
                        stage=self.name,
                        reason="zero_norm_embedding",
                        features={"cosine": 0.0},
                    )
                    continue

                if cos_sim < cfg.min_embedding_cosine:
                    results[cand.idx] = StageResult(
                        verdict=Verdict.REJECT,
                        confidence=1.0,
                        stage=self.name,
                        reason="embedding_cosine_below_threshold",
                        features={"cosine": cos_sim},
                    )
                    continue

            results[cand.idx] = StageResult(
                verdict=Verdict.UNCERTAIN,
                confidence=1.0,
                stage=self.name,
                reason="integrity_ok",
                features={"cosine": cos_sim},
            )

        return results


class OutlierStage:
    """Stage 1: per-node Welford z-score outlier detection against profile centroids."""

    name: str = "outlier"
    def __init__(self,config: OutlierStageConfig | None = None,*,eps: float = 1e-6,) -> None:
        self.config = config
        self.eps = eps

    def _get_node_stat(self, ctx: CascadeContext, node_id: str) -> WelfordStats:
        store = ctx.node_stats
        if isinstance(store, NodeStatsStore):
            return store.get(node_id)
        if store is not None and hasattr(store, "get"):
            raw = store.get(node_id)
            if isinstance(raw, WelfordStats):
                return raw
            if isinstance(raw, dict):
                return WelfordStats.from_dict(raw)
        return WelfordStats()

    def run(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> dict[int, StageResult]:
        cfg = self.config or ctx.config.outlier
        results: dict[int, StageResult] = {}

        for cand in candidates:
            recomputed = _to_1d_finite_vector(cand.recomputed_embedding)
            centroid_entry = ctx.node_centroids.get(cand.node_id)
            distance = (
                _nearest_centroid_distance(recomputed, centroid_entry)
                if recomputed is not None
                else None
            )

            if distance is None:
                results[cand.idx] = StageResult(
                    verdict=Verdict.UNCERTAIN,
                    confidence=1.0,
                    stage=self.name,
                    reason="missing_embedding_or_centroid",
                    features={"flagged": False},
                )
                continue

            stat = self._get_node_stat(ctx, cand.node_id)
            z = stat.z_score(distance, eps=self.eps)
            base_features: dict[str, Any] = {
                "distance": distance,
                "z": z,
                "count": stat.count,
                "mean": stat.mean,
                "std": stat.std,
                "flagged": False,
            }

            # Cold-start guard: never reject or flag until node has min_samples
            if stat.count < cfg.min_samples:
                results[cand.idx] = StageResult(
                    verdict=Verdict.UNCERTAIN,
                    confidence=1.0,
                    stage=self.name,
                    reason="insufficient_node_samples",
                    features=base_features,
                )
                continue

            if z > cfg.z_reject:
                confidence = min(1.0, max(0.0, z / (2.0 * cfg.z_reject)))
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=confidence,
                    stage=self.name,
                    reason="outlier_z_reject",
                    features=base_features,
                )
                continue

            if z > cfg.z_flag:
                base_features["flagged"] = True
                ctx.flagged_indices.add(cand.idx)
                results[cand.idx] = StageResult(
                    verdict=Verdict.UNCERTAIN,
                    confidence=0.6,
                    stage=self.name,
                    reason="outlier_z_flag",
                    features=base_features,
                )
                continue

            results[cand.idx] = StageResult(
                verdict=Verdict.UNCERTAIN,
                confidence=1.0,
                stage=self.name,
                reason="outlier_ok",
                features=base_features,
            )

        return results


class RelevanceGateStage:
    """Stage 2: three-band gate using the cross-encoder rerank score."""

    name: str = "relevance_gate"

    def __init__(self, config: RelevanceGateConfig | None = None) -> None:
        self.config = config

    def run(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> dict[int, StageResult]:
        cfg = self.config or ctx.config.relevance_gate
        results: dict[int, StageResult] = {}

        for cand in candidates:
            if cand.rerank_score is None:
                results[cand.idx] = StageResult(
                    verdict=Verdict.UNCERTAIN,
                    confidence=1.0,
                    stage=self.name,
                    reason="no_rerank_score",
                    features={"rerank_score": None, "flagged_by_outlier": False},
                )
                continue

            score = float(np.clip(cand.rerank_score, 0.0, 1.0))
            is_flagged = cand.idx in ctx.flagged_indices
            features = {"rerank_score": score, "flagged_by_outlier": is_flagged}

            if score < cfg.reject_below:
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=float(np.clip(1.0 - score, 0.0, 1.0)),
                    stage=self.name,
                    reason="relevance_below_threshold",
                    features=features,
                )
                continue

            if score >= cfg.accept_above and not is_flagged:
                results[cand.idx] = StageResult(
                    verdict=Verdict.ACCEPT,
                    confidence=score,
                    stage=self.name,
                    reason="relevance_above_threshold",
                    features=features,
                )
                continue

            results[cand.idx] = StageResult(
                verdict=Verdict.UNCERTAIN,
                confidence=0.5,
                stage=self.name,
                reason="flagged_by_outlier" if is_flagged else "ambiguous_relevance",
                features=features,
            )

        return results