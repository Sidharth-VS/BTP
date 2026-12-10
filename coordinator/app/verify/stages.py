"""Verification cascade stages 0-2 (cheap, zero-ML-model checks)."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
import logging

from typing import Any, Protocol, runtime_checkable
import numpy as np

from coordinator.app.verify.node_stats import NodeStatsStore, WelfordStats
from coordinator.app.verify.types import Candidate, CascadeContext, StageResult, Verdict
from coordinator.app.verify.nli import NLIModel
from shared.config import (
    IntegrityStageConfig,
    NLIStageConfig,
    OutlierStageConfig,
    RelevanceGateConfig,
)
logger = logging.getLogger("coordinator.verify.stages")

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


class NLIStage:
    """Stage 3: cross-node NLI contradiction/entailment check against accepted anchors.

    Known limitation:
        If all selected anchors are poisoned, or if the factually correct answer
        is a minority view contradicted by the accepted anchors, this stage can
        penalize honest chunks. Mitigations already in place: anchors are drawn
        exclusively from the highest ``rerank_score * node_trust`` accepted
        candidates (preferring distinct nodes), same-node pairs are skipped, and
        chunks are rejected only at high contradiction probability
        (``contradiction_reject``).
    """

    name: str = "nli"

    def __init__(
        self,
        config: NLIStageConfig | None = None,
        *,
        model: Any | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config
        self._device = device
        self._model: Any | None = model

    def _get_model(self, cfg: NLIStageConfig) -> Any:
        if self._model is None:
            self._model = NLIModel(
                model=cfg.model,
                device=self._device,
                max_length=cfg.max_length,
                local_files_only=cfg.local_files_only,
                cache_dir=cfg.cache_dir,
            )
        return self._model

    @staticmethod
    def _anchor_rank_key(cand: Candidate) -> float:
        relevance = (
            cand.rerank_score
            if cand.rerank_score is not None
            else cand.retrieval_score
        )
        return float(relevance) * float(cand.node_trust)

    def _select_anchors(
        self, ctx: CascadeContext, max_anchors: int
    ) -> list[Candidate]:
        """Pick up to ``max_anchors`` accepted candidates, preferring distinct nodes."""
        if not ctx.accepted_candidates or max_anchors < 1:
            return []

        ranked = sorted(
            ctx.accepted_candidates,
            key=self._anchor_rank_key,
            reverse=True,
        )
        anchors: list[Candidate] = []
        seen_nodes: set[str] = set()
        overflow: list[Candidate] = []

        for cand in ranked:
            if cand.node_id not in seen_nodes:
                seen_nodes.add(cand.node_id)
                anchors.append(cand)
                if len(anchors) >= max_anchors:
                    break
            else:
                overflow.append(cand)

        if len(anchors) < max_anchors:
            anchors.extend(overflow[: max_anchors - len(anchors)])
        return anchors

    @staticmethod
    def _truncate_text(model: Any, text: str, max_length: int) -> str:
        if hasattr(model, "truncate_text") and callable(model.truncate_text):
            return str(model.truncate_text(text, max_length))
        words = text.split()
        if len(words) <= max_length:
            return text
        return " ".join(words[:max_length])

    def _build_pair_plan(
        self,
        candidates: list[Candidate],
        anchors: list[Candidate],
        cfg: NLIStageConfig,
        model: Any,
    ) -> tuple[list[tuple[str, str]], dict[int, list[int]], set[int]]:
        """Build truncated cross-node (anchor, candidate) pairs under ``max_pairs``."""
        ordered = sorted(
            candidates,
            key=lambda c: (
                float(c.rerank_score) if c.rerank_score is not None else -1.0
            ),
            reverse=True,
        )

        anchor_texts = {
            a.idx: self._truncate_text(model, a.text, cfg.max_length)
            for a in anchors
        }

        pairs: list[tuple[str, str]] = []
        cand_pair_positions: dict[int, list[int]] = {}
        capped_indices: set[int] = set()

        for cand in ordered:
            eligible_anchors = [a for a in anchors if a.node_id != cand.node_id]
            if not eligible_anchors:
                continue

            remaining = cfg.max_pairs - len(pairs)
            if remaining <= 0:
                capped_indices.add(cand.idx)
                continue

            if len(eligible_anchors) > remaining:
                # Keep whole-candidate evaluation when earlier candidates already
                # used budget; only slice if even the top candidate exceeds max_pairs.
                if pairs:
                    capped_indices.add(cand.idx)
                    continue
                eligible_anchors = eligible_anchors[:remaining]

            cand_text = self._truncate_text(model, cand.text, cfg.max_length)
            positions: list[int] = []
            for anchor in eligible_anchors:
                positions.append(len(pairs))
                pairs.append((anchor_texts[anchor.idx], cand_text))
            cand_pair_positions[cand.idx] = positions

        return pairs, cand_pair_positions, capped_indices

    def _noop_results(
        self,
        candidates: list[Candidate],
        reason: str,
        *,
        anchors_used: int = 0,
    ) -> dict[int, StageResult]:
        return {
            cand.idx: StageResult(
                verdict=Verdict.UNCERTAIN,
                confidence=0.5,
                stage=self.name,
                reason=reason,
                features={
                    "anchors_used": anchors_used,
                    "pairs_evaluated": 0,
                },
            )
            for cand in candidates
        }

    def _aggregate_predictions(
        self,
        candidates: list[Candidate],
        predictions: list[dict[str, float]],
        cand_pair_positions: dict[int, list[int]],
        capped_indices: set[int],
        anchors_count: int,
        cfg: NLIStageConfig,
    ) -> dict[int, StageResult]:
        results: dict[int, StageResult] = {}

        for cand in candidates:
            positions = cand_pair_positions.get(cand.idx)
            if not positions:
                reason = (
                    "pair_cap_exceeded"
                    if cand.idx in capped_indices
                    else "no_cross_node_anchors"
                )
                results[cand.idx] = StageResult(
                    verdict=Verdict.UNCERTAIN,
                    confidence=0.5,
                    stage=self.name,
                    reason=reason,
                    features={
                        "anchors_used": anchors_count,
                        "pairs_evaluated": 0,
                    },
                )
                continue

            cand_probs = [predictions[pos] for pos in positions]
            max_contradiction = max(float(p["contradiction"]) for p in cand_probs)
            max_entailment = max(float(p["entailment"]) for p in cand_probs)
            features = {
                "max_contradiction": max_contradiction,
                "max_entailment": max_entailment,
                "anchors_used": anchors_count,
                "pairs_evaluated": len(positions),
            }

            if max_contradiction >= cfg.contradiction_reject:
                results[cand.idx] = StageResult(
                    verdict=Verdict.REJECT,
                    confidence=float(np.clip(max_contradiction, 0.0, 1.0)),
                    stage=self.name,
                    reason="nli_contradiction",
                    features=features,
                )
            elif max_entailment >= cfg.entailment_accept:
                results[cand.idx] = StageResult(
                    verdict=Verdict.ACCEPT,
                    confidence=float(np.clip(max_entailment, 0.0, 1.0)),
                    stage=self.name,
                    reason="nli_entailment",
                    features=features,
                )
            else:
                results[cand.idx] = StageResult(
                    verdict=Verdict.UNCERTAIN,
                    confidence=0.5,
                    stage=self.name,
                    reason="nli_uncertain",
                    features=features,
                )

        return results

    def run(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> dict[int, StageResult]:
        """Synchronous NLI evaluation enforcing ``timeout_s``."""
        if not candidates:
            return {}

        cfg = self.config or ctx.config.nli
        anchors = self._select_anchors(ctx, cfg.anchors)
        if not anchors:
            return self._noop_results(candidates, "no_anchors", anchors_used=0)

        model = self._get_model(cfg)
        pairs, cand_pair_positions, capped_indices = self._build_pair_plan(
            candidates, anchors, cfg, model
        )
        if not pairs:
            return self._noop_results(
                candidates, "no_cross_node_anchors", anchors_used=len(anchors)
            )

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(model.predict, pairs)
        try:
            predictions = future.result(timeout=cfg.timeout_s)
        except FuturesTimeoutError:
            future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            logger.warning(
                "NLIStage inference timed out after %.2fs (%d pairs) — treating as no-op",
                cfg.timeout_s,
                len(pairs),
            )
            return self._noop_results(
                candidates, "nli_timeout", anchors_used=len(anchors)
            )
        except Exception:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=False)

        return self._aggregate_predictions(
            candidates,
            predictions,
            cand_pair_positions,
            capped_indices,
            len(anchors),
            cfg,
        )

    async def arun(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> dict[int, StageResult]:
        """Async NLI evaluation via ``asyncio.to_thread`` honoring ``timeout_s``."""
        if not candidates:
            return {}

        cfg = self.config or ctx.config.nli
        anchors = self._select_anchors(ctx, cfg.anchors)
        if not anchors:
            return self._noop_results(candidates, "no_anchors", anchors_used=0)

        model = self._get_model(cfg)
        pairs, cand_pair_positions, capped_indices = self._build_pair_plan(
            candidates, anchors, cfg, model
        )
        if not pairs:
            return self._noop_results(
                candidates, "no_cross_node_anchors", anchors_used=len(anchors)
            )

        try:
            predictions = await asyncio.wait_for(
                asyncio.to_thread(model.predict, pairs),
                timeout=cfg.timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "NLIStage async inference timed out after %.2fs (%d pairs) — treating as no-op",
                cfg.timeout_s,
                len(pairs),
            )
            return self._noop_results(
                candidates, "nli_timeout", anchors_used=len(anchors)
            )

        return self._aggregate_predictions(
            candidates,
            predictions,
            cand_pair_positions,
            capped_indices,
            len(anchors),
            cfg,
        )


