"""Cascaded verification runner coordinating Stages 0-3."""
from __future__ import annotations

import asyncio
import inspect
import logging
import time

from coordinator.app.verify.stages import Stage
from coordinator.app.verify.types import (
    Candidate,
    CascadeContext,
    CascadeResult,
    StageResult,
    Verdict,
)
from shared.config import VerifierConfig

logger = logging.getLogger("coordinator.verify.cascade")


class Cascade:
    """Runs verification stages in order, short-circuiting finalized candidates."""

    def __init__(self, stages: list[Stage], config: VerifierConfig) -> None:
        self.stages = stages
        self.config = config

    @staticmethod
    def _apply_stage_outputs(
        active: list[Candidate],
        stage_outputs: dict[int, StageResult],
        final_results: dict[int, StageResult],
        observed_distances: dict[int, float],
        accepted_ids: set[int],
        ctx: CascadeContext,
    ) -> list[Candidate]:
        next_active: list[Candidate] = []
        for cand in active:
            res = stage_outputs.get(cand.idx)
            if res is None:
                # Missing output for a candidate is treated as a no-op pass-through.
                next_active.append(cand)
                continue

            if res.features.get("flagged"):
                ctx.flagged_indices.add(cand.idx)

            dist = res.features.get("distance")
            if dist is not None:
                observed_distances[cand.idx] = float(dist)

            final_results[cand.idx] = res
            if res.verdict is Verdict.ACCEPT:
                if cand.idx not in accepted_ids:
                    accepted_ids.add(cand.idx)
                    ctx.accepted_candidates.append(cand)
            elif res.verdict is Verdict.UNCERTAIN:
                next_active.append(cand)

        return next_active

    def _finalize(
        self,
        candidates: list[Candidate],
        final_results: dict[int, StageResult],
        observed_distances: dict[int, float],
        stage_counts: dict[str, int],
        timings_ms: dict[str, float],
        ctx: CascadeContext,
    ) -> CascadeResult:
        # Ensure every input candidate has a final StageResult even if no stages ran
        # or all stages failed open.
        for cand in candidates:
            if cand.idx not in final_results:
                final_results[cand.idx] = StageResult(
                    verdict=Verdict.UNCERTAIN,
                    confidence=0.5,
                    stage="cascade",
                    reason="no_stage_verdict",
                )

        # Update node baseline statistics strictly with chunks that finished as
        # ACCEPT or unflagged UNCERTAIN (never with REJECT or flagged UNCERTAIN).
        self._commit_node_stats(candidates, final_results, observed_distances, ctx)

        return CascadeResult(
            results=final_results,
            stage_counts=stage_counts,
            timings_ms=timings_ms,
        )

    def run(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> CascadeResult:
        """Synchronously execute configured stages in order and update node stats."""
        stage_counts: dict[str, int] = {}
        timings_ms: dict[str, float] = {}
        final_results: dict[int, StageResult] = {}
        observed_distances: dict[int, float] = {}

        if not candidates:
            for stage in self.stages:
                stage_counts[stage.name] = 0
                timings_ms[stage.name] = 0.0
            return CascadeResult(
                results={},
                stage_counts=stage_counts,
                timings_ms=timings_ms,
            )

        active: list[Candidate] = list(candidates)
        accepted_ids: set[int] = {c.idx for c in ctx.accepted_candidates}
        fail_open = self.config.fail_open

        for stage in self.stages:
            if not active:
                stage_counts[stage.name] = 0
                timings_ms[stage.name] = 0.0
                continue

            stage_counts[stage.name] = len(active)
            t0 = time.perf_counter()
            try:
                stage_outputs = stage.run(query, active, ctx)
            except Exception as exc:
                timings_ms[stage.name] = (time.perf_counter() - t0) * 1000.0
                logger.warning(
                    "Verifier stage '%s' failed (fail_open=%s): %s",
                    stage.name,
                    fail_open,
                    exc,
                    exc_info=True,
                )
                if not fail_open:
                    raise
                continue

            timings_ms[stage.name] = (time.perf_counter() - t0) * 1000.0
            active = self._apply_stage_outputs(
                active,
                stage_outputs,
                final_results,
                observed_distances,
                accepted_ids,
                ctx,
            )

        return self._finalize(
            candidates,
            final_results,
            observed_distances,
            stage_counts,
            timings_ms,
            ctx,
        )

    async def arun(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> CascadeResult:
        """Asynchronously execute configured stages without blocking the event loop."""
        stage_counts: dict[str, int] = {}
        timings_ms: dict[str, float] = {}
        final_results: dict[int, StageResult] = {}
        observed_distances: dict[int, float] = {}

        if not candidates:
            for stage in self.stages:
                stage_counts[stage.name] = 0
                timings_ms[stage.name] = 0.0
            return CascadeResult(
                results={},
                stage_counts=stage_counts,
                timings_ms=timings_ms,
            )

        active: list[Candidate] = list(candidates)
        accepted_ids: set[int] = {c.idx for c in ctx.accepted_candidates}
        fail_open = self.config.fail_open

        for stage in self.stages:
            if not active:
                stage_counts[stage.name] = 0
                timings_ms[stage.name] = 0.0
                continue

            stage_counts[stage.name] = len(active)
            t0 = time.perf_counter()
            try:
                arun_fn = getattr(stage, "arun", None)
                if arun_fn is not None and inspect.iscoroutinefunction(arun_fn):
                    stage_outputs = await arun_fn(query, active, ctx)
                else:
                    stage_outputs = await asyncio.to_thread(
                        stage.run, query, active, ctx
                    )
            except Exception as exc:
                timings_ms[stage.name] = (time.perf_counter() - t0) * 1000.0
                logger.warning(
                    "Verifier stage '%s' failed (fail_open=%s): %s",
                    stage.name,
                    fail_open,
                    exc,
                    exc_info=True,
                )
                if not fail_open:
                    raise
                continue

            timings_ms[stage.name] = (time.perf_counter() - t0) * 1000.0
            active = self._apply_stage_outputs(
                active,
                stage_outputs,
                final_results,
                observed_distances,
                accepted_ids,
                ctx,
            )

        return self._finalize(
            candidates,
            final_results,
            observed_distances,
            stage_counts,
            timings_ms,
            ctx,
        )

    @staticmethod
    def _commit_node_stats(
        candidates: list[Candidate],
        final_results: dict[int, StageResult],
        observed_distances: dict[int, float],
        ctx: CascadeContext,
    ) -> None:
        store = ctx.node_stats
        if store is None or not observed_distances:
            return

        observations: list[tuple[str, float]] = []
        for cand in candidates:
            dist = observed_distances.get(cand.idx)
            if dist is None:
                continue
            final_res = final_results[cand.idx]
            is_flagged = cand.idx in ctx.flagged_indices
            if final_res.verdict is Verdict.ACCEPT or (
                final_res.verdict is Verdict.UNCERTAIN and not is_flagged
            ):
                observations.append((cand.node_id, dist))

        if not observations:
            return

        if hasattr(store, "update_batch"):
            store.update_batch(observations, persist=True)
        elif hasattr(store, "update"):
            for node_id, dist in observations:
                store.update(node_id, dist)