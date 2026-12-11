"""Thread-safe observability metrics for the verification cascade."""
from __future__ import annotations

from collections import deque
import threading
from typing import Any, Sequence

import numpy as np

from coordinator.app.verify.types import Candidate, CascadeResult, Verdict


class VerifierMetrics:
    """In-memory, thread-safe verifier counters and recent stage latency percentiles."""

    def __init__(self, window_size: int = 200) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self._lock = threading.Lock()
        self._queries_verified: int = 0
        self._per_node: dict[str, dict[str, int]] = {}
        self._stage_pass_through: dict[str, int] = {}
        self._stage_timings: dict[str, deque[float]] = {}

    def record(
        self,
        candidates: Sequence[Candidate],
        cascade_result: CascadeResult,
        *,
        all_rejected: bool = False,
    ) -> dict[str, Any]:
        """Record a single verified query and return its structured log summary."""
        verdict_counts: dict[str, int] = {
            Verdict.ACCEPT.value: 0,
            Verdict.REJECT.value: 0,
            Verdict.UNCERTAIN.value: 0,
        }
        node_deltas: dict[str, dict[str, int]] = {}

        for cand in candidates:
            res = cascade_result.results.get(cand.idx)
            verdict_val = (
                res.verdict.value if res is not None else Verdict.UNCERTAIN.value
            )
            if verdict_val not in verdict_counts:
                verdict_counts[verdict_val] = 0
            verdict_counts[verdict_val] += 1

            bucket = node_deltas.setdefault(
                str(cand.node_id),
                {
                    Verdict.ACCEPT.value: 0,
                    Verdict.REJECT.value: 0,
                    Verdict.UNCERTAIN.value: 0,
                },
            )
            bucket[verdict_val] = bucket.get(verdict_val, 0) + 1

        stages_run = [
            stage
            for stage, count in cascade_result.stage_counts.items()
            if int(count) > 0
        ]
        total_verifier_ms = sum(
            max(float(ms), 0.0) for ms in cascade_result.timings_ms.values()
        )

        with self._lock:
            self._queries_verified += 1

            for node_id, delta in node_deltas.items():
                entry = self._per_node.setdefault(
                    node_id,
                    {
                        Verdict.ACCEPT.value: 0,
                        Verdict.REJECT.value: 0,
                        Verdict.UNCERTAIN.value: 0,
                    },
                )
                for verdict_key, count in delta.items():
                    entry[verdict_key] = entry.get(verdict_key, 0) + count

            for stage, count in cascade_result.stage_counts.items():
                self._stage_pass_through[stage] = (
                    self._stage_pass_through.get(stage, 0) + int(count)
                )

            for stage, ms in cascade_result.timings_ms.items():
                # Record latencies only when at least one candidate entered the stage
                # so short-circuited 0-candidate stages do not skew p50/p95 toward 0.0.
                if int(cascade_result.stage_counts.get(stage, 0)) > 0:
                    buf = self._stage_timings.setdefault(
                        stage, deque(maxlen=self.window_size)
                    )
                    buf.append(max(float(ms), 0.0))

        return {
            "stages_run": stages_run,
            "stage_counts": {
                stage: int(cnt)
                for stage, cnt in cascade_result.stage_counts.items()
            },
            "verdict_counts": verdict_counts,
            "rejected_count": verdict_counts[Verdict.REJECT.value],
            "all_rejected": bool(all_rejected),
            "total_verifier_ms": round(total_verifier_ms, 3),
        }

    def summary(self, *, enabled: bool) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for ``GET /api/v1/verifier/summary``."""
        with self._lock:
            per_node = {
                node_id: dict(counts)
                for node_id, counts in sorted(self._per_node.items())
            }
            per_stage_counts = dict(self._stage_pass_through)
            stage_timings_ms: dict[str, dict[str, Any]] = {}
            for stage, samples in self._stage_timings.items():
                if not samples:
                    continue
                arr = np.asarray(samples, dtype=np.float64)
                p50, p95 = np.percentile(arr, [50, 95])
                stage_timings_ms[stage] = {
                    "p50": round(float(p50), 3),
                    "p95": round(float(p95), 3),
                    "samples": len(samples),
                }
            queries_verified = self._queries_verified

        return {
            "enabled": bool(enabled),
            "queries_verified": queries_verified,
            "per_node": per_node,
            "per_stage_counts": per_stage_counts,
            "stage_timings_ms": stage_timings_ms,
        }

    def reset(self) -> None:
        """Clear all accumulated metrics (useful for test isolation)."""
        with self._lock:
            self._queries_verified = 0
            self._per_node.clear()
            self._stage_pass_through.clear()
            self._stage_timings.clear()