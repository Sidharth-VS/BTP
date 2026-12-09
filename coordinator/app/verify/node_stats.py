"""Per-node running Welford statistics for cosine distances to node centroids."""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("coordinator.verify.node_stats")


@dataclass
class WelfordStats:
    """Online mean and variance tracker using Welford's algorithm."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        """Incorporate a single finite observation."""
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Cannot update WelfordStats with non-finite value: {value!r}")
        self.count += 1
        delta = val - self.mean
        self.mean += delta / self.count
        delta2 = val - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        """Unbiased sample variance (0.0 when fewer than 2 samples)."""
        if self.count < 2:
            return 0.0
        return max(self.m2 / (self.count - 1), 0.0)

    @property
    def std(self) -> float:
        """Sample standard deviation (0.0 when fewer than 2 samples)."""
        return math.sqrt(self.variance)

    def z_score(self, value: float, eps: float = 1e-6) -> float:
        """Compute z = (value - mean) / max(std, eps). Returns 0.0 if count == 0."""
        if self.count == 0:
            return 0.0
        return (float(value) - self.mean) / max(self.std, eps)

    def to_dict(self) -> dict[str, Any]:
        return {"count": self.count, "mean": self.mean, "m2": self.m2}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WelfordStats:
        return cls(
            count=int(data.get("count", 0)),
            mean=float(data.get("mean", 0.0)),
            m2=float(data.get("m2", 0.0)),
        )


class NodeStatsStore:
    """Thread-safe, JSON-persisted store of per-node distance distributions."""

    def __init__(self, persist_path: str | None = "workspace/coordinator/verifier_node_stats.json") -> None:
        self.persist_path = persist_path
        self._lock = threading.RLock()
        self._stats: dict[str, WelfordStats] = {}
        if self.persist_path:
            self.load()

    def get(self, node_id: str) -> WelfordStats:
        """Return a snapshot copy of the current stats for ``node_id``."""
        with self._lock:
            existing = self._stats.get(node_id)
            if existing is None:
                return WelfordStats()
            return WelfordStats(
                count=existing.count,
                mean=existing.mean,
                m2=existing.m2,
            )

    def update(self, node_id: str, distance: float, *, persist: bool = False) -> WelfordStats:
        """Update running stats for ``node_id`` with a single verified chunk distance."""
        with self._lock:
            stat = self._stats.get(node_id)
            if stat is None:
                stat = WelfordStats()
                self._stats[node_id] = stat
            stat.update(distance)
            snapshot = WelfordStats(count=stat.count, mean=stat.mean, m2=stat.m2)
            if persist:
                self.save()
            return snapshot

    def update_batch(self, observations: list[tuple[str, float]], *, persist: bool = True) -> None:
        """Update running stats for multiple (node_id, distance) pairs and optionally persist once."""
        if not observations:
            return
        with self._lock:
            for node_id, distance in observations:
                stat = self._stats.get(node_id)
                if stat is None:
                    stat = WelfordStats()
                    self._stats[node_id] = stat
                stat.update(distance)
            if persist:
                self.save()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Serialize all tracked node stats to plain dicts."""
        with self._lock:
            return {nid: stat.to_dict() for nid, stat in self._stats.items()}

    def save(self) -> None:
        """Atomically persist stats to JSON when ``persist_path`` is configured."""
        if not self.persist_path:
            return
        with self._lock:
            payload = {nid: stat.to_dict() for nid, stat in self._stats.items()}
            try:
                parent = os.path.dirname(self.persist_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                tmp_path = f"{self.persist_path}.tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                os.replace(tmp_path, self.persist_path)
            except Exception as exc:
                logger.error("Failed to save verifier node stats to %s: %s", self.persist_path, exc)

    def load(self) -> None:
        """Load persisted stats from JSON if the file exists."""
        if not self.persist_path or not os.path.exists(self.persist_path):
            return
        with self._lock:
            try:
                with open(self.persist_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    self._stats = {
                        str(nid): WelfordStats.from_dict(entry)
                        for nid, entry in raw.items()
                        if isinstance(entry, dict)
                    }
            except Exception as exc:
                logger.error("Failed to load verifier node stats from %s: %s", self.persist_path, exc)