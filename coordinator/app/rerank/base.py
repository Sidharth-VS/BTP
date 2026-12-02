"""Core reranker protocol and result container."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class RerankResult:
    """Scored passage returned by a reranker."""

    index: int
    score: float
    text: str = ""


@runtime_checkable
class Reranker(Protocol):
    """Protocol implemented by all coordinator-side rerankers."""

    name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one score in [0, 1] per passage, same order as input."""
        ...