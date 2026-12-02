"""Stage protocol for the cascaded verifier (stage implementations added in Tasks 5-6)."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from coordinator.app.verify.types import Candidate, CascadeContext, StageResult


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