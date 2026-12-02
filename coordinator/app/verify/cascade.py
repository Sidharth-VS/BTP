"""Cascade runner scaffold (full execution logic implemented in Task 5)."""
from __future__ import annotations

from typing import Sequence

from coordinator.app.verify.stages import Stage
from coordinator.app.verify.types import Candidate, CascadeContext, CascadeResult
from shared.config import VerifierConfig


class Cascade:
    """Executes configured verification stages in sequence over uncertain candidates."""

    def __init__(
        self,
        stages: Sequence[Stage],
        config: VerifierConfig,
    ) -> None:
        self.stages: list[Stage] = list(stages)
        self.config = config

    def run(
        self,
        query: str,
        candidates: list[Candidate],
        ctx: CascadeContext,
    ) -> CascadeResult:
        """Run stages in order and return final verdicts per candidate."""
        raise NotImplementedError(
            "Cascade.run() implementation is scheduled for Task 5."
        )