"""Unit tests for Task 2 scaffolding: types, protocols, and disabled factories."""
from __future__ import annotations

import pytest

from coordinator.app.rerank import Reranker, RerankResult, build_reranker
from coordinator.app.verify import (
    Candidate,
    Cascade,
    CascadeContext,
    CascadeResult,
    Stage,
    StageResult,
    Verdict,
    build_cascade,
)
from shared.config import JudgeConfig, RerankConfig, VerifierConfig
from shared.config import NLIStageConfig, RerankConfig, VerifierConfig
from coordinator.app.rerank import CrossEncoderReranker, Reranker, RerankResult, build_reranker



def test_verdict_enum_values() -> None:
    assert Verdict.ACCEPT.value == "accept"
    assert Verdict.REJECT.value == "reject"
    assert Verdict.UNCERTAIN.value == "uncertain"


def test_candidate_and_stage_result_defaults() -> None:
    cand = Candidate(
        idx=0,
        text="sample passage",
        node_id="node-1",
        node_trust=0.85,
        retrieval_score=0.92,
        returned_embedding=[0.1, 0.2],
    )
    assert cand.recomputed_embedding is None
    assert cand.rerank_score is None
    assert cand.metadata == {}

    res = StageResult(verdict=Verdict.UNCERTAIN, confidence=1.0, stage="integrity")
    assert res.reason == ""
    assert res.features == {}

    cascade_res = CascadeResult(
        results={0: res},
        stage_counts={"integrity": 1},
        timings_ms={"integrity": 0.4},
    )
    assert cascade_res.results[0].verdict is Verdict.UNCERTAIN


def test_cascade_context_and_rerank_result_defaults() -> None:
    ctx = CascadeContext(config=VerifierConfig())
    assert ctx.node_stats is None
    assert ctx.all_candidates == []
    assert ctx.node_trust == {}
    assert ctx.node_centroids == {}

    rr = RerankResult(index=0, score=0.75)
    assert rr.text == ""


def test_protocols_runtime_checkable() -> None:
    class _DummyReranker:
        name = "dummy"

        def score(self, query: str, passages: list[str]) -> list[float]:
            return [0.5 for _ in passages]

    class _DummyStage:
        name = "dummy_stage"

        def run(
            self,
            query: str,
            candidates: list[Candidate],
            ctx: CascadeContext,
        ) -> dict[int, StageResult]:
            return {
                c.idx: StageResult(Verdict.UNCERTAIN, 1.0, self.name)
                for c in candidates
            }

    assert isinstance(_DummyReranker(), Reranker)
    assert isinstance(_DummyStage(), Stage)


def test_build_reranker_returns_none_when_disabled() -> None:
    assert build_reranker(JudgeConfig()) is None
    assert build_reranker(RerankConfig(enabled=False)) is None


def test_build_cascade_returns_none_when_disabled() -> None:
    assert build_cascade(JudgeConfig()) is None
    assert build_cascade(VerifierConfig(enabled=False)) is None

def test_factories_and_cascade_scaffold_behavior_when_enabled() -> None:
    rr = build_reranker(RerankConfig(enabled=True))
    assert isinstance(rr, CrossEncoderReranker)

    with pytest.raises(NotImplementedError):
        build_reranker(RerankConfig(enabled=True, backend="onnx"))

    cascade = build_cascade(VerifierConfig(enabled=True))
    assert isinstance(cascade, Cascade)
    assert [s.name for s in cascade.stages] == ["integrity", "outlier", "relevance_gate"]

    cascade_with_nli = build_cascade(
        VerifierConfig(enabled=True, nli=NLIStageConfig(enabled=True))
    )
    assert isinstance(cascade_with_nli, Cascade)
    assert [s.name for s in cascade_with_nli.stages] == [
        "integrity",
        "outlier",
        "relevance_gate",
        "nli",
    ]

    empty_res = Cascade(stages=[], config=VerifierConfig()).run(
        "q", [], CascadeContext(config=VerifierConfig())
    )
    assert empty_res.results == {}