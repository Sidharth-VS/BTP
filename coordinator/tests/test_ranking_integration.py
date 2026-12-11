"""Unit and endpoint tests for Task 7 ranking integration."""
from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coordinator.app.api.v1 import endpoints
from coordinator.app.tasr.router import TrustAwareRouter
from coordinator.app.verify import (
    Candidate,
    Cascade,
    CascadeResult,
    IntegrityStage,
    NodeStatsStore,
    OutlierStage,
    RelevanceGateStage,
    StageResult,
    Verdict,
    rank_candidates,
)
from shared.config import JudgeConfig, RelevanceGateConfig, VerifierConfig


def _fixed_fixture() -> tuple[list[Candidate], CascadeResult]:
    """Fixed 4-candidate fixture separating legacy vs. rerank*trust*confidence order."""
    candidates = [
        # High retrieval, moderate rerank, high verifier confidence (ACCEPT)
        Candidate(
            idx=0,
            text="chunk-0",
            node_id="node-a",
            node_trust=0.90,
            retrieval_score=0.95,
            returned_embedding=[1.0, 0.0],
            recomputed_embedding=[1.0, 0.0],
            rerank_score=0.60,
        ),
        # Lower retrieval, highest rerank, low verifier confidence (UNCERTAIN)
        Candidate(
            idx=1,
            text="chunk-1",
            node_id="node-b",
            node_trust=0.90,
            retrieval_score=0.50,
            returned_embedding=[1.0, 0.0],
            recomputed_embedding=[1.0, 0.0],
            rerank_score=0.95,
        ),
        # Mid retrieval, high rerank, high verifier confidence (ACCEPT) -> wins in rerank mode
        Candidate(
            idx=2,
            text="chunk-2",
            node_id="node-c",
            node_trust=0.80,
            retrieval_score=0.70,
            returned_embedding=[1.0, 0.0],
            recomputed_embedding=[1.0, 0.0],
            rerank_score=0.90,
        ),
        # Highest retrieval & rerank, but REJECTED -> must always be dropped
        Candidate(
            idx=3,
            text="chunk-rejected",
            node_id="node-d",
            node_trust=1.00,
            retrieval_score=0.99,
            returned_embedding=[1.0, 0.0],
            recomputed_embedding=[1.0, 0.0],
            rerank_score=0.99,
        ),
    ]
    cascade_result = CascadeResult(
        results={
            0: StageResult(verdict=Verdict.ACCEPT, confidence=0.85, stage="relevance_gate"),
            1: StageResult(verdict=Verdict.UNCERTAIN, confidence=0.50, stage="nli"),
            2: StageResult(verdict=Verdict.ACCEPT, confidence=0.95, stage="relevance_gate"),
            3: StageResult(verdict=Verdict.REJECT, confidence=0.98, stage="nli"),
        },
        stage_counts={"integrity": 4, "outlier": 4, "relevance_gate": 4, "nli": 2},
        timings_ms={"integrity": 0.1, "outlier": 0.1, "relevance_gate": 0.1, "nli": 1.0},
    )
    return candidates, cascade_result


# ---------------------------------------------------------------------------
# Pure ranking helper unit tests
# ---------------------------------------------------------------------------


def test_rank_candidates_legacy_and_rerank_modes_on_fixed_fixture() -> None:
    candidates, cascade_result = _fixed_fixture()

    # Legacy mode: retrieval_score * node_trust; REJECT (idx=3) still dropped
    legacy_out = rank_candidates(candidates, cascade_result, ranking_mode="legacy")
    assert legacy_out.effective_mode == "legacy"
    assert legacy_out.rejected_count == 1
    assert legacy_out.all_rejected is False
    assert [item.candidate.idx for item in legacy_out.ranked] == [0, 2, 1]
    assert legacy_out.ranked[0].rank_score == pytest.approx(0.95 * 0.90)
    assert legacy_out.ranked[1].rank_score == pytest.approx(0.70 * 0.80)
    assert legacy_out.ranked[2].rank_score == pytest.approx(0.50 * 0.90)

    # Rerank mode: rerank_score * node_trust * verifier_confidence
    # idx=2: 0.90 * 0.80 * 0.95 = 0.684
    # idx=0: 0.60 * 0.90 * 0.85 = 0.459
    # idx=1: 0.95 * 0.90 * 0.50 = 0.4275 (verifier confidence demotes idx=1 below idx=0)
    rerank_out = rank_candidates(candidates, cascade_result, ranking_mode="rerank")
    assert rerank_out.effective_mode == "rerank"
    assert rerank_out.rejected_count == 1
    assert rerank_out.all_rejected is False
    assert [item.candidate.idx for item in rerank_out.ranked] == [2, 0, 1]
    assert rerank_out.ranked[0].rank_score == pytest.approx(0.90 * 0.80 * 0.95)
    assert rerank_out.ranked[1].rank_score == pytest.approx(0.60 * 0.90 * 0.85)
    assert rerank_out.ranked[2].rank_score == pytest.approx(0.95 * 0.90 * 0.50)


def test_rank_candidates_rerank_without_verifier_uses_unit_confidence() -> None:
    candidates, _ = _fixed_fixture()
    out = rank_candidates(candidates[:3], cascade_result=None, ranking_mode="rerank")
    assert out.effective_mode == "rerank"
    assert out.rejected_count == 0
    assert out.all_rejected is False
    # Without verifier, verifier_confidence defaults to 1.0 -> idx=1 (0.855) > idx=2 (0.72) > idx=0 (0.54)
    assert [item.candidate.idx for item in out.ranked] == [1, 2, 0]
    assert out.ranked[0].rank_score == pytest.approx(0.95 * 0.90)


def test_rank_candidates_all_rejected_sets_flag_and_returns_empty() -> None:
    candidates, _ = _fixed_fixture()
    all_rej_cascade = CascadeResult(
        results={
            c.idx: StageResult(verdict=Verdict.REJECT, confidence=1.0, stage="integrity")
            for c in candidates
        },
        stage_counts={"integrity": len(candidates)},
        timings_ms={"integrity": 0.2},
    )

    out = rank_candidates(candidates, all_rej_cascade, ranking_mode="rerank")
    assert out.ranked == []
    assert out.rejected_count == len(candidates)
    assert out.all_rejected is True


def test_rank_candidates_empty_input_is_not_all_rejected() -> None:
    empty_cascade = CascadeResult(results={}, stage_counts={}, timings_ms={})
    out = rank_candidates([], empty_cascade, ranking_mode="rerank")
    assert out.ranked == []
    assert out.rejected_count == 0
    assert out.all_rejected is False


def test_rank_candidates_mixed_rerank_availability_falls_back_to_legacy_for_whole_query() -> None:
    candidates, cascade_result = _fixed_fixture()
    # One surviving candidate is missing rerank_score -> entire query must use legacy scale
    candidates[1].rerank_score = None

    out = rank_candidates(candidates, cascade_result, ranking_mode="rerank")
    assert out.effective_mode == "legacy"
    assert out.rejected_count == 1
    assert [item.candidate.idx for item in out.ranked] == [0, 2, 1]
    assert out.ranked[0].rank_score == pytest.approx(0.95 * 0.90)
    assert out.ranked[1].rank_score == pytest.approx(0.70 * 0.80)
    assert out.ranked[2].rank_score == pytest.approx(0.50 * 0.90)


# ---------------------------------------------------------------------------
# Endpoint integration tests (/api/v1/query)
# ---------------------------------------------------------------------------


class _FakeAdmission:
    def get_fingerprint_for_node(self, node_id: str) -> str | None:
        return None

    def get_fingerprint_trust_state(self, fp: str) -> dict[str, Any] | None:
        return None

    def save_fingerprint_trust_state(self, fp: str, state: dict[str, Any]) -> None:
        pass


class _FakeBroker:
    def __init__(self, nodes_payload: dict[str, Any]) -> None:
        self._payload = {"nodes": nodes_payload}

    def submit_query(self, **kwargs: Any) -> dict[str, Any]:
        return self._payload


class _FakeFlowerServer:
    def __init__(self, registry: dict[str, Any], nodes_payload: dict[str, Any]) -> None:
        self._registry = registry
        self.broker = _FakeBroker(nodes_payload)
        self.admission_manager = _FakeAdmission()

    def get_node_registry(self) -> dict[str, Any]:
        return self._registry


class _FakeEmbedder:
    dimension = 2

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _SpySynthesizer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Any]]] = []

    def synthesize(self, query: str, sources: list[Any]) -> str:
        self.calls.append((query, list(sources)))
        return f"synthesized from {len(sources)} source(s)"


def _setup_endpoint_app(
    monkeypatch: pytest.MonkeyPatch,
    nodes_payload: dict[str, Any],
    cfg: JudgeConfig,
    *,
    reranker_obj: Any = None,
    cascade_obj: Any = None,
) -> tuple[TestClient, _SpySynthesizer]:
    router = TrustAwareRouter(
        k_route=len(nodes_payload),
        cold_start_s0=1.0,
        warmup_queries=0,
        explore_interval=0,
        defense_mode="rel_cons_agr",
    )
    registry = {
        f"cid-{nid}": {
            "node_id": nid,
            "status": "healthy",
            "domain": "medical",
            "centroid": [1.0, 0.0],
            "profile_centroids": [[1.0, 0.0]],
            "doc_embeddings": [[1.0, 0.0]],
            "authorized": True,
        }
        for nid in nodes_payload
    }
    server = _FakeFlowerServer(registry=registry, nodes_payload=nodes_payload)
    spy_synth = _SpySynthesizer()

    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    client = TestClient(app)

    monkeypatch.setattr(endpoints, "embedder", _FakeEmbedder())
    monkeypatch.setattr(endpoints, "tasr_router", router)
    monkeypatch.setattr(endpoints, "get_flower_server", lambda: server)
    monkeypatch.setattr(endpoints, "synthesizer", spy_synth)
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", reranker_obj)
    monkeypatch.setattr(endpoints, "verifier_cascade", cascade_obj)
    monkeypatch.setattr(endpoints, "verifier_node_stats", NodeStatsStore(persist_path=None))
    return client, spy_synth


def test_endpoint_both_ranking_modes_on_fixed_fixture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes_payload = {
        "node-a": {
            "results": [
                {"content": "high-ret low-conf", "score": 0.95, "metadata": {}},
                {"content": "mid-ret high-conf", "score": 0.60, "metadata": {}},
                {"content": "rejected chunk", "score": 0.99, "metadata": {}},
            ],
            "doc_embeddings": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        }
    }

    class _FixedReranker:
        name = "fixed"

        def score(self, query: str, passages: list[str]) -> list[float]:
            mapping = {
                "high-ret low-conf": 0.70,   # relevance_gate -> UNCERTAIN (conf 0.5)
                "mid-ret high-conf": 0.85,   # relevance_gate -> ACCEPT (conf 0.85)
                "rejected chunk": 0.05,      # relevance_gate -> REJECT
            }
            return [mapping[p] for p in passages]

    def _run_mode(mode: str) -> tuple[dict[str, Any], _SpySynthesizer]:
        cfg = JudgeConfig(
            rerank={"enabled": True},
            verifier={
                "enabled": True,
                "integrity": {"enabled": True},
                "outlier": {"enabled": True},
                "relevance_gate": {"enabled": True, "reject_below": 0.20, "accept_above": 0.80},
                "nli": {"enabled": False},
            },
            ranking={"mode": mode},
        )
        cascade = Cascade(
            stages=[
                IntegrityStage(cfg.verifier.integrity),
                OutlierStage(cfg.verifier.outlier),
                RelevanceGateStage(cfg.verifier.relevance_gate),
            ],
            config=cfg.verifier,
        )
        client, spy_synth = _setup_endpoint_app(
            monkeypatch,
            nodes_payload,
            cfg,
            reranker_obj=_FixedReranker(),
            cascade_obj=cascade,
        )
        resp = client.post(
            "/api/v1/query", json={"query": "clinical question", "use_llm": True}
        )
        assert resp.status_code == 200
        return resp.json(), spy_synth

    # Legacy mode: retrieval_score * trust (1.0) -> high-ret (0.95) > mid-ret (0.60); rejected dropped
    legacy_body, legacy_synth = _run_mode("legacy")
    assert [s["content"] for s in legacy_body["sources"]] == [
        "high-ret low-conf",
        "mid-ret high-conf",
    ]
    assert legacy_body["sources"][0]["rank_score"] == pytest.approx(0.95)
    assert legacy_body["sources"][1]["rank_score"] == pytest.approx(0.60)
    assert legacy_body["routing_info"]["verifier"]["rejected_count"] == 1
    assert legacy_body["routing_info"]["verifier"]["all_rejected"] is False
    # Rejected chunk never enters LLM synthesis context
    assert len(legacy_synth.calls) == 1
    assert [s.content for s in legacy_synth.calls[0][1]] == [
        "high-ret low-conf",
        "mid-ret high-conf",
    ]

    # Rerank mode: rerank_score * trust * verifier_confidence
    # mid-ret high-conf: 0.85 * 1.0 * 0.85 = 0.7225
    # high-ret low-conf: 0.70 * 1.0 * 0.50 = 0.3500
    rerank_body, rerank_synth = _run_mode("rerank")
    assert [s["content"] for s in rerank_body["sources"]] == [
        "mid-ret high-conf",
        "high-ret low-conf",
    ]
    assert rerank_body["sources"][0]["rank_score"] == pytest.approx(0.85 * 1.0 * 0.85)
    assert rerank_body["sources"][1]["rank_score"] == pytest.approx(0.70 * 1.0 * 0.50)
    assert rerank_body["routing_info"]["verifier"]["all_rejected"] is False
    assert [s.content for s in rerank_synth.calls[0][1]] == [
        "mid-ret high-conf",
        "high-ret low-conf",
    ]


def test_endpoint_all_rejected_returns_empty_null_answer_flag_and_skips_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes_payload = {
        "node-a": {
            "results": [
                {"content": "spoofed chunk 1", "score": 0.95, "metadata": {}},
                {"content": "spoofed chunk 2", "score": 0.90, "metadata": {}},
            ],
            # Orthogonal embeddings fail IntegrityStage cosine check -> all rejected
            "doc_embeddings": [[0.0, 1.0], [0.0, 1.0]],
        }
    }
    cfg = JudgeConfig(
        rerank={"enabled": False},
        verifier={
            "enabled": True,
            "integrity": {"enabled": True, "min_embedding_cosine": 0.90},
            "outlier": {"enabled": False},
            "relevance_gate": {"enabled": False},
            "nli": {"enabled": False},
        },
        ranking={"mode": "legacy"},
    )
    cascade = Cascade(
        stages=[IntegrityStage(cfg.verifier.integrity)],
        config=cfg.verifier,
    )
    client, spy_synth = _setup_endpoint_app(
        monkeypatch, nodes_payload, cfg, cascade_obj=cascade
    )

    resp = client.post(
        "/api/v1/query", json={"query": "clinical question", "use_llm": True}
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["sources"] == []
    assert "answer" in body and body["answer"] is None
    assert body["routing_info"]["verifier"]["all_rejected"] is True
    assert body["routing_info"]["verifier"]["rejected_count"] == 2
    # Critical: LLM must NOT be called with empty evidence
    assert spy_synth.calls == []


def test_endpoint_mixed_rerank_availability_falls_back_to_legacy_for_whole_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes_payload = {
        "node-a": {
            "results": [
                {"content": "chunk-a", "score": 0.92, "metadata": {}},
                {"content": "chunk-b", "score": 0.50, "metadata": {}},
            ],
            "doc_embeddings": [[1.0, 0.0], [1.0, 0.0]],
        }
    }

    class _PartialReranker:
        name = "partial"

        def score(self, query: str, passages: list[str]) -> list[Any]:
            # Missing rerank score for chunk-a, high score for chunk-b -> mixed availability
            return [None, 0.99]

    cfg = JudgeConfig(
        rerank={"enabled": True},
        verifier={"enabled": False},
        ranking={"mode": "rerank"},
    )
    client, _ = _setup_endpoint_app(
        monkeypatch,
        nodes_payload,
        cfg,
        reranker_obj=_PartialReranker(),
    )

    resp = client.post(
        "/api/v1/query", json={"query": "clinical question", "use_llm": False}
    )
    assert resp.status_code == 200
    body = resp.json()

    # Entire query falls back to legacy scoring (chunk-a 0.92 > chunk-b 0.50) without mixing scales
    assert [s["content"] for s in body["sources"]] == ["chunk-a", "chunk-b"]
    assert body["sources"][0]["rank_score"] == pytest.approx(0.92)
    assert body["sources"][1]["rank_score"] == pytest.approx(0.50)