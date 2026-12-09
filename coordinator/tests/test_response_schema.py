"""Unit and endpoint tests for Task 4 backward-compatible response schema additions."""
from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coordinator.app.api.v1 import endpoints
from coordinator.app.rerank import CrossEncoderReranker
from coordinator.app.tasr.router import TrustAwareRouter
from shared.config import JudgeConfig
from shared.schemas.common import QueryResponse, RoutingInfo, RoutingStrategy, SourceResult

LEGACY_SOURCE_KEYS = {
    "content",
    "score",
    "metadata",
    "node_id",
    "trust_score",
    "rank_score",
}
LEGACY_ROUTING_KEYS = {
    "strategy_used",
    "selected_nodes",
    "trust_scores",
    "total_nodes_queried",
    "failed_nodes",
}


# ---------------------------------------------------------------------------
# Schema-level serialization tests
# ---------------------------------------------------------------------------


def test_source_result_omits_judge_fields_when_none() -> None:
    src = SourceResult(
        content="chunk text",
        score=0.9,
        metadata={"doc": 1},
        node_id="node-1",
        trust_score=0.8,
        rank_score=0.72,
    )
    dumped = src.model_dump()
    assert set(dumped.keys()) == LEGACY_SOURCE_KEYS

    parsed = json.loads(src.model_dump_json())
    assert set(parsed.keys()) == LEGACY_SOURCE_KEYS


def test_source_result_includes_populated_judge_fields_including_zero() -> None:
    src = SourceResult(
        content="chunk text",
        score=0.9,
        metadata={},
        node_id="node-1",
        trust_score=0.8,
        rank_score=0.0,
        rerank_score=0.0,
        verdict="accept",
        verifier_confidence=0.0,
        stage_exited="relevance_gate",
    )
    dumped = json.loads(src.model_dump_json())
    assert dumped["rerank_score"] == 0.0
    assert dumped["verdict"] == "accept"
    assert dumped["verifier_confidence"] == 0.0
    assert dumped["stage_exited"] == "relevance_gate"


def test_routing_info_omits_verifier_when_none_and_includes_when_set() -> None:
    legacy_info = RoutingInfo(
        strategy_used=RoutingStrategy.TASR,
        selected_nodes=["node-1"],
        trust_scores={"node-1": 0.9},
        total_nodes_queried=1,
        failed_nodes=[],
    )
    assert set(json.loads(legacy_info.model_dump_json()).keys()) == LEGACY_ROUTING_KEYS

    verifier_summary = {
        "stage_counts": {"integrity": 5, "outlier": 4},
        "timings_ms": {"integrity": 1.2, "outlier": 0.4},
        "rejected_count": 1,
    }
    verified_info = RoutingInfo(
        strategy_used=RoutingStrategy.TASR,
        selected_nodes=["node-1"],
        trust_scores={"node-1": 0.9},
        total_nodes_queried=1,
        failed_nodes=[],
        verifier=verifier_summary,
    )
    parsed = json.loads(verified_info.model_dump_json())
    assert parsed["verifier"] == verifier_summary


def test_query_response_preserves_null_answer_while_omitting_unset_judge_fields() -> None:
    resp = QueryResponse(
        answer=None,
        sources=[
            SourceResult(
                content="passage",
                score=0.5,
                metadata={},
                node_id="node-1",
                trust_score=1.0,
                rank_score=0.5,
            )
        ],
        routing_info=RoutingInfo(strategy_used=RoutingStrategy.TASR),
    )
    parsed = json.loads(resp.model_dump_json())
    assert "answer" in parsed and parsed["answer"] is None
    assert set(parsed["sources"][0].keys()) == LEGACY_SOURCE_KEYS
    assert "verifier" not in parsed["routing_info"]


# ---------------------------------------------------------------------------
# Endpoint-level tests (/api/v1/query)
# ---------------------------------------------------------------------------


class _StubModel:
    def __init__(self, logits_by_text: dict[str, float]) -> None:
        self._logits = logits_by_text

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> list[float]:
        return [self._logits[passage] for _, passage in pairs]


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


@pytest.fixture
def schema_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    client = TestClient(app)

    router = TrustAwareRouter(
        k_route=2,
        cold_start_s0=1.0,
        warmup_queries=0,
        explore_interval=0,
        defense_mode="rel_cons_agr",
    )
    registry = {
        "cid-1": {
            "node_id": "node-1",
            "status": "healthy",
            "domain": "finance",
            "centroid": [1.0, 0.0],
            "profile_centroids": [[1.0, 0.0]],
            "doc_embeddings": [[1.0, 0.0]],
            "authorized": True,
        }
    }
    nodes_payload = {
        "node-1": {
            "results": [
                {"content": "irrelevant chunk", "score": 0.90, "metadata": {}},
                {"content": "relevant chunk", "score": 0.60, "metadata": {}},
            ],
            "doc_embeddings": [[1.0, 0.0], [1.0, 0.0]],
        }
    }
    server = _FakeFlowerServer(registry=registry, nodes_payload=nodes_payload)

    monkeypatch.setattr(endpoints, "embedder", _FakeEmbedder())
    monkeypatch.setattr(endpoints, "tasr_router", router)
    monkeypatch.setattr(endpoints, "get_flower_server", lambda: server)
    monkeypatch.setattr(endpoints, "judge_config", JudgeConfig())
    monkeypatch.setattr(endpoints, "reranker", None)
    return client


def test_endpoint_omits_all_judge_fields_when_features_disabled(
    schema_client: TestClient,
) -> None:
    resp = schema_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    body = resp.json()

    assert "answer" in body and body["answer"] is None
    assert set(body["routing_info"].keys()) == LEGACY_ROUTING_KEYS
    for src in body["sources"]:
        assert set(src.keys()) == LEGACY_SOURCE_KEYS


@pytest.mark.parametrize("ranking_mode", ["rerank", "legacy"])
def test_endpoint_emits_rerank_score_only_when_rerank_enabled(
    schema_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    ranking_mode: str,
) -> None:
    stub = _StubModel({"irrelevant chunk": -2.0, "relevant chunk": 2.0})
    cfg = JudgeConfig(
        rerank={"enabled": True, "normalization": "sigmoid"},
        ranking={"mode": ranking_mode},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(
        endpoints,
        "reranker",
        CrossEncoderReranker(normalization="sigmoid", _model_instance=stub),
    )

    resp = schema_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    body = resp.json()

    assert "verifier" not in body["routing_info"]
    for src in body["sources"]:
        assert "rerank_score" in src
        assert 0.0 <= src["rerank_score"] <= 1.0
        assert "verdict" not in src
        assert "verifier_confidence" not in src
        assert "stage_exited" not in src


def test_endpoint_omits_rerank_score_on_fail_open_fallback(
    schema_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenReranker:
        name = "broken"

        def score(self, query: str, passages: list[str]) -> list[float]:
            raise RuntimeError("reranker failed")

    cfg = JudgeConfig(
        rerank={"enabled": True},
        verifier={"fail_open": True},
        ranking={"mode": "rerank"},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", _BrokenReranker())

    resp = schema_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    for src in resp.json()["sources"]:
        assert set(src.keys()) == LEGACY_SOURCE_KEYS


def test_openapi_schema_exposes_source_and_routing_properties() -> None:
    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    schemas = app.openapi()["components"]["schemas"]

    source_props = set(schemas["SourceResult"]["properties"].keys())
    assert LEGACY_SOURCE_KEYS.issubset(source_props)
    assert {"rerank_score", "verdict", "verifier_confidence", "stage_exited"}.issubset(
        source_props
    )

    routing_props = set(schemas["RoutingInfo"]["properties"].keys())
    assert LEGACY_ROUTING_KEYS.issubset(routing_props)
    assert "verifier" in routing_props