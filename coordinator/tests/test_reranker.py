"""Tests for CrossEncoderReranker and its /api/v1/query integration."""
from __future__ import annotations

import math
import time
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coordinator.app.api.v1 import endpoints
from coordinator.app.rerank import CrossEncoderReranker, build_reranker
from coordinator.app.tasr.router import TrustAwareRouter
from shared.config import JudgeConfig, RerankConfig


class StubCrossEncoderModel:
    """Deterministic stub mimicking sentence_transformers.CrossEncoder."""

    def __init__(self, logits_by_text: dict[str, float]) -> None:
        self.logits_by_text = logits_by_text
        self.calls: list[list[tuple[str, str]]] = []

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        activation_fct: Any = None,
    ) -> list[float]:
        self.calls.append(list(pairs))
        return [self.logits_by_text[passage] for _, passage in pairs]


# ---------------------------------------------------------------------------
# Unit tests for CrossEncoderReranker (offline, stubbed model)
# ---------------------------------------------------------------------------


def test_sigmoid_normalization_ordering_and_range() -> None:
    stub = StubCrossEncoderModel({"low": -4.0, "mid": 0.0, "high": 4.0})
    reranker = CrossEncoderReranker(normalization="sigmoid", _model_instance=stub)

    scores = reranker.score("query", ["low", "mid", "high"])

    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[0] < scores[1] < scores[2]
    assert scores[1] == pytest.approx(0.5)
    assert scores[2] == pytest.approx(1.0 / (1.0 + math.exp(-4.0)))


def test_minmax_normalization_and_zero_spread() -> None:
    stub = StubCrossEncoderModel({"a": -2.0, "b": 0.0, "c": 6.0})
    reranker = CrossEncoderReranker(normalization="minmax", _model_instance=stub)

    scores = reranker.score("query", ["a", "b", "c"])
    assert scores == pytest.approx([0.0, 0.25, 1.0])

    flat_stub = StubCrossEncoderModel({"x": 3.0, "y": 3.0})
    flat_reranker = CrossEncoderReranker(
        normalization="minmax", _model_instance=flat_stub
    )
    assert flat_reranker.score("query", ["x", "y"]) == pytest.approx([0.5, 0.5])


def test_empty_input_returns_empty_and_does_not_load_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_calls = 0

    def fail_load(self: CrossEncoderReranker) -> Any:
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("_load_model must not be called for empty input")

    monkeypatch.setattr(CrossEncoderReranker, "_load_model", fail_load)
    reranker = CrossEncoderReranker()

    assert reranker.score("query", []) == []
    assert load_calls == 0


def test_duplicate_passages_are_scored_once_per_call() -> None:
    stub = StubCrossEncoderModel({"dup": 2.0, "other": -1.0})
    reranker = CrossEncoderReranker(normalization="sigmoid", _model_instance=stub)

    scores = reranker.score("q", ["dup", "other", "dup", "dup"])

    assert len(scores) == 4
    assert scores[0] == scores[2] == scores[3]
    assert scores[0] > scores[1]
    # Only 2 unique pairs should have been passed to the underlying model
    assert len(stub.calls) == 1
    assert stub.calls[0] == [("q", "dup"), ("q", "other")]


def test_lazy_load_runs_once_across_multiple_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_calls = 0
    stub = StubCrossEncoderModel({"p1": 1.0, "p2": -1.0})

    def fake_load(self: CrossEncoderReranker) -> Any:
        nonlocal load_calls
        load_calls += 1
        return stub

    monkeypatch.setattr(CrossEncoderReranker, "_load_model", fake_load)
    reranker = CrossEncoderReranker()
    assert reranker._model is None

    reranker.score("q1", ["p1"])
    reranker.score("q2", ["p2"])
    assert load_calls == 1


@pytest.mark.parametrize(
    ("query", "passages"),
    [
        (123, ["valid"]),
        ("valid", "not-a-list"),
        ("valid", ["ok", 456]),
        ("valid", [None]),
    ],
)
def test_non_string_inputs_raise_type_error(query: Any, passages: Any) -> None:
    stub = StubCrossEncoderModel({})
    reranker = CrossEncoderReranker(_model_instance=stub)

    with pytest.raises(TypeError):
        reranker.score(query, passages)


def test_factory_builds_cross_encoder_with_config_values() -> None:
    cfg = RerankConfig(
        enabled=True,
        model="local/mock-model",
        device="cpu",
        batch_size=16,
        max_length=256,
        normalization="minmax",
        local_files_only=True,
    )
    rr = build_reranker(cfg)
    assert isinstance(rr, CrossEncoderReranker)
    assert rr.model_name == "local/mock-model"
    assert rr.batch_size == 16
    assert rr.max_length == 256
    assert rr.normalization == "minmax"
    assert rr._model is None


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


@pytest.fixture
def query_client(monkeypatch: pytest.MonkeyPatch):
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
                {"content": "irrelevant high retrieval", "score": 0.95, "metadata": {}},
                {"content": "relevant lower retrieval", "score": 0.60, "metadata": {}},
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


def test_query_endpoint_orders_by_rerank_score_when_enabled(
    query_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = StubCrossEncoderModel(
        {
            "irrelevant high retrieval": -3.0,
            "relevant lower retrieval": 3.0,
        }
    )
    cfg = JudgeConfig(
        rerank={"enabled": True, "normalization": "sigmoid"},
        ranking={"mode": "rerank"},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(
        endpoints,
        "reranker",
        CrossEncoderReranker(normalization="sigmoid", _model_instance=stub),
    )

    resp = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    sources = resp.json()["sources"]
    assert [s["content"] for s in sources] == [
        "relevant lower retrieval",
        "irrelevant high retrieval",
    ]
    assert sources[0]["rank_score"] > sources[1]["rank_score"]


def test_query_endpoint_byte_identical_when_rerank_disabled(
    query_client: TestClient,
) -> None:
    resp = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    sources = resp.json()["sources"]
    assert [s["content"] for s in sources] == [
        "irrelevant high retrieval",
        "relevant lower retrieval",
    ]
    assert set(sources[0].keys()) == {
        "content",
        "score",
        "metadata",
        "node_id",
        "trust_score",
        "rank_score",
    }
    assert sources[0]["rank_score"] == pytest.approx(0.95)


def test_raising_reranker_with_fail_open_falls_back_to_legacy(
    query_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BrokenReranker:
        name = "broken"

        def score(self, query: str, passages: list[str]) -> list[float]:
            raise RuntimeError("model exploded")

    cfg = JudgeConfig(
        rerank={"enabled": True},
        verifier={"fail_open": True},
        ranking={"mode": "rerank"},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", _BrokenReranker())

    resp = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    sources = resp.json()["sources"]
    assert [s["content"] for s in sources] == [
        "irrelevant high retrieval",
        "relevant lower retrieval",
    ]
    assert sources[0]["rank_score"] == pytest.approx(0.95)

def test_raising_reranker_with_fail_open_false_returns_503(
    query_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BrokenReranker:
        name = "broken"

        def score(self, query: str, passages: list[str]) -> list[float]:
            raise RuntimeError("model exploded")

    cfg = JudgeConfig(
        rerank={"enabled": True},
        verifier={"fail_open": False},
        ranking={"mode": "rerank"},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", _BrokenReranker())

    resp = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 503


    
def test_lazy_reranker_is_cached_across_requests(
    query_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_calls = 0
    stub = StubCrossEncoderModel(
        {
            "irrelevant high retrieval": -1.0,
            "relevant lower retrieval": 2.0,
        }
    )

    def fake_build(cfg: JudgeConfig) -> CrossEncoderReranker:
        nonlocal build_calls
        build_calls += 1
        return CrossEncoderReranker(normalization="sigmoid", _model_instance=stub)

    cfg = JudgeConfig(
        rerank={"enabled": True},
        ranking={"mode": "rerank"},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", None)
    monkeypatch.setattr(endpoints, "build_reranker", fake_build)

    resp1 = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    resp2 = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp1.status_code == 200
    assert resp2.status_code == 200
    assert build_calls == 1
    assert endpoints.reranker is not None


def test_timeout_reranker_with_fail_open_falls_back_to_legacy(
    query_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _SlowReranker:
        name = "slow"

        def score(self, query: str, passages: list[str]) -> list[float]:
            time.sleep(0.25)
            return [0.9 for _ in passages]

    cfg = JudgeConfig(
        rerank={"enabled": True, "timeout_s": 0.05},
        verifier={"fail_open": True},
        ranking={"mode": "rerank"},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", _SlowReranker())

    resp = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    sources = resp.json()["sources"]
    assert [s["content"] for s in sources] == [
        "irrelevant high retrieval",
        "relevant lower retrieval",
    ]


def test_max_candidates_caps_passages_sent_to_reranker(
    query_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_passages: list[str] = []

    class _RecordingReranker:
        name = "recording"

        def score(self, query: str, passages: list[str]) -> list[float]:
            seen_passages.extend(passages)
            return [0.8 for _ in passages]

    cfg = JudgeConfig(
        rerank={"enabled": True, "max_candidates": 1},
        ranking={"mode": "rerank"},
    )
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", _RecordingReranker())

    resp = query_client.post(
        "/api/v1/query", json={"query": "finance question", "use_llm": False}
    )
    assert resp.status_code == 200
    assert seen_passages == ["irrelevant high retrieval"]
    assert len(resp.json()["sources"]) == 1


# ---------------------------------------------------------------------------
# Slow integration test (real model — run manually with `pytest -m slow`)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_cross_encoder_ranks_relevant_above_irrelevant() -> None:
    reranker = CrossEncoderReranker(
        model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
        normalization="sigmoid",
        local_files_only=False,
    )
    query = "How does aperture affect depth of field in photography?"
    passages = [
        "For a crisp sourdough crust, bake in a preheated Dutch oven at 250 degrees Celsius.",
        "A wider aperture with a smaller f-number creates a shallower depth of field and blurs the background.",
    ]

    scores = reranker.score(query, passages)

    assert len(scores) == 2
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[1] > scores[0]


    