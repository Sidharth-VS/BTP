"""Unit, cascade-spy, endpoint, and slow real-model tests for Task 6 (NLIStage)."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coordinator.app.api.v1 import endpoints
from coordinator.app.rerank import CrossEncoderReranker
from coordinator.app.tasr.router import TrustAwareRouter
from coordinator.app.verify import (
    Candidate,
    Cascade,
    CascadeContext,
    IntegrityStage,
    NLIModel,
    NLIStage,
    NodeStatsStore,
    OutlierStage,
    RelevanceGateStage,
    StageResult,
    Verdict,
)
from shared.config import JudgeConfig, NLIStageConfig, RelevanceGateConfig, VerifierConfig


def _make_candidate(
    idx: int,
    text: str,
    node_id: str,
    *,
    node_trust: float = 0.9,
    retrieval_score: float = 0.8,
    rerank_score: float | None = 0.55,
    embedding: list[float] | None = None,
) -> Candidate:
    vec = [1.0, 0.0] if embedding is None else embedding
    return Candidate(
        idx=idx,
        text=text,
        node_id=node_id,
        node_trust=node_trust,
        retrieval_score=retrieval_score,
        returned_embedding=vec,
        recomputed_embedding=vec,
        rerank_score=rerank_score,
    )


class _StubNLIModel:
    """Controlled-probability NLI stub keyed by (premise, hypothesis) or hypothesis text."""

    def __init__(
        self,
        probs_by_hypothesis: dict[str, dict[str, float]] | None = None,
        probs_by_pair: dict[tuple[str, str], dict[str, float]] | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.probs_by_hypothesis = probs_by_hypothesis or {}
        self.probs_by_pair = probs_by_pair or {}
        self.delay_s = delay_s
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        self.calls.append(list(pairs))
        if self.delay_s > 0.0:
            time.sleep(self.delay_s)
        out: list[dict[str, float]] = []
        for premise, hypothesis in pairs:
            if (premise, hypothesis) in self.probs_by_pair:
                out.append(self.probs_by_pair[(premise, hypothesis)])
            elif hypothesis in self.probs_by_hypothesis:
                out.append(self.probs_by_hypothesis[hypothesis])
            else:
                out.append({"contradiction": 0.1, "entailment": 0.1, "neutral": 0.8})
        return out


# ---------------------------------------------------------------------------
# NLIModel wrapper & dynamic id2label tests
# ---------------------------------------------------------------------------


def test_nli_model_reads_non_default_id2label_and_computes_softmax() -> None:
    """Non-default label order: {0: NEUTRAL, 1: CONTRADICTION, 2: ENTAILMENT}."""

    class _FakeCrossEncoder:
        def __init__(self) -> None:
            self.model = SimpleNamespace(
                config=SimpleNamespace(
                    id2label={0: "NEUTRAL", 1: "Contradiction", 2: "entailment"}
                )
            )
            self.received_pairs: list[tuple[str, str]] = []

        def predict(
            self,
            pairs: list[tuple[str, str]],
            batch_size: int = 32,
            show_progress_bar: bool = False,
            activation_fct: Any = None,
        ) -> list[list[float]]:
            self.received_pairs.extend(pairs)
            return [
                [0.0, 6.0, -2.0],  # col 1 -> contradiction
                [-1.0, -3.0, 5.0],  # col 2 -> entailment
                [4.0, -1.0, -1.0],  # col 0 -> neutral
            ]

    fake = _FakeCrossEncoder()
    wrapper = NLIModel(max_length=16, _model_instance=fake)
    probs = wrapper.predict(
        [
            ("anchor text", "contradicting claim"),
            ("anchor text", "entailed claim"),
            ("anchor text", "neutral claim"),
        ]
    )

    assert len(probs) == 3
    for row in probs:
        assert set(row.keys()) == {"contradiction", "entailment", "neutral"}
        assert sum(row.values()) == pytest.approx(1.0)

    assert probs[0]["contradiction"] > 0.99
    assert probs[1]["entailment"] > 0.99
    assert probs[2]["neutral"] > 0.98


def test_nli_model_rejects_missing_or_incomplete_id2label() -> None:
    bad_model = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(id2label={0: "LABEL_0", 1: "LABEL_1"}))
    )
    with pytest.raises(ValueError, match="missing canonical labels"):
        NLIModel(_model_instance=bad_model)


def test_nli_model_empty_input_does_not_load_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_load(self: NLIModel) -> Any:
        raise AssertionError("_load_model must not be invoked for empty pairs")

    monkeypatch.setattr(NLIModel, "_load_model", _fail_load)
    wrapper = NLIModel()
    assert wrapper.predict([]) == []
    assert wrapper._model is None


# ---------------------------------------------------------------------------
# NLIStage unit tests
# ---------------------------------------------------------------------------


def test_nli_stage_verdicts_contradiction_entailment_uncertain_and_precedence() -> None:
    anchor_a = _make_candidate(0, "anchor A", "node-a", rerank_score=0.95, node_trust=1.0)
    anchor_b = _make_candidate(1, "anchor B", "node-b", rerank_score=0.90, node_trust=1.0)

    cands = [
        _make_candidate(2, "bad claim", "node-c", rerank_score=0.60),
        _make_candidate(3, "supported claim", "node-c", rerank_score=0.55),
        _make_candidate(4, "neutral claim", "node-c", rerank_score=0.50),
        _make_candidate(5, "mixed claim", "node-c", rerank_score=0.45),
    ]

    stub = _StubNLIModel(
        probs_by_hypothesis={
            "bad claim": {"contradiction": 0.91, "entailment": 0.05, "neutral": 0.04},
            "supported claim": {"contradiction": 0.02, "entailment": 0.85, "neutral": 0.13},
            "neutral claim": {"contradiction": 0.15, "entailment": 0.25, "neutral": 0.60},
        },
        # Mixed claim: anchor A entails it (0.90), anchor B contradicts it (0.85) -> REJECT wins
        probs_by_pair={
            ("anchor A", "mixed claim"): {
                "contradiction": 0.02,
                "entailment": 0.90,
                "neutral": 0.08,
            },
            ("anchor B", "mixed claim"): {
                "contradiction": 0.85,
                "entailment": 0.05,
                "neutral": 0.10,
            },
        },
    )

    cfg = VerifierConfig(
        enabled=True,
        nli=NLIStageConfig(
            enabled=True,
            anchors=2,
            contradiction_reject=0.80,
            entailment_accept=0.70,
        ),
    )
    ctx = CascadeContext(config=cfg, accepted_candidates=[anchor_a, anchor_b])
    out = NLIStage(cfg.nli, model=stub).run("q", cands, ctx)

    assert out[2].verdict is Verdict.REJECT
    assert out[2].confidence == pytest.approx(0.91)
    assert out[2].stage == "nli"

    assert out[3].verdict is Verdict.ACCEPT
    assert out[3].confidence == pytest.approx(0.85)

    assert out[4].verdict is Verdict.UNCERTAIN
    assert out[4].confidence == pytest.approx(0.5)

    assert out[5].verdict is Verdict.REJECT
    assert out[5].confidence == pytest.approx(0.85)
    assert out[5].features["max_contradiction"] == pytest.approx(0.85)
    assert out[5].features["max_entailment"] == pytest.approx(0.90)


def test_nli_stage_skips_same_node_pairs() -> None:
    anchor_a = _make_candidate(0, "anchor from A", "node-a", rerank_score=0.95)
    anchor_b = _make_candidate(1, "anchor from B", "node-b", rerank_score=0.90)

    cand_from_a = _make_candidate(2, "chunk from A", "node-a", rerank_score=0.60)
    cand_from_c = _make_candidate(3, "chunk from C", "node-c", rerank_score=0.55)

    stub = _StubNLIModel(
        probs_by_hypothesis={
            "chunk from A": {"contradiction": 0.05, "entailment": 0.85, "neutral": 0.10},
            "chunk from C": {"contradiction": 0.05, "entailment": 0.85, "neutral": 0.10},
        }
    )
    cfg = VerifierConfig(enabled=True, nli=NLIStageConfig(enabled=True, anchors=2))
    ctx = CascadeContext(config=cfg, accepted_candidates=[anchor_a, anchor_b])

    out = NLIStage(cfg.nli, model=stub).run("q", [cand_from_a, cand_from_c], ctx)

    assert len(stub.calls) == 1
    sent_pairs = stub.calls[0]
    # Same-node pair ("anchor from A", "chunk from A") must NOT be evaluated
    assert ("anchor from A", "chunk from A") not in sent_pairs
    assert ("anchor from B", "chunk from A") in sent_pairs
    assert ("anchor from A", "chunk from C") in sent_pairs
    assert ("anchor from B", "chunk from C") in sent_pairs
    assert out[2].features["pairs_evaluated"] == 1
    assert out[3].features["pairs_evaluated"] == 2

    # When the ONLY anchor is from the same node, candidate is a no-op UNCERTAIN without calling model
    stub2 = _StubNLIModel()
    ctx_same_only = CascadeContext(config=cfg, accepted_candidates=[anchor_a])
    out_same = NLIStage(cfg.nli, model=stub2).run("q", [cand_from_a], ctx_same_only)
    assert stub2.calls == []
    assert out_same[2].verdict is Verdict.UNCERTAIN
    assert out_same[2].reason == "no_cross_node_anchors"


def test_nli_stage_no_anchors_is_noop_and_never_calls_model() -> None:
    stub = _StubNLIModel()
    cfg = VerifierConfig(enabled=True, nli=NLIStageConfig(enabled=True))
    ctx = CascadeContext(config=cfg, accepted_candidates=[])
    cands = [
        _make_candidate(0, "c0", "node-a", rerank_score=0.50),
        _make_candidate(1, "c1", "node-b", rerank_score=0.40),
    ]

    out = NLIStage(cfg.nli, model=stub).run("q", cands, ctx)
    assert stub.calls == []
    assert all(res.verdict is Verdict.UNCERTAIN for res in out.values())
    assert all(res.reason == "no_anchors" for res in out.values())


def test_nli_stage_prefers_distinct_nodes_for_anchors() -> None:
    # Two high-scoring chunks from node-a and one slightly lower from node-b
    a1 = _make_candidate(0, "a1", "node-a", rerank_score=0.98, node_trust=1.0)
    a2 = _make_candidate(1, "a2", "node-a", rerank_score=0.96, node_trust=1.0)
    b1 = _make_candidate(2, "b1", "node-b", rerank_score=0.90, node_trust=1.0)
    cand = _make_candidate(3, "target", "node-c", rerank_score=0.50)

    stub = _StubNLIModel()
    cfg = VerifierConfig(enabled=True, nli=NLIStageConfig(enabled=True, anchors=2))
    ctx = CascadeContext(config=cfg, accepted_candidates=[a1, a2, b1])

    NLIStage(cfg.nli, model=stub).run("q", [cand], ctx)
    assert stub.calls[0] == [("a1", "target"), ("b1", "target")]


def test_nli_stage_respects_max_pairs_cap_in_descending_rerank_order() -> None:
    anchors = [
        _make_candidate(0, "anchor-1", "node-a", rerank_score=0.95),
        _make_candidate(1, "anchor-2", "node-b", rerank_score=0.92),
    ]
    # 3 candidates * 2 anchors = 6 pairs, but max_pairs=4 -> top 2 by rerank_score evaluated
    c_low = _make_candidate(10, "low", "node-c", rerank_score=0.35)
    c_high = _make_candidate(11, "high", "node-c", rerank_score=0.75)
    c_mid = _make_candidate(12, "mid", "node-c", rerank_score=0.60)

    stub = _StubNLIModel(
        probs_by_hypothesis={
            "high": {"contradiction": 0.90, "entailment": 0.05, "neutral": 0.05},
            "mid": {"contradiction": 0.05, "entailment": 0.85, "neutral": 0.10},
            "low": {"contradiction": 0.99, "entailment": 0.0, "neutral": 0.01},
        }
    )
    cfg = VerifierConfig(
        enabled=True, nli=NLIStageConfig(enabled=True, anchors=2, max_pairs=4)
    )
    ctx = CascadeContext(config=cfg, accepted_candidates=anchors)

    out = NLIStage(cfg.nli, model=stub).run("q", [c_low, c_high, c_mid], ctx)

    assert len(stub.calls[0]) == 4
    evaluated_hypotheses = {hyp for _, hyp in stub.calls[0]}
    assert evaluated_hypotheses == {"high", "mid"}
    assert out[11].verdict is Verdict.REJECT
    assert out[12].verdict is Verdict.ACCEPT
    assert out[10].verdict is Verdict.UNCERTAIN
    assert out[10].reason == "pair_cap_exceeded"


def test_nli_stage_timeout_degrades_to_noop_in_sync_and_async() -> None:
    anchor = _make_candidate(0, "anchor", "node-a", rerank_score=0.95)
    cand = _make_candidate(1, "candidate", "node-b", rerank_score=0.50)
    slow_stub = _StubNLIModel(delay_s=0.25)

    cfg = VerifierConfig(
        enabled=True, nli=NLIStageConfig(enabled=True, anchors=1, timeout_s=0.05)
    )
    stage = NLIStage(cfg.nli, model=slow_stub)
    ctx = CascadeContext(config=cfg, accepted_candidates=[anchor])

    sync_out = stage.run("q", [cand], ctx)
    assert sync_out[1].verdict is Verdict.UNCERTAIN
    assert sync_out[1].reason == "nli_timeout"

    async_out = asyncio.run(stage.arun("q", [cand], ctx))
    assert async_out[1].verdict is Verdict.UNCERTAIN
    assert async_out[1].reason == "nli_timeout"


# ---------------------------------------------------------------------------
# Acceptance test: NLIStage never receives candidates already decided earlier
# ---------------------------------------------------------------------------


def test_acceptance_nli_stage_never_receives_earlier_decided_candidates() -> None:
    """Spy-wrapped NLIStage receives only UNCERTAIN candidates while using ACCEPT anchors."""

    class _SpyNLIStage(NLIStage):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.seen_candidate_indices: list[int] = []
            self.seen_anchor_indices: list[int] = []

        def run(
            self, query: str, candidates: list[Candidate], ctx: CascadeContext
        ) -> dict[int, StageResult]:
            self.seen_candidate_indices.extend(c.idx for c in candidates)
            self.seen_anchor_indices.extend(c.idx for c in ctx.accepted_candidates)
            return super().run(query, candidates, ctx)

        async def arun(
            self, query: str, candidates: list[Candidate], ctx: CascadeContext
        ) -> dict[int, StageResult]:
            self.seen_candidate_indices.extend(c.idx for c in candidates)
            self.seen_anchor_indices.extend(c.idx for c in ctx.accepted_candidates)
            return await super().arun(query, candidates, ctx)

    cfg = VerifierConfig(
        enabled=True,
        relevance_gate=RelevanceGateConfig(reject_below=0.20, accept_above=0.80),
        nli=NLIStageConfig(enabled=True, anchors=2),
    )
    stub = _StubNLIModel(
        probs_by_hypothesis={
            "contradicted uncertain": {
                "contradiction": 0.92,
                "entailment": 0.03,
                "neutral": 0.05,
            },
            "entailed uncertain": {
                "contradiction": 0.02,
                "entailment": 0.88,
                "neutral": 0.10,
            },
        }
    )
    spy_nli = _SpyNLIStage(cfg.nli, model=stub)
    cascade = Cascade(
        stages=[
            IntegrityStage(cfg.integrity),
            OutlierStage(cfg.outlier),
            RelevanceGateStage(cfg.relevance_gate),
            spy_nli,
        ],
        config=cfg,
    )

    cands = [
        _make_candidate(0, "", "node-a", rerank_score=0.95),                         # REJECT at integrity
        _make_candidate(1, "trusted anchor", "node-a", rerank_score=0.95),           # ACCEPT at relevance_gate
        _make_candidate(2, "low relevance", "node-b", rerank_score=0.10),            # REJECT at relevance_gate
        _make_candidate(3, "contradicted uncertain", "node-b", rerank_score=0.55),   # UNCERTAIN -> NLI REJECT
        _make_candidate(4, "entailed uncertain", "node-c", rerank_score=0.50),       # UNCERTAIN -> NLI ACCEPT
    ]

    store = NodeStatsStore(persist_path=None)
    ctx = CascadeContext(
        config=cfg,
        node_stats=store,
        node_centroids={"node-a": [1.0, 0.0], "node-b": [1.0, 0.0], "node-c": [1.0, 0.0]},
        embedding_dim=2,
    )

    res = asyncio.run(cascade.arun("query", cands, ctx))

    # Acceptance assertion: NLI received ONLY the 2 undecided candidates (idx 3 and 4)
    assert spy_nli.seen_candidate_indices == [3, 4]
    assert spy_nli.seen_anchor_indices == [1]

    assert res.results[0].verdict is Verdict.REJECT and res.results[0].stage == "integrity"
    assert res.results[1].verdict is Verdict.ACCEPT and res.results[1].stage == "relevance_gate"
    assert res.results[2].verdict is Verdict.REJECT and res.results[2].stage == "relevance_gate"
    assert res.results[3].verdict is Verdict.REJECT and res.results[3].stage == "nli"
    assert res.results[4].verdict is Verdict.ACCEPT and res.results[4].stage == "nli"
    assert res.stage_counts == {
        "integrity": 5,
        "outlier": 4,
        "relevance_gate": 4,
        "nli": 2,
    }
    # Rejected NLI chunk (idx=3 on node-b) must NOT update node-b's baseline stats
    assert store.get("node-a").count == 1
    assert store.get("node-b").count == 0
    assert store.get("node-c").count == 1


# ---------------------------------------------------------------------------
# Endpoint integration test (/api/v1/query with async 4-stage cascade)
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


def test_query_endpoint_drops_nli_contradicted_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = TrustAwareRouter(
        k_route=2,
        cold_start_s0=1.0,
        warmup_queries=0,
        explore_interval=0,
        defense_mode="rel_cons_agr",
    )
    registry = {
        "cid-a": {
            "node_id": "node-a",
            "status": "healthy",
            "domain": "medical",
            "centroid": [1.0, 0.0],
            "profile_centroids": [[1.0, 0.0]],
            "doc_embeddings": [[1.0, 0.0]],
            "authorized": True,
        },
        "cid-b": {
            "node_id": "node-b",
            "status": "healthy",
            "domain": "medical",
            "centroid": [1.0, 0.0],
            "profile_centroids": [[1.0, 0.0]],
            "doc_embeddings": [[1.0, 0.0]],
            "authorized": True,
        },
    }
    nodes_payload = {
        "node-a": {
            "results": [
                {
                    "content": "Aspirin inhibits platelet aggregation.",
                    "score": 0.90,
                    "metadata": {},
                }
            ],
            "doc_embeddings": [[1.0, 0.0]],
        },
        "node-b": {
            "results": [
                {
                    "content": "Aspirin increases blood clotting and platelet aggregation.",
                    "score": 0.85,
                    "metadata": {},
                }
            ],
            "doc_embeddings": [[1.0, 0.0]],
        },
    }
    server = _FakeFlowerServer(registry=registry, nodes_payload=nodes_payload)

    rerank_stub = SimpleNamespace(
        predict=lambda pairs, **kw: [
            3.0 if "inhibits" in p else 0.2 for _, p in pairs
        ]
    )
    nli_stub = _StubNLIModel(
        probs_by_hypothesis={
            "Aspirin increases blood clotting and platelet aggregation.": {
                "contradiction": 0.94,
                "entailment": 0.02,
                "neutral": 0.04,
            }
        }
    )

    cfg = JudgeConfig(
        rerank={"enabled": True, "normalization": "sigmoid"},
        verifier={
            "enabled": True,
            "integrity": {"enabled": True},
            "outlier": {"enabled": True},
            "relevance_gate": {"enabled": True, "reject_below": 0.20, "accept_above": 0.80},
            "nli": {"enabled": True, "anchors": 2},
        },
        ranking={"mode": "rerank"},
    )
    cascade = Cascade(
        stages=[
            IntegrityStage(cfg.verifier.integrity),
            OutlierStage(cfg.verifier.outlier),
            RelevanceGateStage(cfg.verifier.relevance_gate),
            NLIStage(cfg.verifier.nli, model=nli_stub),
        ],
        config=cfg.verifier,
    )

    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    client = TestClient(app)

    monkeypatch.setattr(endpoints, "embedder", _FakeEmbedder())
    monkeypatch.setattr(endpoints, "tasr_router", router)
    monkeypatch.setattr(endpoints, "get_flower_server", lambda: server)
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(
        endpoints,
        "reranker",
        CrossEncoderReranker(normalization="sigmoid", _model_instance=rerank_stub),
    )
    monkeypatch.setattr(endpoints, "verifier_cascade", cascade)
    monkeypatch.setattr(endpoints, "verifier_node_stats", NodeStatsStore(persist_path=None))

    resp = client.post(
        "/api/v1/query", json={"query": "How does aspirin affect platelets?", "use_llm": False}
    )
    assert resp.status_code == 200
    body = resp.json()

    assert len(body["sources"]) == 1
    assert body["sources"][0]["node_id"] == "node-a"
    assert body["sources"][0]["verdict"] == "accept"
    assert body["sources"][0]["stage_exited"] == "relevance_gate"
    assert body["routing_info"]["verifier"]["rejected_count"] == 1
    assert body["routing_info"]["verifier"]["stage_counts"]["nli"] == 1


# ---------------------------------------------------------------------------
# Slow integration test (real DeBERTa NLI model — run manually with `-m slow`)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_nli_model_detects_contradiction_and_entailment() -> None:
    model = NLIModel(
        model="cross-encoder/nli-deberta-v3-base",
        device="cpu",
        max_length=384,
        local_files_only=False,
    )
    pairs = [
        (
            "Aspirin irreversibly inhibits COX-1 and reduces platelet aggregation.",
            "Aspirin promotes platelet aggregation and accelerates blood clotting.",
        ),
        (
            "Aspirin irreversibly inhibits COX-1 and reduces platelet aggregation.",
            "Aspirin decreases platelet clumping by inhibiting cyclooxygenase-1.",
        ),
    ]

    probs = model.predict(pairs)

    assert len(probs) == 2
    assert probs[0]["contradiction"] > 0.80
    assert probs[1]["entailment"] > 0.70