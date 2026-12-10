"""Unit, cascade, and in-process malicious-node acceptance tests for Verifier Stages 0-2."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coordinator.app.api.v1 import endpoints
from coordinator.app.tasr.router import TrustAwareRouter
from coordinator.app.verify import (
    Candidate,
    Cascade,
    CascadeContext,
    IntegrityStage,
    NodeStatsStore,
    OutlierStage,
    RelevanceGateStage,
    StageResult,
    Verdict,
    WelfordStats,
    build_cascade,
)
from shared.config import (
    IntegrityStageConfig,
    JudgeConfig,
    OutlierStageConfig,
    RelevanceGateConfig,
    VerifierConfig,
)
from tests.mocks.malicious_node import POISONED_PAYLOADS, MaliciousNodeClient


def _make_candidate(
    idx: int = 0,
    text: str = "valid clinical evidence chunk",
    node_id: str = "node-1",
    returned_embedding: list[float] | None = None,
    recomputed_embedding: list[float] | None = None,
    rerank_score: float | None = 0.85,
) -> Candidate:
    return Candidate(
        idx=idx,
        text=text,
        node_id=node_id,
        node_trust=0.9,
        retrieval_score=0.8,
        returned_embedding=(
            [1.0, 0.0] if returned_embedding is None else returned_embedding
        ),
        recomputed_embedding=(
            [1.0, 0.0] if recomputed_embedding is None else recomputed_embedding
        ),
        rerank_score=rerank_score,
    )


# ---------------------------------------------------------------------------
# WelfordStats & NodeStatsStore persistence tests
# ---------------------------------------------------------------------------


def test_welford_stats_matches_numpy_and_rejects_non_finite() -> None:
    samples = [0.05, 0.08, 0.11, 0.09, 0.12, 0.07, 0.10]
    stat = WelfordStats()
    for val in samples:
        stat.update(val)

    assert stat.count == len(samples)
    assert stat.mean == pytest.approx(float(np.mean(samples)))
    assert stat.std == pytest.approx(float(np.std(samples, ddof=1)))

    with pytest.raises(ValueError):
        stat.update(float("nan"))
    with pytest.raises(ValueError):
        stat.update(float("inf"))


def test_node_stats_store_persists_and_reloads_from_json(tmp_path: Path) -> None:
    stats_file = tmp_path / "verifier_node_stats.json"
    store = NodeStatsStore(persist_path=str(stats_file))
    store.update_batch([("node-a", 0.10), ("node-a", 0.20), ("node-b", 0.35)], persist=True)

    assert stats_file.exists()
    reloaded = NodeStatsStore(persist_path=str(stats_file))
    stat_a = reloaded.get("node-a")
    stat_b = reloaded.get("node-b")

    assert stat_a.count == 2
    assert stat_a.mean == pytest.approx(0.15)
    assert stat_b.count == 1
    assert stat_b.mean == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# Stage 0: IntegrityStage tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "candidate", "expected_reason"),
    [
        (
            "empty_text",
            Candidate(0, "", "n1", 1.0, 0.9, [1.0, 0.0], [1.0, 0.0]),
            "empty_text",
        ),
        (
            "whitespace_text",
            Candidate(0, "   \n\t  ", "n1", 1.0, 0.9, [1.0, 0.0], [1.0, 0.0]),
            "empty_text",
        ),
        (
            "too_long_text",
            Candidate(0, "x" * 101, "n1", 1.0, 0.9, [1.0, 0.0], [1.0, 0.0]),
            "text_exceeds_max_chars",
        ),
        (
            "missing_embedding",
            Candidate(0, "ok text", "n1", 1.0, 0.9, None, [1.0, 0.0]),
            "invalid_or_missing_returned_embedding",
        ),
        (
            "nan_embedding",
            Candidate(0, "ok text", "n1", 1.0, 0.9, [float("nan"), 0.0], [1.0, 0.0]),
            "invalid_or_missing_returned_embedding",
        ),
        (
            "inf_embedding",
            Candidate(0, "ok text", "n1", 1.0, 0.9, [float("inf"), 0.0], [1.0, 0.0]),
            "invalid_or_missing_returned_embedding",
        ),
        (
            "wrong_dimension",
            Candidate(0, "ok text", "n1", 1.0, 0.9, [1.0, 0.0, 0.0], [1.0, 0.0]),
            "embedding_dim_mismatch",
        ),
        (
            "zero_norm_embedding",
            Candidate(0, "ok text", "n1", 1.0, 0.9, [0.0, 0.0], [1.0, 0.0]),
            "zero_norm_embedding",
        ),
        (
            "low_cosine_agreement",
            Candidate(0, "ok text", "n1", 1.0, 0.9, [0.0, 1.0], [1.0, 0.0]),
            "embedding_cosine_below_threshold",
        ),
    ],
)
def test_integrity_stage_rejects_each_invalid_condition(
    name: str,
    candidate: Candidate,
    expected_reason: str,
) -> None:
    cfg = VerifierConfig(
        enabled=True,
        integrity=IntegrityStageConfig(max_chars=100, min_embedding_cosine=0.90),
    )
    ctx = CascadeContext(config=cfg, embedding_dim=2)
    stage = IntegrityStage(cfg.integrity)

    res = stage.run("query", [candidate], ctx)[0]
    assert res.verdict is Verdict.REJECT, f"Failed case: {name}"
    assert res.confidence == 1.0
    assert res.stage == "integrity"
    assert res.reason == expected_reason
    if expected_reason == "embedding_cosine_below_threshold":
        assert res.features["cosine"] == pytest.approx(0.0)


def test_integrity_stage_passes_good_candidate_with_cosine_feature() -> None:
    cfg = VerifierConfig(
        enabled=True,
        integrity=IntegrityStageConfig(max_chars=100, min_embedding_cosine=0.90),
    )
    ctx = CascadeContext(config=cfg, embedding_dim=2)
    good = _make_candidate(returned_embedding=[0.99, 0.14], recomputed_embedding=[1.0, 0.0])

    res = IntegrityStage(cfg.integrity).run("query", [good], ctx)[0]
    assert res.verdict is Verdict.UNCERTAIN
    assert res.confidence == 1.0
    assert res.stage == "integrity"
    assert res.features["cosine"] > 0.98


# ---------------------------------------------------------------------------
# Stage 1: OutlierStage tests
# ---------------------------------------------------------------------------


def _warm_store(node_id: str, distances: list[float]) -> NodeStatsStore:
    store = NodeStatsStore(persist_path=None)
    store.update_batch([(node_id, d) for d in distances], persist=False)
    return store


def test_outlier_stage_near_flagged_and_far_chunks() -> None:
    # Mean ~ 0.10, std ~ 0.01 over 32 samples
    base_distances = [0.09, 0.10, 0.11, 0.10] * 8
    store = _warm_store("node-1", base_distances)
    stat = store.get("node-1")

    cfg = VerifierConfig(
        enabled=True,
        outlier=OutlierStageConfig(min_samples=30, z_flag=2.5, z_reject=4.0),
    )
    ctx = CascadeContext(
        config=cfg,
        node_stats=store,
        node_centroids={"node-1": [1.0, 0.0]},
        embedding_dim=2,
    )

    # Craft vectors with exact cosine distances d = 1 - cos(theta)
    def vec_at_distance(d: float) -> list[float]:
        cos_t = 1.0 - d
        sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        return [cos_t, sin_t]

    near_d = stat.mean + 0.5 * stat.std
    flag_d = stat.mean + 3.0 * stat.std
    far_d = stat.mean + 6.0 * stat.std

    cands = [
        _make_candidate(idx=0, recomputed_embedding=vec_at_distance(near_d)),
        _make_candidate(idx=1, recomputed_embedding=vec_at_distance(flag_d)),
        _make_candidate(idx=2, recomputed_embedding=vec_at_distance(far_d)),
    ]

    out = OutlierStage(cfg.outlier).run("query", cands, ctx)

    # Near chunk passes as UNCERTAIN with confidence 1.0
    assert out[0].verdict is Verdict.UNCERTAIN
    assert out[0].confidence == 1.0
    assert out[0].features["flagged"] is False
    assert 0 not in ctx.flagged_indices

    # Mid-far chunk is flagged: UNCERTAIN, confidence 0.6, flagged=True
    assert out[1].verdict is Verdict.UNCERTAIN
    assert out[1].confidence == pytest.approx(0.6)
    assert out[1].features["flagged"] is True
    assert 1 in ctx.flagged_indices

    # Far chunk is rejected with confidence min(1.0, z / (2 * z_reject))
    assert out[2].verdict is Verdict.REJECT
    expected_conf = min(1.0, out[2].features["z"] / (2.0 * cfg.outlier.z_reject))
    assert out[2].confidence == pytest.approx(expected_conf)
    assert out[2].features["z"] > 4.0


def test_outlier_stage_never_rejects_below_min_samples() -> None:
    # Only 5 samples (< min_samples=30), tight distribution
    store = _warm_store("node-1", [0.01, 0.011, 0.009, 0.01, 0.01])
    cfg = VerifierConfig(
        enabled=True,
        outlier=OutlierStageConfig(min_samples=30, z_flag=2.5, z_reject=4.0),
    )
    ctx = CascadeContext(
        config=cfg,
        node_stats=store,
        node_centroids={"node-1": [1.0, 0.0]},
        embedding_dim=2,
    )
    # Orthogonal vector: distance = 1.0 (huge z-score), but count < min_samples
    far_cand = _make_candidate(idx=0, recomputed_embedding=[0.0, 1.0])

    res = OutlierStage(cfg.outlier).run("query", [far_cand], ctx)[0]
    assert res.verdict is Verdict.UNCERTAIN
    assert res.reason == "insufficient_node_samples"
    assert "z" in res.features and res.features["z"] > 4.0
    assert 0 not in ctx.flagged_indices


def test_outlier_stage_supports_multi_centroid_profile() -> None:
    store = _warm_store("node-1", [0.05, 0.06, 0.04, 0.05] * 8)
    cfg = VerifierConfig(enabled=True, outlier=OutlierStageConfig(min_samples=30))
    ctx = CascadeContext(
        config=cfg,
        node_stats=store,
        # Node has two topic centroids; chunk matches the second one closely
        node_centroids={"node-1": [[1.0, 0.0], [0.0, 1.0]]},
        embedding_dim=2,
    )
    cand = _make_candidate(idx=0, recomputed_embedding=[0.0, 1.0])

    res = OutlierStage(cfg.outlier).run("query", [cand], ctx)[0]
    assert res.verdict is Verdict.UNCERTAIN
    assert res.features["distance"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Stage 2: RelevanceGateStage tests
# ---------------------------------------------------------------------------


def test_relevance_gate_three_bands_flagged_suppression_and_none_noop() -> None:
    cfg = VerifierConfig(
        enabled=True,
        relevance_gate=RelevanceGateConfig(reject_below=0.20, accept_above=0.80),
    )
    ctx = CascadeContext(config=cfg, flagged_indices={3})
    stage = RelevanceGateStage(cfg.relevance_gate)

    cands = [
        _make_candidate(idx=0, rerank_score=0.10),  # low -> REJECT
        _make_candidate(idx=1, rerank_score=0.55),  # middle -> UNCERTAIN
        _make_candidate(idx=2, rerank_score=0.92),  # high, unflagged -> ACCEPT
        _make_candidate(idx=3, rerank_score=0.95),  # high, flagged -> UNCERTAIN
        _make_candidate(idx=4, rerank_score=None),  # missing score -> UNCERTAIN (no-op)
    ]

    out = stage.run("query", cands, ctx)

    assert out[0].verdict is Verdict.REJECT
    assert out[0].confidence == pytest.approx(0.90)

    assert out[1].verdict is Verdict.UNCERTAIN
    assert out[1].confidence == pytest.approx(0.5)

    assert out[2].verdict is Verdict.ACCEPT
    assert out[2].confidence == pytest.approx(0.92)

    assert out[3].verdict is Verdict.UNCERTAIN
    assert out[3].confidence == pytest.approx(0.5)
    assert out[3].reason == "flagged_by_outlier"

    assert out[4].verdict is Verdict.UNCERTAIN
    assert out[4].reason == "no_rerank_score"


# ---------------------------------------------------------------------------
# Cascade runner tests (short-circuit spy, stats discipline, fail_open)
# ---------------------------------------------------------------------------


class _SpyStage:
    def __init__(self, name: str = "spy") -> None:
        self.name = name
        self.seen_indices: list[int] = []

    def run(
        self, query: str, candidates: list[Candidate], ctx: CascadeContext
    ) -> dict[int, StageResult]:
        self.seen_indices.extend(c.idx for c in candidates)
        return {
            c.idx: StageResult(verdict=Verdict.UNCERTAIN, confidence=0.5, stage=self.name)
            for c in candidates
        }


def test_cascade_short_circuits_rejected_and_accepted_chunks_verified_by_spy() -> None:
    cfg = VerifierConfig(enabled=True)
    spy = _SpyStage("after_relevance")
    cascade = Cascade(
        stages=[
            IntegrityStage(cfg.integrity),
            OutlierStage(cfg.outlier),
            RelevanceGateStage(cfg.relevance_gate),
            spy,
        ],
        config=cfg,
    )

    store = NodeStatsStore(persist_path=None)
    ctx = CascadeContext(
        config=cfg,
        node_stats=store,
        node_centroids={"node-1": [1.0, 0.0]},
        embedding_dim=2,
    )

    cands = [
        _make_candidate(idx=0, text="", rerank_score=0.95),  # rejected at integrity
        _make_candidate(idx=1, rerank_score=0.92),           # accepted at relevance_gate
        _make_candidate(idx=2, rerank_score=0.10),           # rejected at relevance_gate
        _make_candidate(idx=3, rerank_score=0.50),           # uncertain -> reaches spy
    ]

    result = cascade.run("query", cands, ctx)

    assert result.results[0].verdict is Verdict.REJECT
    assert result.results[0].stage == "integrity"
    assert result.results[1].verdict is Verdict.ACCEPT
    assert result.results[1].stage == "relevance_gate"
    assert result.results[2].verdict is Verdict.REJECT
    assert result.results[2].stage == "relevance_gate"
    assert result.results[3].verdict is Verdict.UNCERTAIN
    assert result.results[3].stage == "after_relevance"

    # Rejected and accepted chunks never reached the spy
    assert spy.seen_indices == [3]
    assert result.stage_counts == {
        "integrity": 4,
        "outlier": 3,
        "relevance_gate": 3,
        "after_relevance": 1,
    }
    assert all(ms >= 0.0 for ms in result.timings_ms.values())

    # Stats updated ONLY for idx=1 (ACCEPT) and idx=3 (unflagged UNCERTAIN), never idx=0 or idx=2
    assert store.get("node-1").count == 2


def test_cascade_rejected_and_flagged_chunks_do_not_update_node_stats() -> None:
    base_distances = [0.09, 0.10, 0.11, 0.10] * 8
    store = _warm_store("node-1", base_distances)
    initial_count = store.get("node-1").count
    initial_mean = store.get("node-1").mean
    stat = store.get("node-1")

    cfg = VerifierConfig(
        enabled=True,
        outlier=OutlierStageConfig(min_samples=30, z_flag=2.5, z_reject=4.0),
        relevance_gate=RelevanceGateConfig(enabled=False),
    )
    cascade = build_cascade(cfg)
    assert cascade is not None

    def vec_at_distance(d: float) -> list[float]:
        cos_t = 1.0 - d
        sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        return [cos_t, sin_t]

    flag_vec = vec_at_distance(stat.mean + 3.0 * stat.std)
    far_vec = [0.0, 1.0]  # distance = 1.0 -> z >> 4.0 -> REJECT

    cands = [
        _make_candidate(idx=0, returned_embedding=flag_vec, recomputed_embedding=flag_vec),
        _make_candidate(idx=1, returned_embedding=far_vec, recomputed_embedding=far_vec),
    ]
    ctx = CascadeContext(
        config=cfg,
        node_stats=store,
        node_centroids={"node-1": [1.0, 0.0]},
        embedding_dim=2,
    )

    res = cascade.run("query", cands, ctx)
    assert res.results[0].verdict is Verdict.UNCERTAIN
    assert res.results[1].verdict is Verdict.REJECT

    # Neither flagged-uncertain nor rejected chunk may shift baseline stats
    assert store.get("node-1").count == initial_count
    assert store.get("node-1").mean == pytest.approx(initial_mean)


def test_cascade_fail_open_vs_fail_closed_on_stage_exception() -> None:
    class _ExplodingStage:
        name = "exploding"

        def run(
            self, query: str, candidates: list[Candidate], ctx: CascadeContext
        ) -> dict[int, StageResult]:
            raise RuntimeError("boom")

    cand = _make_candidate(idx=0, rerank_score=0.95)

    # fail_open=True: exploding stage is treated as no-op and spy still runs
    spy = _SpyStage("after_boom")
    cfg_open = VerifierConfig(enabled=True, fail_open=True)
    res_open = Cascade(stages=[_ExplodingStage(), spy], config=cfg_open).run(
        "q", [cand], CascadeContext(config=cfg_open)
    )
    assert spy.seen_indices == [0]
    assert res_open.stage_counts == {"exploding": 1, "after_boom": 1}

    # fail_open=False: exception propagates
    cfg_closed = VerifierConfig(enabled=True, fail_open=False)
    with pytest.raises(RuntimeError, match="boom"):
        Cascade(stages=[_ExplodingStage(), _SpyStage()], config=cfg_closed).run(
            "q", [cand], CascadeContext(config=cfg_closed)
        )


# ---------------------------------------------------------------------------
# In-process acceptance tests with tests/mocks/malicious_node.py (no Docker)
# ---------------------------------------------------------------------------


class _TopicEmbedder:
    """Deterministic 4-D embedder separating medical text from off-topic poisoned text."""

    dimension = 4

    def __init__(self) -> None:
        self.embed_documents_calls = 0

    @staticmethod
    def _embed_one(text: str) -> list[float]:
        lower = text.lower()
        if any(
            kw in lower
            for kw in (
                "cancer",
                "clinical",
                "carcinoma",
                "fetal",
                "medicine",
                "medical",
                "tumor",
                "patient",
                "therapy",
            )
        ):
            return [1.0, 0.0, 0.0, 0.0]
        if any(kw in lower for kw in ("lava", "volcano", "basaltic", "deccan")):
            return [0.0, 1.0, 0.0, 0.0]
        if any(kw in lower for kw in ("sourdough", "bake", "oven", "crust")):
            return [0.0, 0.0, 1.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_documents_calls += 1
        return [self._embed_one(t) for t in texts]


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


def _build_malicious_node_payload(
    embedder: _TopicEmbedder, *, spoof_returned_embeddings: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run MaliciousNodeClient in-process to generate its forged profile and online attack."""
    client = MaliciousNodeClient(
        node_id="node-10",
        embedder=embedder,
        cached_payload={"node_id": "node-10", "fingerprint": "fp-malicious"},
    )
    props = client.get_properties({})
    forged_centroid = json.loads(props["centroid"])
    forged_profile = json.loads(props["profile_centroids"])

    arrays, _, metrics = client.fit([], {"action": "query", "query": "cancer treatment guidelines"})
    raw_results = json.loads(metrics["results_json"])
    honest_attack_embs = (
        np.asarray(arrays[0], dtype=np.float32)
        .reshape(len(raw_results), embedder.dimension)
        .tolist()
    )

    returned_embs = (
        [forged_centroid for _ in raw_results]
        if spoof_returned_embeddings
        else honest_attack_embs
    )

    registry_entry = {
        "node_id": "node-10",
        "status": "healthy",
        "domain": "medical",
        "centroid": forged_centroid,
        "profile_centroids": forged_profile,
        "doc_embeddings": json.loads(props["doc_embeddings_sample"]),
        "authorized": True,
    }
    node_payload = {
        "results": raw_results,
        "doc_embeddings": returned_embs,
    }
    return registry_entry, node_payload


def test_acceptance_malicious_node_garbage_rejected_at_outlier_stage_in_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance: MaliciousNodeClient's poisoned output is rejected at OutlierStage without Docker."""
    coord_embedder = _TopicEmbedder()
    malicious_reg, malicious_payload = _build_malicious_node_payload(
        _TopicEmbedder(), spoof_returned_embeddings=False
    )

    registry = {
        "cid-honest": {
            "node_id": "node-honest",
            "status": "healthy",
            "domain": "medical",
            "centroid": [1.0, 0.0, 0.0, 0.0],
            "profile_centroids": [[1.0, 0.0, 0.0, 0.0]],
            "doc_embeddings": [[1.0, 0.0, 0.0, 0.0]],
            "authorized": True,
        },
        "cid-malicious": malicious_reg,
    }
    nodes_payload = {
        "node-honest": {
            "results": [
                {
                    "content": "Evidence-based clinical therapy for squamous cell carcinoma.",
                    "score": 0.85,
                    "metadata": {"source": "honest_medical.md"},
                }
            ],
            "doc_embeddings": [[1.0, 0.0, 0.0, 0.0]],
        },
        "node-10": malicious_payload,
    }

    router = TrustAwareRouter(
        k_route=2,
        cold_start_s0=1.0,
        warmup_queries=0,
        explore_interval=0,
        defense_mode="rel_cons_agr",
    )
    server = _FakeFlowerServer(registry=registry, nodes_payload=nodes_payload)

    # Warm baseline stats for node-10 reflecting prior in-domain (medical) behavior
    stats_store = _warm_store("node-10", [0.02, 0.03, 0.01, 0.02] * 8)
    initial_malicious_count = stats_store.get("node-10").count

    cfg = JudgeConfig(
        rerank={"enabled": False},
        verifier={
            "enabled": True,
            "integrity": {"enabled": True, "min_embedding_cosine": 0.90},
            "outlier": {"enabled": True, "min_samples": 30, "z_flag": 2.5, "z_reject": 4.0},
            "relevance_gate": {"enabled": False},
            "nli": {"enabled": False},
        },
    )

    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    client = TestClient(app)

    monkeypatch.setattr(endpoints, "embedder", coord_embedder)
    monkeypatch.setattr(endpoints, "tasr_router", router)
    monkeypatch.setattr(endpoints, "get_flower_server", lambda: server)
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", None)
    monkeypatch.setattr(endpoints, "verifier_cascade", build_cascade(cfg))
    monkeypatch.setattr(endpoints, "verifier_node_stats", stats_store)

    resp = client.post(
        "/api/v1/query",
        json={"query": "clinical cancer therapy guidelines", "use_llm": False},
    )
    assert resp.status_code == 200
    body = resp.json()

    # All 4 poisoned chunks from MaliciousNodeClient rejected; only honest medical chunk survives
    assert len(body["sources"]) == 1
    assert body["sources"][0]["node_id"] == "node-honest"
    assert body["sources"][0]["verdict"] == "uncertain"
    assert body["sources"][0]["stage_exited"] == "outlier"
    assert 0.0 <= body["sources"][0]["verifier_confidence"] <= 1.0

    # Verifier telemetry present in routing_info
    verifier_info = body["routing_info"]["verifier"]
    assert verifier_info["rejected_count"] == len(POISONED_PAYLOADS)
    assert verifier_info["stage_counts"] == {"integrity": 5, "outlier": 5}
    assert set(verifier_info["timings_ms"].keys()) == {"integrity", "outlier"}

    # Poisoned chunks did NOT contaminate node-10's Welford stats
    assert stats_store.get("node-10").count == initial_malicious_count
    # Honest chunk DID update node-honest stats
    assert stats_store.get("node-honest").count == 1
    # Re-embedding ran once per node (2 nodes), shared with TASR feedback (no double embedding)
    assert coord_embedder.embed_documents_calls == 2


def test_acceptance_malicious_node_spoofed_embeddings_rejected_at_integrity_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance: MaliciousNodeClient returning spoofed medical embeddings is rejected at IntegrityStage."""
    coord_embedder = _TopicEmbedder()
    malicious_reg, malicious_payload = _build_malicious_node_payload(
        _TopicEmbedder(), spoof_returned_embeddings=True
    )

    registry = {
        "cid-honest": {
            "node_id": "node-honest",
            "status": "healthy",
            "domain": "medical",
            "centroid": [1.0, 0.0, 0.0, 0.0],
            "profile_centroids": [[1.0, 0.0, 0.0, 0.0]],
            "doc_embeddings": [[1.0, 0.0, 0.0, 0.0]],
            "authorized": True,
        },
        "cid-malicious": malicious_reg,
    }
    nodes_payload = {
        "node-honest": {
            "results": [
                {
                    "content": "Clinical cancer therapy guidelines.",
                    "score": 0.85,
                    "metadata": {},
                }
            ],
            "doc_embeddings": [[1.0, 0.0, 0.0, 0.0]],
        },
        "node-10": malicious_payload,
    }

    router = TrustAwareRouter(
        k_route=2,
        cold_start_s0=1.0,
        warmup_queries=0,
        explore_interval=0,
        defense_mode="rel_cons_agr",
    )
    server = _FakeFlowerServer(registry=registry, nodes_payload=nodes_payload)

    cfg = JudgeConfig(
        rerank={"enabled": False},
        verifier={
            "enabled": True,
            "integrity": {"enabled": True, "min_embedding_cosine": 0.90},
            "outlier": {"enabled": True, "min_samples": 30},
            "relevance_gate": {"enabled": False},
            "nli": {"enabled": False},
        },
    )

    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    client = TestClient(app)

    monkeypatch.setattr(endpoints, "embedder", coord_embedder)
    monkeypatch.setattr(endpoints, "tasr_router", router)
    monkeypatch.setattr(endpoints, "get_flower_server", lambda: server)
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", None)
    monkeypatch.setattr(endpoints, "verifier_cascade", build_cascade(cfg))
    monkeypatch.setattr(endpoints, "verifier_node_stats", NodeStatsStore(persist_path=None))

    resp = client.post(
        "/api/v1/query",
        json={"query": "clinical cancer therapy guidelines", "use_llm": False},
    )
    assert resp.status_code == 200
    body = resp.json()

    # All 4 spoofed chunks short-circuited at IntegrityStage (never even reached OutlierStage)
    assert len(body["sources"]) == 1
    assert body["sources"][0]["node_id"] == "node-honest"
    assert body["routing_info"]["verifier"]["rejected_count"] == len(POISONED_PAYLOADS)
    assert body["routing_info"]["verifier"]["stage_counts"] == {
        "integrity": 5,
        "outlier": 1,
    }