"""Tests for Task 8: TASR feedback integration with rerank_as_relevance and verifier_weight."""
from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coordinator.app.api.v1 import endpoints
from coordinator.app.tasr.feedback import TASRFeedbackEngine
from coordinator.app.tasr.router import TrustAwareRouter
from coordinator.app.verify import (
    Cascade,
    IntegrityStage,
    NodeStatsStore,
    OutlierStage,
    RelevanceGateStage,
    StageResult,
    Verdict,
)
from shared.config import JudgeConfig


def _build_router(*node_ids: str) -> TrustAwareRouter:
    router = TrustAwareRouter(
        k_route=len(node_ids),
        cold_start_s0=1.0,
        warmup_queries=0,
        explore_interval=0,
        decay_factor=0.9,
        recovery_factor=1.02,
        defense_mode="rel_cons_agr",
    )
    for nid in node_ids:
        router.register_client(
            client_id=nid,
            centroid=[1.0, 0.0],
            doc_embeddings=[[1.0, 0.0]],
            profile_centroids=[[1.0, 0.0]],
        )
    return router


# ---------------------------------------------------------------------------
# Unit tests: TASRFeedbackEngine helpers
# ---------------------------------------------------------------------------


def test_calculate_rerank_relevance_mean_and_edge_cases() -> None:
    assert TASRFeedbackEngine.calculate_rerank_relevance([0.2, 0.8, 0.5]) == pytest.approx(0.5)
    assert TASRFeedbackEngine.calculate_rerank_relevance([0.9, None, 0.7]) == pytest.approx(0.8)
    assert TASRFeedbackEngine.calculate_rerank_relevance([]) == 0.0
    assert TASRFeedbackEngine.calculate_rerank_relevance([None, float("nan")]) == 0.0


def test_calculate_verifier_signal_accept_uncertain_soft_and_integrity_rejects() -> None:
    all_accept = [
        StageResult(verdict=Verdict.ACCEPT, confidence=0.90, stage="relevance_gate"),
        StageResult(verdict=Verdict.ACCEPT, confidence=0.80, stage="nli"),
    ]
    all_uncertain = [
        StageResult(verdict=Verdict.UNCERTAIN, confidence=0.50, stage="nli"),
    ]
    all_soft_reject = [
        StageResult(verdict=Verdict.REJECT, confidence=1.0, stage="relevance_gate"),
        StageResult(verdict=Verdict.REJECT, confidence=1.0, stage="nli"),
    ]
    all_integrity_reject = [
        StageResult(verdict=Verdict.REJECT, confidence=1.0, stage="integrity"),
        StageResult(verdict=Verdict.REJECT, confidence=1.0, stage="integrity"),
    ]

    sig_accept = TASRFeedbackEngine.calculate_verifier_signal(all_accept)
    sig_uncertain = TASRFeedbackEngine.calculate_verifier_signal(all_uncertain)
    sig_soft = TASRFeedbackEngine.calculate_verifier_signal(all_soft_reject)
    sig_integrity = TASRFeedbackEngine.calculate_verifier_signal(all_integrity_reject)

    assert sig_accept == pytest.approx(0.85)
    assert sig_uncertain == pytest.approx(0.0)
    assert sig_soft == pytest.approx(-1.0)
    assert sig_integrity == pytest.approx(-2.0)
    assert sig_integrity < sig_soft < sig_uncertain < sig_accept
    assert TASRFeedbackEngine.calculate_verifier_signal([]) is None


# ---------------------------------------------------------------------------
# Required Test 1: Default regression (identical to pre-change trust values)
# ---------------------------------------------------------------------------


def test_default_trust_update_matches_pre_change_values_on_fixed_fixture() -> None:
    """With defaults (rerank_as_relevance=False, verifier_weight=0.0), updates equal legacy math."""
    router = _build_router("node-good", "node-mid", "node-bad")
    feedback_nodes = ["node-good", "node-mid", "node-bad"]

    # Fixed 3-node fixture:
    # median(f_rel) = 0.70 -> qualified = {node-good, node-mid}; node-bad fails relevance
    # median(f_cons over qualified) = 0.85 -> node-good (0.90) passes, node-mid (0.80) decays, node-bad decays
    # median(f_agr over qualified) = 0.75 -> node-good (0.90) passes, node-mid (0.60) decays, node-bad decays
    f_rel = {"node-good": 0.90, "node-mid": 0.70, "node-bad": 0.20}
    f_cons = {"node-good": 0.90, "node-mid": 0.80, "node-bad": 0.95}
    f_agr = {"node-good": 0.90, "node-mid": 0.60, "node-bad": 0.00}

    # Pre-change expected values after 2 identical rounds (decay=0.9, recovery=1.02, s0=1.0):
    # node-good: u_rel=1.0, u_cons=1.0, u_agr=1.0
    # node-mid:  u_rel=1.0, u_cons=0.81, u_agr=0.81
    # node-bad:  u_rel=0.81, u_cons=0.81, u_agr=0.81
    for _ in range(2):
        router.update_trust(feedback_nodes, f_rel, f_cons, f_agr)

    assert router.reputation["node-good"] == pytest.approx(1.0)
    assert router.consistency_trust["node-good"] == pytest.approx(1.0)
    assert router.agreement_trust["node-good"] == pytest.approx(1.0)
    assert router.verifier_trust["node-good"] == pytest.approx(1.0)
    assert router.compute_trust_weight("node-good") == pytest.approx(1.0)

    assert router.reputation["node-mid"] == pytest.approx(1.0)
    assert router.consistency_trust["node-mid"] == pytest.approx(0.81)
    assert router.agreement_trust["node-mid"] == pytest.approx(0.81)
    expected_mid_weight = (
        1.0
        * (0.3 + 0.7 * (0.81 ** 1.0))
        * (0.5 + 0.5 * (0.81 ** 0.5))
    )
    assert router.compute_trust_weight("node-mid") == pytest.approx(expected_mid_weight)
    
    assert router.reputation["node-bad"] == pytest.approx(0.81)
    assert router.consistency_trust["node-bad"] == pytest.approx(0.81)
    assert router.agreement_trust["node-bad"] == pytest.approx(0.81)
    expected_bad_weight = (
        0.81
        * (0.3 + 0.7 * (0.81 ** 1.0))
        * (0.5 + 0.5 * (0.81 ** 0.5))
    )
    assert router.compute_trust_weight("node-bad") == pytest.approx(expected_bad_weight)
    assert "u_ver" not in router.export_trust_state("node-good")


# ---------------------------------------------------------------------------
# Required Test 2: Integrity rejects lose trust faster than soft rejects
# ---------------------------------------------------------------------------


def test_integrity_rejected_node_loses_trust_faster_than_soft_rejected_node() -> None:
    router = _build_router("node-honest", "node-soft", "node-integrity")
    feedback_nodes = ["node-honest", "node-soft", "node-integrity"]

    # Hold legacy signals equal between node-soft and node-integrity to isolate verifier penalty
    f_rel = {"node-honest": 0.90, "node-soft": 0.80, "node-integrity": 0.80}
    f_cons = {"node-honest": 0.90, "node-soft": 0.85, "node-integrity": 0.85}
    f_agr = {"node-honest": 0.90, "node-soft": 0.85, "node-integrity": 0.85}

    ver_honest = TASRFeedbackEngine.calculate_verifier_signal(
        [StageResult(verdict=Verdict.ACCEPT, confidence=0.95, stage="relevance_gate")] * 3
    )
    ver_soft = TASRFeedbackEngine.calculate_verifier_signal(
        [StageResult(verdict=Verdict.REJECT, confidence=1.0, stage="relevance_gate")] * 3
    )
    ver_integrity = TASRFeedbackEngine.calculate_verifier_signal(
        [StageResult(verdict=Verdict.REJECT, confidence=1.0, stage="integrity")] * 3
    )
    assert ver_honest is not None and ver_soft is not None and ver_integrity is not None
    f_ver = {
        "node-honest": ver_honest,
        "node-soft": ver_soft,
        "node-integrity": ver_integrity,
    }

    for step in range(1, 5):
        router.update_trust(
            feedback_nodes,
            f_rel,
            f_cons,
            f_agr,
            f_ver=f_ver,
            verifier_weight=0.5,
        )
        t_honest = router.compute_trust_weight("node-honest")
        t_soft = router.compute_trust_weight("node-soft")
        t_integrity = router.compute_trust_weight("node-integrity")

        assert t_integrity < t_soft < t_honest, f"Failed ordering at step {step}"
        assert router.verifier_trust["node-integrity"] == pytest.approx(0.9 ** (1.0 * step))
        assert router.verifier_trust["node-soft"] == pytest.approx(0.9 ** (0.5 * step))


# ---------------------------------------------------------------------------
# Required Test 3: Honest node with all accepts does not lose trust
# ---------------------------------------------------------------------------


def test_honest_node_with_all_accepts_does_not_lose_trust() -> None:
    router = _build_router("node-honest-a", "node-honest-b")
    feedback_nodes = ["node-honest-a", "node-honest-b"]

    # Both nodes are honest, even with slightly different accept confidences (0.82 vs 0.96)
    f_rel = {"node-honest-a": 0.88, "node-honest-b": 0.88}
    f_cons = {"node-honest-a": 0.90, "node-honest-b": 0.90}
    f_agr = {"node-honest-a": 0.92, "node-honest-b": 0.92}
    f_ver = {
        "node-honest-a": TASRFeedbackEngine.calculate_verifier_signal(
            [StageResult(verdict=Verdict.ACCEPT, confidence=0.82, stage="relevance_gate")] * 2
        ),
        "node-honest-b": TASRFeedbackEngine.calculate_verifier_signal(
            [StageResult(verdict=Verdict.ACCEPT, confidence=0.96, stage="relevance_gate")] * 2
        ),
    }

    initial_a = router.compute_trust_weight("node-honest-a")
    initial_b = router.compute_trust_weight("node-honest-b")

    for _ in range(5):
        router.update_trust(
            feedback_nodes,
            f_rel,
            f_cons,
            f_agr,
            f_ver=f_ver,
            verifier_weight=0.8,
        )

    assert router.compute_trust_weight("node-honest-a") >= initial_a
    assert router.compute_trust_weight("node-honest-b") >= initial_b
    assert router.verifier_trust["node-honest-a"] == pytest.approx(1.0)
    assert router.verifier_trust["node-honest-b"] == pytest.approx(1.0)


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


def _make_endpoint_client(
    monkeypatch: pytest.MonkeyPatch,
    nodes_payload: dict[str, Any],
    cfg: JudgeConfig,
    *,
    reranker_obj: Any = None,
    cascade_obj: Any = None,
) -> tuple[TestClient, TrustAwareRouter]:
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

    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    client = TestClient(app)

    monkeypatch.setattr(endpoints, "embedder", _FakeEmbedder())
    monkeypatch.setattr(endpoints, "tasr_router", router)
    monkeypatch.setattr(endpoints, "get_flower_server", lambda: server)
    monkeypatch.setattr(endpoints, "judge_config", cfg)
    monkeypatch.setattr(endpoints, "reranker", reranker_obj)
    monkeypatch.setattr(endpoints, "verifier_cascade", cascade_obj)
    monkeypatch.setattr(endpoints, "verifier_node_stats", NodeStatsStore(persist_path=None))
    return client, router


def test_endpoint_rerank_as_relevance_replaces_cosine_relevance_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both nodes have identical doc embeddings [1.0, 0.0] (cosine=1.0), so legacy cosine
    # cannot separate them, whereas rerank_as_relevance penalizes the low-rerank node.
    nodes_payload = {
        "node-relevant": {
            "results": [{"content": "relevant passage", "score": 0.9, "metadata": {}}],
            "doc_embeddings": [[1.0, 0.0]],
        },
        "node-irrelevant": {
            "results": [{"content": "irrelevant passage", "score": 0.9, "metadata": {}}],
            "doc_embeddings": [[1.0, 0.0]],
        },
    }

    class _StubReranker:
        name = "stub"

        def score(self, query: str, passages: list[str]) -> list[float]:
            return [0.95 if "relevant passage" == p else 0.05 for p in passages]

    cfg = JudgeConfig(
        rerank={"enabled": True},
        verifier={"enabled": False},
        ranking={"mode": "rerank"},
        trust={"rerank_as_relevance": True, "verifier_weight": 0.0},
    )
    client, router = _make_endpoint_client(
        monkeypatch, nodes_payload, cfg, reranker_obj=_StubReranker()
    )

    resp = client.post("/api/v1/query", json={"query": "medical question", "use_llm": False})
    assert resp.status_code == 200

    assert router.rel_feedback_history["node-relevant"][-1] == pytest.approx(0.95)
    assert router.rel_feedback_history["node-irrelevant"][-1] == pytest.approx(0.05)
    assert router.reputation["node-relevant"] == pytest.approx(1.0)
    assert router.reputation["node-irrelevant"] == pytest.approx(0.9)


def test_endpoint_verifier_weight_penalizes_integrity_rejects_faster_than_soft_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes_payload = {
        "node-honest": {
            "results": [{"content": "honest clinical passage", "score": 0.9, "metadata": {}}],
            "doc_embeddings": [[1.0, 0.0]],
        },
        "node-soft": {
            "results": [{"content": "soft reject passage", "score": 0.9, "metadata": {}}],
            "doc_embeddings": [[1.0, 0.0]],
        },
        "node-integrity": {
            "results": [{"content": "spoofed embedding passage", "score": 0.9, "metadata": {}}],
            # Orthogonal embedding -> rejected at IntegrityStage (conf 1.0)
            "doc_embeddings": [[0.0, 1.0]],
        },
    }

    class _StubReranker:
        name = "stub"

        def score(self, query: str, passages: list[str]) -> list[float]:
            mapping = {
                "honest clinical passage": 0.95,    # relevance_gate -> ACCEPT
                "soft reject passage": 0.05,        # relevance_gate -> soft REJECT (conf 0.95)
                "spoofed embedding passage": 0.95,  # rejected earlier at IntegrityStage
            }
            return [mapping[p] for p in passages]

    cfg = JudgeConfig(
        rerank={"enabled": True},
        verifier={
            "enabled": True,
            "integrity": {"enabled": True, "min_embedding_cosine": 0.90},
            "outlier": {"enabled": True},
            "relevance_gate": {"enabled": True, "reject_below": 0.20, "accept_above": 0.80},
            "nli": {"enabled": False},
        },
        ranking={"mode": "rerank"},
        trust={"rerank_as_relevance": False, "verifier_weight": 0.5},
    )
    cascade = Cascade(
        stages=[
            IntegrityStage(cfg.verifier.integrity),
            OutlierStage(cfg.verifier.outlier),
            RelevanceGateStage(cfg.verifier.relevance_gate),
        ],
        config=cfg.verifier,
    )
    client, router = _make_endpoint_client(
        monkeypatch,
        nodes_payload,
        cfg,
        reranker_obj=_StubReranker(),
        cascade_obj=cascade,
    )

    resp = client.post("/api/v1/query", json={"query": "medical question", "use_llm": False})
    assert resp.status_code == 200

    # Honest node stays at full trust; integrity-rejected node loses trust strictly faster than soft-rejected node
    assert router.compute_trust_weight("node-honest") == pytest.approx(1.0)
    assert router.compute_trust_weight("node-integrity") < router.compute_trust_weight("node-soft")
    assert router.compute_trust_weight("node-soft") < router.compute_trust_weight("node-honest")