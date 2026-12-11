"""Unit, endpoint, structured-log, and dashboard tests for Task 9 (verifier observability)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import runpy
import sys
import types
from typing import Any

import numpy as np
import pytest
import requests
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
    VerifierMetrics,
)
from shared.config import JudgeConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_PATH = REPO_ROOT / "frontend" / "pages" / "1_Admin_Dashboard.py"


# ---------------------------------------------------------------------------
# Unit tests: VerifierMetrics aggregation & bounded timing window
# ---------------------------------------------------------------------------


def test_verifier_metrics_counts_percentiles_and_bounded_window() -> None:
    metrics = VerifierMetrics(window_size=4)
    cands = [
        Candidate(0, "a", "node-1", 0.9, 0.8, [1.0, 0.0], [1.0, 0.0]),
        Candidate(1, "b", "node-2", 0.9, 0.8, [1.0, 0.0], [1.0, 0.0]),
        Candidate(2, "c", "node-1", 0.9, 0.8, [1.0, 0.0], [1.0, 0.0]),
    ]

    # 5 queries with window_size=4 -> oldest timing (1.0) is evicted
    for integrity_ms in [1.0, 2.0, 3.0, 4.0, 10.0]:
        cr = CascadeResult(
            results={
                0: StageResult(Verdict.ACCEPT, 0.9, "relevance_gate"),
                1: StageResult(Verdict.REJECT, 1.0, "integrity"),
                2: StageResult(Verdict.UNCERTAIN, 0.5, "relevance_gate"),
            },
            # outlier has 0 pass-through so its 0.0ms timing must not pollute percentiles
            stage_counts={"integrity": 3, "outlier": 0, "relevance_gate": 2},
            timings_ms={"integrity": integrity_ms, "outlier": 0.0, "relevance_gate": 0.4},
        )
        log_payload = metrics.record(cands, cr, all_rejected=False)
        assert log_payload["stages_run"] == ["integrity", "relevance_gate"]
        assert log_payload["verdict_counts"] == {"accept": 1, "reject": 1, "uncertain": 1}
        assert log_payload["total_verifier_ms"] == pytest.approx(integrity_ms + 0.4)

    snap = metrics.summary(enabled=True)
    assert snap["enabled"] is True
    assert snap["queries_verified"] == 5
    assert snap["per_node"] == {
        "node-1": {"accept": 5, "reject": 0, "uncertain": 5},
        "node-2": {"accept": 0, "reject": 5, "uncertain": 0},
    }
    assert snap["per_stage_counts"] == {
        "integrity": 15,
        "outlier": 0,
        "relevance_gate": 10,
    }

    expected_p50, expected_p95 = np.percentile([2.0, 3.0, 4.0, 10.0], [50, 95])
    assert snap["stage_timings_ms"]["integrity"]["samples"] == 4
    assert snap["stage_timings_ms"]["integrity"]["p50"] == pytest.approx(
        round(float(expected_p50), 3)
    )
    assert snap["stage_timings_ms"]["integrity"]["p95"] == pytest.approx(
        round(float(expected_p95), 3)
    )
    assert "outlier" not in snap["stage_timings_ms"]

    metrics.reset()
    empty = metrics.summary(enabled=False)
    assert empty == {
        "enabled": False,
        "queries_verified": 0,
        "per_node": {},
        "per_stage_counts": {},
        "stage_timings_ms": {},
    }


# ---------------------------------------------------------------------------
# Endpoint tests: GET /api/v1/verifier/summary & structured per-query logs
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


def test_verifier_summary_endpoint_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    client = TestClient(app)

    monkeypatch.setattr(endpoints, "judge_config", JudgeConfig())
    monkeypatch.setattr(endpoints, "verifier_metrics", VerifierMetrics())

    resp = client.get("/api/v1/verifier/summary")
    assert resp.status_code == 200
    assert resp.json() == {
        "enabled": False,
        "queries_verified": 0,
        "per_node": {},
        "per_stage_counts": {},
        "stage_timings_ms": {},
    }


def test_query_endpoint_updates_verifier_summary_and_emits_structured_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    nodes_payload = {
        "node-accept": {
            "results": [{"content": "high relevance chunk", "score": 0.9, "metadata": {}}],
            "doc_embeddings": [[1.0, 0.0]],
        },
        "node-uncertain": {
            "results": [{"content": "mid relevance chunk", "score": 0.8, "metadata": {}}],
            "doc_embeddings": [[1.0, 0.0]],
        },
        "node-reject": {
            "results": [{"content": "spoofed embedding chunk", "score": 0.9, "metadata": {}}],
            # Orthogonal embedding rejected at IntegrityStage
            "doc_embeddings": [[0.0, 1.0]],
        },
    }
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
    router = TrustAwareRouter(
        k_route=3,
        cold_start_s0=1.0,
        warmup_queries=0,
        explore_interval=0,
        defense_mode="rel_cons_agr",
    )
    server = _FakeFlowerServer(registry=registry, nodes_payload=nodes_payload)

    class _StubReranker:
        name = "stub"

        def score(self, query: str, passages: list[str]) -> list[float]:
            mapping = {
                "high relevance chunk": 0.92,
                "mid relevance chunk": 0.50,
                "spoofed embedding chunk": 0.95,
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
    )
    cascade = Cascade(
        stages=[
            IntegrityStage(cfg.verifier.integrity),
            OutlierStage(cfg.verifier.outlier),
            RelevanceGateStage(cfg.verifier.relevance_gate),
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
    monkeypatch.setattr(endpoints, "reranker", _StubReranker())
    monkeypatch.setattr(endpoints, "verifier_cascade", cascade)
    monkeypatch.setattr(endpoints, "verifier_node_stats", NodeStatsStore(persist_path=None))
    monkeypatch.setattr(endpoints, "verifier_metrics", VerifierMetrics())

    with caplog.at_level(logging.INFO, logger="coordinator.api"):
        for _ in range(2):
            resp = client.post(
                "/api/v1/query", json={"query": "clinical query", "use_llm": False}
            )
            assert resp.status_code == 200

    # Verify structured per-query log lines
    prefix = "verifier_query_summary "
    structured_records = [
        rec.getMessage()
        for rec in caplog.records
        if rec.getMessage().startswith(prefix)
    ]
    assert len(structured_records) == 2
    for msg in structured_records:
        payload = json.loads(msg[len(prefix) :])
        assert payload["stages_run"] == ["integrity", "outlier", "relevance_gate"]
        assert payload["stage_counts"] == {
            "integrity": 3,
            "outlier": 2,
            "relevance_gate": 2,
        }
        assert payload["verdict_counts"] == {"accept": 1, "reject": 1, "uncertain": 1}
        assert payload["rejected_count"] == 1
        assert payload["all_rejected"] is False
        assert payload["total_verifier_ms"] >= 0.0

    # Verify GET /api/v1/verifier/summary reflects both queries
    summary_resp = client.get("/api/v1/verifier/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()

    assert summary["enabled"] is True
    assert summary["queries_verified"] == 2
    assert summary["per_node"] == {
        "node-accept": {"accept": 2, "reject": 0, "uncertain": 0},
        "node-reject": {"accept": 0, "reject": 2, "uncertain": 0},
        "node-uncertain": {"accept": 0, "reject": 0, "uncertain": 2},
    }
    assert summary["per_stage_counts"] == {
        "integrity": 6,
        "outlier": 4,
        "relevance_gate": 4,
    }
    for stage in ("integrity", "outlier", "relevance_gate"):
        timing = summary["stage_timings_ms"][stage]
        assert timing["samples"] == 2
        assert 0.0 <= timing["p50"] <= timing["p95"]


# ---------------------------------------------------------------------------
# Admin Dashboard in-process rendering tests (disabled & enabled verifier)
# ---------------------------------------------------------------------------


class _StreamlitStop(RuntimeError):
    """Sentinel raised if st.stop() is invoked."""


class _FakeStreamlitBlock:
    def __init__(self, host: "_FakeStreamlit") -> None:
        self._host = host

    def __enter__(self) -> "_FakeStreamlitBlock":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def metric(self, label: str, value: Any, *args: Any, **kwargs: Any) -> None:
        self._host.metrics.append((label, value))

    def caption(self, text: str, *args: Any, **kwargs: Any) -> None:
        self._host.captions.append(str(text))


class _FakeStreamlit(types.ModuleType):
    """Lightweight in-process Streamlit stub recording messages, metrics, and DataFrames."""

    def __init__(self) -> None:
        super().__init__("streamlit")
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.captions: list[str] = []
        self.subheaders: list[str] = []
        self.metrics: list[tuple[str, Any]] = []
        self.dataframes: list[Any] = []
        self.tabs_created: list[list[str]] = []

        def _cache_data(*args: Any, **kwargs: Any) -> Any:
            def _decorator(fn: Any) -> Any:
                return fn

            return _decorator

        _cache_data.clear = lambda: None  # type: ignore[attr-defined]
        self.cache_data = _cache_data

    def set_page_config(self, *args: Any, **kwargs: Any) -> None:
        pass

    def title(self, *args: Any, **kwargs: Any) -> None:
        pass

    def divider(self, *args: Any, **kwargs: Any) -> None:
        pass

    def subheader(self, text: str, *args: Any, **kwargs: Any) -> None:
        self.subheaders.append(str(text))

    def caption(self, text: str, *args: Any, **kwargs: Any) -> None:
        self.captions.append(str(text))

    def info(self, text: str, *args: Any, **kwargs: Any) -> None:
        self.infos.append(str(text))

    def warning(self, text: str, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(str(text))

    def error(self, text: str, *args: Any, **kwargs: Any) -> None:
        self.errors.append(str(text))

    def code(self, *args: Any, **kwargs: Any) -> None:
        pass

    def json(self, *args: Any, **kwargs: Any) -> None:
        pass

    def progress(self, *args: Any, **kwargs: Any) -> None:
        pass

    def line_chart(self, *args: Any, **kwargs: Any) -> None:
        pass

    def download_button(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def button(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def selectbox(self, label: str, options: list[Any], *args: Any, **kwargs: Any) -> Any:
        return options[0]

    def columns(self, spec: Any, *args: Any, **kwargs: Any) -> list[_FakeStreamlitBlock]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeStreamlitBlock(self) for _ in range(count)]

    def tabs(self, labels: list[str], *args: Any, **kwargs: Any) -> list[_FakeStreamlitBlock]:
        self.tabs_created.append(list(labels))
        return [_FakeStreamlitBlock(self) for _ in labels]

    def expander(self, *args: Any, **kwargs: Any) -> _FakeStreamlitBlock:
        return _FakeStreamlitBlock(self)

    def dataframe(self, df: Any, *args: Any, **kwargs: Any) -> None:
        self.dataframes.append(df)

    def metric(self, label: str, value: Any, *args: Any, **kwargs: Any) -> None:
        self.metrics.append((label, value))

    def rerun(self) -> None:
        pass

    def stop(self) -> None:
        raise _StreamlitStop("st.stop() called")


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload
class _FakeSeries:
    def __init__(self, values: list[Any]) -> None:
        self._values = list(values)

    def __iter__(self) -> Any:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def sum(self) -> Any:
        return sum(self._values)

    def mean(self) -> float:
        return float(sum(self._values) / len(self._values)) if self._values else 0.0

    def min(self) -> Any:
        return min(self._values)

    def map(self, fn: Any) -> "_FakeSeries":
        return _FakeSeries([fn(v) for v in self._values])

    def astype(self, typ: Any) -> "_FakeSeries":
        return _FakeSeries([typ(v) for v in self._values])

    def __eq__(self, other: Any) -> "_FakeSeries":  # type: ignore[override]
        return _FakeSeries([v == other for v in self._values])


class _FakeRow(dict):
    def to_dict(self) -> dict[str, Any]:
        return dict(self)


class _FakeILoc:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __getitem__(self, idx: int) -> _FakeRow:
        return _FakeRow(self._rows[idx])


class _FakeDataFrame:
    def __init__(
        self,
        data: Any = None,
        columns: list[str] | None = None,
    ) -> None:
        rows: list[dict[str, Any]] = []
        cols: list[str] = list(columns) if columns is not None else []

        if isinstance(data, dict):
            cols = cols or list(data.keys())
            length = max((len(v) for v in data.values()), default=0)
            for i in range(length):
                rows.append({k: data[k][i] for k in cols})
        elif isinstance(data, list):
            for item in data:
                row = dict(item)
                rows.append(row)
                if columns is None:
                    for k in row:
                        if k not in cols:
                            cols.append(k)

        self._rows = rows
        self.columns = cols

    @property
    def empty(self) -> bool:
        return len(self._rows) == 0

    @property
    def iloc(self) -> _FakeILoc:
        return _FakeILoc(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, col: str) -> bool:
        return col in self.columns

    def get(self, col: str, default: Any = None) -> Any:
        return self[col] if col in self.columns else default

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return _FakeSeries([row.get(key) for row in self._rows])
        if isinstance(key, list):
            return _FakeDataFrame(
                [{c: row.get(c) for c in key} for row in self._rows],
                columns=list(key),
            )
        if isinstance(key, _FakeSeries):
            filtered = [row for row, keep in zip(self._rows, key) if keep]
            return _FakeDataFrame(filtered, columns=list(self.columns))
        raise KeyError(key)

    def __setitem__(self, col: str, value: Any) -> None:
        if col not in self.columns:
            self.columns.append(col)
        if isinstance(value, (_FakeSeries, list)):
            for row, item in zip(self._rows, value):
                row[col] = item
        else:
            for row in self._rows:
                row[col] = value

    def copy(self) -> "_FakeDataFrame":
        return _FakeDataFrame(
            [dict(row) for row in self._rows], columns=list(self.columns)
        )

    def sort_values(self, col: str, ascending: bool = True) -> "_FakeDataFrame":
        sorted_rows = sorted(
            self._rows, key=lambda row: row.get(col), reverse=not ascending
        )
        return _FakeDataFrame(sorted_rows, columns=list(self.columns))

    def to_csv(self, index: bool = False) -> str:
        header = ",".join(self.columns)
        lines = [header]
        for row in self._rows:
            lines.append(",".join(str(row.get(c, "")) for c in self.columns))
        return "\n".join(lines) + "\n"


def _ensure_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        import pandas  # noqa: F401
    except ModuleNotFoundError:
        fake_pd = types.ModuleType("pandas")
        fake_pd.DataFrame = _FakeDataFrame  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pandas", fake_pd)

def _run_dashboard(
    monkeypatch: pytest.MonkeyPatch,
    verifier_payload: dict[str, Any] | Exception,
) -> _FakeStreamlit:
    _ensure_pandas(monkeypatch)
    fake_st = _FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    nodes_payload = {
        "nodes": [
            {
                "node_id": "node-1",
                "status": "healthy",
                "trust_score": 0.95,
                "u_rel": 0.98,
                "u_cons": 0.96,
                "u_agr": 0.94,
                "s_i": 0.90,
                "feedback_count": 5,
                "domain": "medical",
                "attestation_status": "verified",
                "hardware_fingerprint": "fp-abc123",
            }
        ]
    }

    def _fake_get(url: str, headers: dict[str, str] | None = None, timeout: int = 8) -> Any:
        if url.endswith("/nodes"):
            return _FakeHTTPResponse(nodes_payload)
        if url.endswith("/verifier/summary"):
            if isinstance(verifier_payload, Exception):
                raise verifier_payload
            return _FakeHTTPResponse(verifier_payload)
        if url.endswith("/tasr/summary"):
            return _FakeHTTPResponse({"total_queries": 5, "warmup_queries": 2, "nodes": {}})
        if url.endswith("/attestation/summary"):
            return _FakeHTTPResponse({})
        if url.endswith("/health"):
            return _FakeHTTPResponse(
                {"status": "healthy", "healthy_nodes": 1, "registered_nodes": 1}
            )
        return _FakeHTTPResponse({}, status_code=404)

    monkeypatch.setattr(requests, "get", _fake_get)
    runpy.run_path(str(DASHBOARD_PATH), run_name="__main__")
    return fake_st


def test_dashboard_renders_cleanly_with_disabled_message_when_verifier_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_st = _run_dashboard(
        monkeypatch,
        verifier_payload={
            "enabled": False,
            "queries_verified": 0,
            "per_node": {},
            "per_stage_counts": {},
            "stage_timings_ms": {},
        },
    )

    assert fake_st.errors == []
    assert any("disabled" in msg.lower() for msg in fake_st.infos)
    # Only the Overview node telemetry table is rendered; no verifier tables rendered
    assert len(fake_st.dataframes) == 1


def test_dashboard_renders_cleanly_when_verifier_endpoint_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_st = _run_dashboard(
        monkeypatch,
        verifier_payload=requests.exceptions.ConnectionError("connection refused"),
    )

    assert fake_st.errors == []
    assert any("disabled" in msg.lower() for msg in fake_st.infos)


def test_dashboard_renders_verifier_tables_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_st = _run_dashboard(
        monkeypatch,
        verifier_payload={
            "enabled": True,
            "queries_verified": 4,
            "per_node": {
                "node-1": {"accept": 3, "reject": 1, "uncertain": 2},
                "node-2": {"accept": 0, "reject": 4, "uncertain": 0},
            },
            "per_stage_counts": {"integrity": 10, "outlier": 8, "relevance_gate": 6},
            "stage_timings_ms": {
                "integrity": {"p50": 0.15, "p95": 0.42, "samples": 4},
                "outlier": {"p50": 0.09, "p95": 0.25, "samples": 4},
            },
        },
    )

    assert fake_st.errors == []
    assert not any("disabled" in msg.lower() for msg in fake_st.infos)
    # 1 Overview table + 3 Verifier tables (per-node, per-stage, timings)
    assert len(fake_st.dataframes) == 4

    node_df, stage_df, timings_df = fake_st.dataframes[1], fake_st.dataframes[2], fake_st.dataframes[3]
    assert list(node_df["node_id"]) == ["node-1", "node-2"]
    assert list(node_df["reject"]) == [1, 4]
    assert list(stage_df["stage"]) == ["integrity", "outlier", "relevance_gate"]
    assert list(stage_df["pass_through_count"]) == [10, 8, 6]
    assert list(timings_df["stage"]) == ["integrity", "outlier"]
    assert list(timings_df["p95_ms"]) == [0.42, 0.25]


