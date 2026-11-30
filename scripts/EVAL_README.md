# Retrieval Evaluation Harness

`scripts/eval_retrieval.py` measures retrieval quality (`nDCG@5`, `MRR`, `Recall@5`) and end-to-end query latency (`p50`, `p95`) against a running FedRAG coordinator with LLM synthesis disabled (`use_llm: false`).

## Dataset Format

One JSON object per line (`.jsonl`):

```json
{"query": "What happens to existing bond prices when interest rates rise?", "relevant_texts": ["exact chunk text"], "domain": "economics"}
```

Returned passages from sources[*].content are matched against relevant_texts using exact string equality after collapsing whitespace.

## Running Against a Live Coordinator

Start the coordinator and retrieval nodes (docker compose up -d).

Run the baseline evaluation:

```bash
poetry run python scripts/eval_retrieval.py \
  --dataset tests/fixtures/eval_small.jsonl \
  --url http://localhost:8000 \
  --config-label baseline \
  --output workspace/coordinator/eval_baseline.json
```

Re-run with --config-label rerank_only or --config-label full_cascade after enabling flags in coordinator/judge_config.yaml, then compare the output JSON files.

## Running Unit Tests

```bash
poetry run pytest tests/test_eval_retrieval.py -q
```

---

### 4. `tests/test_eval_retrieval.py`

```python
"""Unit tests for scripts/eval_retrieval.py using a mocked HTTP client."""
from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import pytest

from scripts.eval_retrieval import (
    EvalExample,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    evaluate_retrieval,
    load_eval_dataset,
    main,
    normalize_text,
)


def test_normalize_text_collapses_whitespace() -> None:
    assert normalize_text("  hello \n\t  world  ") == "hello world"


def test_metrics_on_hand_computed_examples() -> None:
    # 2 relevant docs; hits at ranks 2 and 4
    returned_1 = ["doc X", "doc   A\n", "doc Y", "doc B", "doc Z"]
    relevant_1 = ["doc A", "doc B"]
    idcg_2 = 1.0 + 1.0 / math.log2(3)
    dcg_1 = 1.0 / math.log2(3) + 1.0 / math.log2(5)

    assert compute_mrr(returned_1, relevant_1) == pytest.approx(0.5)
    assert compute_recall_at_k(returned_1, relevant_1, k=5) == pytest.approx(1.0)
    assert compute_ndcg_at_k(returned_1, relevant_1, k=5) == pytest.approx(
        dcg_1 / idcg_2
    )

    # Duplicate relevant chunk must only be credited once
    returned_dup = ["doc A", "doc A", "doc X"]
    assert compute_recall_at_k(returned_dup, relevant_1, k=5) == pytest.approx(0.5)
    assert compute_ndcg_at_k(returned_dup, relevant_1, k=5) == pytest.approx(
        1.0 / idcg_2
    )

    # No hits
    assert compute_mrr(["doc M", "doc N"], ["doc E"]) == 0.0
    assert compute_recall_at_k(["doc M", "doc N"], ["doc E"], k=5) == 0.0
    assert compute_ndcg_at_k(["doc M", "doc N"], ["doc E"], k=5) == 0.0


def test_evaluate_retrieval_with_mocked_http_client() -> None:
    examples = [
        EvalExample(query="q1", relevant_texts=["doc A", "doc B"], domain="finance"),
        EvalExample(query="q2", relevant_texts=["doc C", "doc D"], domain="biology"),
        EvalExample(query="q3", relevant_texts=["doc E"], domain="security"),
    ]

    responses_by_query = {
        "q1": ["doc X", "doc A", "doc Y", "doc B", "doc Z"],
        "q2": ["doc   C\n", "doc W", "doc V"],
        "q3": ["doc M", "doc N"],
    }
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/query"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        texts = responses_by_query[body["query"]]
        return httpx.Response(
            200,
            json={
                "answer": None,
                "sources": [
                    {
                        "content": t,
                        "score": 0.9 - i * 0.1,
                        "metadata": {},
                        "node_id": "node-1",
                        "trust_score": 1.0,
                        "rank_score": 0.9 - i * 0.1,
                    }
                    for i, t in enumerate(texts)
                ],
                "routing_info": {
                    "strategy_used": "tasr",
                    "selected_nodes": ["node-1"],
                    "trust_scores": {"node-1": 1.0},
                    "total_nodes_queried": 1,
                    "failed_nodes": [],
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = evaluate_retrieval(
        examples,
        base_url="http://mock-coordinator:8000",
        config_label="baseline-mock",
        top_k=5,
        k=5,
        client=client,
    )
    client.close()

    # Verify use_llm=False was sent on every request
    assert len(captured_requests) == 3
    assert all(req["use_llm"] is False for req in captured_requests)
    assert all(req["top_k"] == 5 for req in captured_requests)

    idcg_2 = 1.0 + 1.0 / math.log2(3)
    expected_ndcg_1 = (1.0 / math.log2(3) + 1.0 / math.log2(5)) / idcg_2
    expected_ndcg_2 = 1.0 / idcg_2
    expected_mean_ndcg = (expected_ndcg_1 + expected_ndcg_2 + 0.0) / 3.0

    assert result["config_label"] == "baseline-mock"
    assert result["num_queries"] == 3
    assert result["metrics"]["ndcg@5"] == pytest.approx(expected_mean_ndcg)
    assert result["metrics"]["mrr"] == pytest.approx(0.5)
    assert result["metrics"]["recall@5"] == pytest.approx(0.5)
    assert result["latency_ms"]["p50"] >= 0.0
    assert result["latency_ms"]["p95"] >= result["latency_ms"]["p50"]
    assert len(result["per_query"]) == 3


def test_eval_small_fixture_loads_cleanly() -> None:
    fixture_path = Path("tests/fixtures/eval_small.jsonl")
    examples = load_eval_dataset(fixture_path)
    assert len(examples) == 20
    assert all(ex.query and ex.relevant_texts and ex.domain for ex in examples)


def test_cli_writes_output_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "mini.jsonl"
    dataset.write_text(
        json.dumps({"query": "q1", "relevant_texts": ["alpha"], "domain": "test"})
        + "\n",
        encoding="utf-8",
    )
    output_file = tmp_path / "results.json"

    def fake_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer": None,
                "sources": [{"content": "alpha", "score": 0.9}],
                "routing_info": {"strategy_used": "tasr"},
            },
        )

    real_client = httpx.Client

    def patched_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(fake_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", patched_client)

    rc = main(
        [
            "--dataset",
            str(dataset),
            "--config-label",
            "cli-test",
            "--output",
            str(output_file),
        ]
    )
    assert rc == 0
    saved = json.loads(output_file.read_text(encoding="utf-8"))
    assert saved["config_label"] == "cli-test"
    assert saved["metrics"]["ndcg@5"] == pytest.approx(1.0)
    assert saved["metrics"]["mrr"] == pytest.approx(1.0)
    assert saved["metrics"]["recall@5"] == pytest.approx(1.0)
```

## Verification Commands for Task 1

Run these from the repo root to confirm Task 1 passes before moving to Task 2:

```bash
# 1. Verify Task 1 unit tests
poetry run pytest tests/test_eval_retrieval.py -v

# 2. Verify existing non-slow test suite is completely green
poetry run pytest coordinator/tests tests -q -m "not slow and not e2e"
```

(Optional, if your Docker cluster is currently running, capture your baseline JSON now:)

```bash
poetry run python scripts/eval_retrieval.py --config-label baseline --output workspace/coordinator/eval_basel
```