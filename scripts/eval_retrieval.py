"""Retrieval evaluation harness for FedRAG.

Calls a running coordinator's ``POST /api/v1/query`` endpoint with
``use_llm=False``, matches returned chunk text against ground-truth
``relevant_texts`` (exact match after whitespace normalization), and computes
nDCG@k, MRR, Recall@k, and wall-clock latency percentiles (p50, p95).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np


@dataclass(frozen=True)
class EvalExample:
    """Single evaluation query with its ground-truth relevant passages."""

    query: str
    relevant_texts: list[str]
    domain: str = ""


def normalize_text(text: str) -> str:
    """Collapse all internal whitespace to single spaces and strip ends."""
    return " ".join(text.split())


def load_eval_dataset(path: Path | str) -> list[EvalExample]:
    """Load evaluation examples from a JSONL file."""
    examples: list[EvalExample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if "query" not in record or "relevant_texts" not in record:
                raise ValueError(
                    f"Line {line_no} in {path} must contain 'query' and 'relevant_texts'"
                )
            examples.append(
                EvalExample(
                    query=str(record["query"]),
                    relevant_texts=[str(t) for t in record["relevant_texts"]],
                    domain=str(record.get("domain", "")),
                )
            )
    return examples


def _relevance_flags(
    returned_texts: Sequence[str],
    relevant_texts: Sequence[str],
    k: int,
) -> list[int]:
    """Return binary relevance flags (0/1) for the top-k returned passages.

    Each ground-truth passage is credited at most once so duplicate chunks from
    multiple nodes cannot inflate Recall@k or nDCG@k above 1.0.
    """
    remaining = {normalize_text(t) for t in relevant_texts if normalize_text(t)}
    flags: list[int] = []
    for text in returned_texts[:k]:
        norm = normalize_text(text)
        if norm in remaining:
            flags.append(1)
            remaining.remove(norm)
        else:
            flags.append(0)
    return flags


def compute_ndcg_at_k(
    returned_texts: Sequence[str],
    relevant_texts: Sequence[str],
    k: int = 5,
) -> float:
    """Compute binary nDCG@k using exact match after whitespace normalization."""
    unique_relevant = {normalize_text(t) for t in relevant_texts if normalize_text(t)}
    ideal_hits = min(len(unique_relevant), k)
    if ideal_hits == 0:
        return 0.0

    flags = _relevance_flags(returned_texts, relevant_texts, k)
    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(flags, start=1) if rel)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def compute_mrr(
    returned_texts: Sequence[str],
    relevant_texts: Sequence[str],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank of the first relevant passage (0.0 if none)."""
    targets = {normalize_text(t) for t in relevant_texts if normalize_text(t)}
    if not targets:
        return 0.0
    candidates = returned_texts if k is None else returned_texts[:k]
    for rank, text in enumerate(candidates, start=1):
        if normalize_text(text) in targets:
            return 1.0 / rank
    return 0.0


def compute_recall_at_k(
    returned_texts: Sequence[str],
    relevant_texts: Sequence[str],
    k: int = 5,
) -> float:
    """Compute Recall@k over unique normalized relevant passages."""
    unique_relevant = {normalize_text(t) for t in relevant_texts if normalize_text(t)}
    if not unique_relevant:
        return 0.0
    flags = _relevance_flags(returned_texts, relevant_texts, k)
    return sum(flags) / len(unique_relevant)


def extract_returned_texts(payload: dict[str, Any]) -> list[str]:
    """Extract ordered passage texts from a coordinator QueryResponse payload."""
    sources = payload.get("sources") or []
    texts: list[str] = []
    for src in sources:
        if isinstance(src, dict):
            # Coordinator SourceResult uses "content"; accept "text" as fallback.
            text = src.get("content")
            if text is None:
                text = src.get("text", "")
            texts.append(str(text))
    return texts


def evaluate_retrieval(
    examples: Sequence[EvalExample],
    *,
    base_url: str = "http://localhost:8000",
    config_label: str = "baseline",
    top_k: int = 5,
    k: int = 5,
    timeout_s: float = 120.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run all evaluation examples against ``POST /api/v1/query`` and aggregate metrics."""
    endpoint = f"{base_url.rstrip('/')}/api/v1/query"
    owns_client = client is None
    http_client = client if client is not None else httpx.Client(timeout=timeout_s)

    per_query: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    try:
        for ex in examples:
            t0 = time.perf_counter()
            response = http_client.post(
                endpoint,
                json={
                    "query": ex.query,
                    "top_k": top_k,
                    "use_llm": False,
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            response.raise_for_status()

            payload = response.json()
            returned_texts = extract_returned_texts(payload)

            ndcg = compute_ndcg_at_k(returned_texts, ex.relevant_texts, k=k)
            mrr = compute_mrr(returned_texts, ex.relevant_texts)
            recall = compute_recall_at_k(returned_texts, ex.relevant_texts, k=k)

            latencies_ms.append(elapsed_ms)
            per_query.append(
                {
                    "query": ex.query,
                    "domain": ex.domain,
                    f"ndcg@{k}": ndcg,
                    "mrr": mrr,
                    f"recall@{k}": recall,
                    "latency_ms": elapsed_ms,
                    "num_returned": len(returned_texts),
                }
            )
    finally:
        if owns_client:
            http_client.close()

    n = len(per_query)
    if n > 0:
        mean_ndcg = float(np.mean([row[f"ndcg@{k}"] for row in per_query]))
        mean_mrr = float(np.mean([row["mrr"] for row in per_query]))
        mean_recall = float(np.mean([row[f"recall@{k}"] for row in per_query]))
        p50_ms = float(np.percentile(latencies_ms, 50))
        p95_ms = float(np.percentile(latencies_ms, 95))
    else:
        mean_ndcg = mean_mrr = mean_recall = p50_ms = p95_ms = 0.0

    return {
        "config_label": config_label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "num_queries": n,
        "top_k": top_k,
        "k": k,
        "metrics": {
            f"ndcg@{k}": mean_ndcg,
            "mrr": mean_mrr,
            f"recall@{k}": mean_recall,
        },
        "latency_ms": {
            "p50": p50_ms,
            "p95": p95_ms,
        },
        "per_query": per_query,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the retrieval evaluation script."""
    parser = argparse.ArgumentParser(
        description="Evaluate FedRAG retrieval quality and latency against a running coordinator."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("tests/fixtures/eval_small.jsonl"),
        help="Path to JSONL evaluation file.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Coordinator base URL (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--config-label",
        type=str,
        default="baseline",
        help="Label stored in the output JSON to identify this configuration.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.json"),
        help="Path to write evaluation results JSON.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="top_k requested per node in POST /api/v1/query (default: 5).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request HTTP timeout in seconds (default: 120.0).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    examples = load_eval_dataset(args.dataset)
    results = evaluate_retrieval(
        examples,
        base_url=args.url,
        config_label=args.config_label,
        top_k=args.top_k,
        k=5,
        timeout_s=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    metrics = results["metrics"]
    latency = results["latency_ms"]
    print(
        f"[{args.config_label}] n={results['num_queries']} | "
        f"nDCG@5={metrics['ndcg@5']:.4f} | MRR={metrics['mrr']:.4f} | "
        f"Recall@5={metrics['recall@5']:.4f} | "
        f"p50={latency['p50']:.1f}ms | p95={latency['p95']:.1f}ms"
    )
    print(f"Wrote results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())