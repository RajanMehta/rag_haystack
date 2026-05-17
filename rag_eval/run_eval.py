"""
Retrieval evaluation harness.

Runs every test in `core-tests.json` and `summary-tests.json` against the
running haystack_api `/query` endpoint, then scores each query with
`/evaluators/information-retrieval` for k in {1, 3, 5}. Aggregates per
test set + per k and writes JSON.

Usage:
    uv run python rag_eval/run_eval.py \\
        --base-url http://localhost:31415 \\
        --institution-id test \\
        --collection-name col_1 \\
        --output rag_eval/results/baseline.json \\
        --label baseline
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "rag_eval"
DEFAULT_K_VALUES = "1,3,5"  # CLI default — preserves prior result-file shape
K_VALUES: list[int] = [1, 3, 5]  # rebound in main() from --k-values
RETRIEVAL_TOP_K = 5  # rebound in main() to max(K_VALUES)
DEFAULT_CONCURRENCY = 8
DEFAULT_TIMEOUT_SEC = 60.0


@dataclass
class TestCase:
    suite: str  # "core" | "summary"
    question: str
    ground_truth_ids: list[str]
    raw: dict[str, Any]


@dataclass
class QueryOutcome:
    test: TestCase
    retrieved: list[dict[str, Any]]  # [{"id": str, "score": float}, ...]
    metrics_per_k: dict[int, dict[str, float]] = field(default_factory=dict)
    error: str | None = None


def _parse_context_ids(value: Any) -> list[str]:
    """`context_ids` arrives as a stringified list (single-quoted)."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        return [str(v) for v in ast.literal_eval(value)]
    raise TypeError(f"Unexpected context_ids type: {type(value)}")


def _load_suite(path: Path, suite: str, limit: int | None) -> list[TestCase]:
    with path.open() as f:
        rows = json.load(f)
    if limit:
        rows = rows[:limit]
    cases: list[TestCase] = []
    for row in rows:
        try:
            gt = _parse_context_ids(row["context_ids"])
        except Exception as exc:
            print(f"[warn] {suite}: skipping malformed context_ids: {exc}", file=sys.stderr)
            continue
        cases.append(
            TestCase(
                suite=suite,
                question=row["question"],
                ground_truth_ids=gt,
                raw=row,
            )
        )
    return cases


def _extract_retrieved_docs(query_response: dict[str, Any]) -> list[dict[str, Any]]:
    """Pull docs out of the `embedding_retriever` step in raw_results.

    Ground truth `context_ids` reference the original `chunk_id` field from
    the knowledge-base JSON, NOT the Haystack-auto-generated `Document.id`
    (which is a hash of content). Prefer `meta.chunk_id` when present and
    fall back to `id` only if the corpus didn't carry chunk_id metadata.
    """
    raw = query_response.get("raw_results") or {}
    retriever = raw.get("embedding_retriever") or {}
    docs = retriever.get("documents") or []
    out: list[dict[str, Any]] = []
    for d in docs:
        if not isinstance(d, dict):
            continue
        meta = d.get("meta") or {}
        doc_id = meta.get("chunk_id") or d.get("id")
        if doc_id is None:
            continue
        score = d.get("score")
        out.append({"id": str(doc_id), "score": float(score) if score is not None else 0.0})
    return out


async def _run_one_query(
    client: httpx.AsyncClient,
    case: TestCase,
    institution_id: str,
    collection_name: str,
    pipeline_name: str,
    top_k: int,
) -> QueryOutcome:
    payload = {
        "query": case.question,
        "pipeline_name": pipeline_name,
        "institution_id": institution_id,
        "collection_name": collection_name,
        "params": {"top_k": top_k, "threshold": 0.0, "generate": False},
    }
    try:
        resp = await client.post("/query", json=payload, timeout=DEFAULT_TIMEOUT_SEC)
        resp.raise_for_status()
        body = resp.json()
    except Exception as exc:
        return QueryOutcome(test=case, retrieved=[], error=f"query: {exc!r}")

    retrieved = _extract_retrieved_docs(body)
    return QueryOutcome(test=case, retrieved=retrieved)


async def _score_outcome(
    client: httpx.AsyncClient,
    outcome: QueryOutcome,
) -> None:
    if outcome.error or not outcome.test.ground_truth_ids:
        return
    for k in K_VALUES:
        try:
            resp = await client.post(
                "/evaluators/information-retrieval",
                json={
                    "ground_truth_documents": outcome.test.ground_truth_ids,
                    "retrieved_documents": outcome.retrieved,
                    "k": k,
                },
                timeout=DEFAULT_TIMEOUT_SEC,
            )
            resp.raise_for_status()
            outcome.metrics_per_k[k] = resp.json()
        except Exception as exc:
            outcome.error = f"eval(k={k}): {exc!r}"
            return


async def _drive(
    cases: list[TestCase],
    base_url: str,
    institution_id: str,
    collection_name: str,
    pipeline_name: str,
    concurrency: int,
) -> list[QueryOutcome]:
    sem = asyncio.Semaphore(concurrency)
    outcomes: list[QueryOutcome] = []
    completed = 0
    total = len(cases)
    started = time.time()
    last_log = started

    async with httpx.AsyncClient(base_url=base_url) as client:

        async def _one(case: TestCase) -> None:
            nonlocal completed, last_log
            async with sem:
                outcome = await _run_one_query(
                    client, case, institution_id, collection_name, pipeline_name, RETRIEVAL_TOP_K
                )
                await _score_outcome(client, outcome)
                outcomes.append(outcome)
                completed += 1
                if time.time() - last_log >= 5.0 or completed == total:
                    elapsed = time.time() - started
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (total - completed) / rate if rate > 0 else 0
                    print(
                        f"  progress {completed}/{total}  " f"({rate:.1f} q/s, eta {eta:.0f}s)",
                        file=sys.stderr,
                    )
                    last_log = time.time()

        await asyncio.gather(*(_one(c) for c in cases))
    return outcomes


def _aggregate(outcomes: list[QueryOutcome]) -> dict[str, Any]:
    """Mean of accuracy/precision/recall/mrr/map per (suite, k)."""
    by_suite: dict[str, dict[int, list[dict[str, float]]]] = {}
    for o in outcomes:
        if o.error or not o.metrics_per_k:
            continue
        suite_bucket = by_suite.setdefault(o.test.suite, {})
        for k, m in o.metrics_per_k.items():
            suite_bucket.setdefault(k, []).append(m)

    out: dict[str, Any] = {}
    for suite, k_buckets in by_suite.items():
        per_k: dict[str, dict[str, float]] = {}
        for k in K_VALUES:
            rows = k_buckets.get(k, [])
            if not rows:
                continue
            n = len(rows)
            avg = {
                metric: sum(r[metric] for r in rows) / n for metric in ("accuracy", "precision", "recall", "mrr", "map")
            }
            avg["n"] = n
            per_k[f"k={k}"] = avg
        out[suite] = per_k
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("HAYSTACK_BASE_URL", "http://localhost:31415"))
    parser.add_argument("--institution-id", default="test")
    parser.add_argument("--collection-name", default="col_1")
    parser.add_argument("--pipeline-name", default="search_pipeline")
    parser.add_argument("--label", required=True, help="freeform label written into output (e.g. baseline)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None, help="cap test count per suite (smoke runs)")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument(
        "--k-values",
        default=DEFAULT_K_VALUES,
        help=f"comma-separated k values to score (default: {DEFAULT_K_VALUES}). " "RETRIEVAL_TOP_K is set to max(k).",
    )
    args = parser.parse_args()

    global K_VALUES, RETRIEVAL_TOP_K
    try:
        K_VALUES = [int(x) for x in args.k_values.split(",") if x.strip()]
    except ValueError as exc:
        parser.error(f"--k-values must be comma-separated integers: {exc}")
    if not K_VALUES:
        parser.error("--k-values must contain at least one integer")
    RETRIEVAL_TOP_K = max(K_VALUES)
    print(f"scoring at k={K_VALUES}, fetching top {RETRIEVAL_TOP_K} per query", file=sys.stderr)

    suites: list[tuple[str, Path]] = []
    if not args.summary_only:
        suites.append(("core", DATA_DIR / "core-tests.json"))
    if not args.core_only:
        suites.append(("summary", DATA_DIR / "summary-tests.json"))

    cases: list[TestCase] = []
    for suite, path in suites:
        before = len(cases)
        cases.extend(_load_suite(path, suite, args.limit))
        print(f"loaded {len(cases) - before} cases from {suite}", file=sys.stderr)

    print(f"running {len(cases)} queries against {args.base_url} (concurrency={args.concurrency})", file=sys.stderr)
    started = time.time()
    outcomes = asyncio.run(
        _drive(
            cases,
            args.base_url,
            args.institution_id,
            args.collection_name,
            args.pipeline_name,
            args.concurrency,
        )
    )
    elapsed = time.time() - started

    failures = [
        {
            "suite": o.test.suite,
            "question": o.test.question[:120],
            "error": o.error,
        }
        for o in outcomes
        if o.error
    ]

    queries_run = {suite: sum(1 for o in outcomes if o.test.suite == suite) for suite, _ in suites}

    output = {
        "label": args.label,
        "pipeline_config_env": os.environ.get("PIPELINE_CONFIG", "unknown"),
        "institution_id": args.institution_id,
        "collection_name": args.collection_name,
        "pipeline_name": args.pipeline_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(elapsed, 1),
        "k_values": K_VALUES,
        "retrieval_top_k": RETRIEVAL_TOP_K,
        "queries_run": queries_run,
        "successes": sum(1 for o in outcomes if not o.error),
        "failure_count": len(failures),
        "metrics": _aggregate(outcomes),
        "failures": failures,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(output, f, indent=2)

    print(f"wrote {args.output}", file=sys.stderr)
    print(json.dumps(output["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
