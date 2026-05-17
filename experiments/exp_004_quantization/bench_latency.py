"""
Latency + memory bench for exp_004_quantization.

Measures end-to-end `/query` latency and Qdrant collection memory footprint
for a given collection. Run once against the float32 baseline and once against
the TurboQuant-4bit variant, then compare the two output JSONs.

What it captures:
  * Warmup pass (10 queries, discarded).
  * Sequential pass (concurrency=1) -> p50/p95/p99/mean wall-time latency.
  * Concurrent pass (concurrency=N) -> end-to-end throughput (q/s).
  * Qdrant collection telemetry via `client.get_collection()` + raw REST
    `/collections/{name}` for memory fields exposed in Qdrant 1.18.

Usage (from host, with `make dev` exposing 31415 + 6333):
    uv run python experiments/exp_004_quantization/bench_latency.py \\
        --collection-name col_1 --label baseline \\
        --output rag_eval/results/baseline_perf.json

    uv run python experiments/exp_004_quantization/bench_latency.py \\
        --collection-name col_1_q4 --label exp_004_q4 \\
        --output rag_eval/results/exp_004_q4_perf.json
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CORE_TESTS_PATH = REPO_ROOT / "rag_eval" / "core-tests.json"
DEFAULT_NUM_QUERIES = 100
DEFAULT_WARMUP = 10
DEFAULT_CONCURRENCY = 8
DEFAULT_TOP_K = 5
DEFAULT_TIMEOUT_SEC = 60.0


def _load_questions(path: Path, n: int) -> list[str]:
    with path.open() as f:
        rows = json.load(f)
    return [row["question"] for row in rows[:n]]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


async def _post_query(
    client: httpx.AsyncClient,
    question: str,
    institution_id: str,
    collection_name: str,
    pipeline_name: str,
    top_k: int,
) -> tuple[float, bool]:
    payload = {
        "query": question,
        "pipeline_name": pipeline_name,
        "institution_id": institution_id,
        "collection_name": collection_name,
        "params": {"top_k": top_k, "threshold": 0.0, "generate": False},
    }
    started = time.perf_counter()
    try:
        resp = await client.post("/query", json=payload, timeout=DEFAULT_TIMEOUT_SEC)
        resp.raise_for_status()
        ok = True
    except Exception as exc:  # noqa: BLE001
        print(f"  query error: {exc!r}", file=sys.stderr)
        ok = False
    return (time.perf_counter() - started) * 1000.0, ok  # ms


async def _run_sequential(
    base_url: str,
    questions: list[str],
    institution_id: str,
    collection_name: str,
    pipeline_name: str,
    top_k: int,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    async with httpx.AsyncClient(base_url=base_url) as client:
        for i, q in enumerate(questions):
            ms, ok = await _post_query(client, q, institution_id, collection_name, pipeline_name, top_k)
            if ok:
                latencies_ms.append(ms)
            else:
                errors += 1
            if (i + 1) % 25 == 0:
                print(f"  sequential {i + 1}/{len(questions)}", file=sys.stderr)
    return {
        "n": len(latencies_ms),
        "errors": errors,
        "mean_ms": statistics.fmean(latencies_ms) if latencies_ms else 0.0,
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
        "p99_ms": _percentile(latencies_ms, 99),
        "min_ms": min(latencies_ms) if latencies_ms else 0.0,
        "max_ms": max(latencies_ms) if latencies_ms else 0.0,
    }


async def _run_concurrent(
    base_url: str,
    questions: list[str],
    institution_id: str,
    collection_name: str,
    pipeline_name: str,
    top_k: int,
    concurrency: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    errors = 0

    async with httpx.AsyncClient(base_url=base_url) as client:

        async def _one(q: str) -> None:
            nonlocal errors
            async with sem:
                ms, ok = await _post_query(client, q, institution_id, collection_name, pipeline_name, top_k)
                if ok:
                    latencies_ms.append(ms)
                else:
                    errors += 1

        started = time.perf_counter()
        await asyncio.gather(*(_one(q) for q in questions))
        wall_seconds = time.perf_counter() - started

    return {
        "concurrency": concurrency,
        "n": len(latencies_ms),
        "errors": errors,
        "wall_seconds": round(wall_seconds, 3),
        "throughput_qps": round(len(latencies_ms) / wall_seconds, 2) if wall_seconds > 0 else 0.0,
        "mean_ms": statistics.fmean(latencies_ms) if latencies_ms else 0.0,
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
        "p99_ms": _percentile(latencies_ms, 99),
    }


def _qdrant_memory_snapshot(qdrant_host: str, qdrant_port: int, full_collection_name: str) -> dict[str, Any]:
    """Pull collection telemetry directly from Qdrant. SDK first, REST as a backstop for fields the SDK strips."""
    from qdrant_client import QdrantClient

    client = QdrantClient(host=qdrant_host, port=qdrant_port, prefer_grpc=False, timeout=30)
    info = client.get_collection(collection_name=full_collection_name)
    try:
        config_dump = info.config.model_dump(mode="json")
    except Exception:  # pragma: no cover
        config_dump = ast.literal_eval(repr(info.config))

    snapshot: dict[str, Any] = {
        "collection_name": full_collection_name,
        "status": str(info.status),
        "points_count": getattr(info, "points_count", None),
        "indexed_vectors_count": getattr(info, "indexed_vectors_count", None),
        "segments_count": getattr(info, "segments_count", None),
        "vectors_count": getattr(info, "vectors_count", None),
        "config": config_dump,
    }

    # Raw REST for the 1.18 memory telemetry fields (some are stripped by the
    # SDK's CollectionInfo model). Best-effort — if the endpoint doesn't return
    # them, we just persist what we got from the SDK.
    try:
        with httpx.Client(timeout=10.0) as http_client:
            rest = http_client.get(f"http://{qdrant_host}:{qdrant_port}/collections/{full_collection_name}")
            rest.raise_for_status()
            snapshot["rest_result"] = rest.json().get("result", {})
    except Exception as exc:  # noqa: BLE001
        snapshot["rest_error"] = repr(exc)

    return snapshot


async def _warmup(
    base_url: str,
    questions: list[str],
    institution_id: str,
    collection_name: str,
    pipeline_name: str,
    top_k: int,
    n: int,
) -> None:
    async with httpx.AsyncClient(base_url=base_url) as client:
        for q in questions[:n]:
            await _post_query(client, q, institution_id, collection_name, pipeline_name, top_k)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("HAYSTACK_BASE_URL", "http://localhost:31415"))
    parser.add_argument("--institution-id", default="test")
    parser.add_argument("--collection-name", required=True, help="e.g. col_1 or col_1_q4")
    parser.add_argument("--pipeline-name", default="search_pipeline")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-queries", type=int, default=DEFAULT_NUM_QUERIES)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--qdrant-host", default=os.environ.get("QDRANT_HOST", "localhost"))
    parser.add_argument("--qdrant-port", type=int, default=int(os.environ.get("QDRANT_HTTP_PORT", "6333")))
    parser.add_argument(
        "--core-tests",
        type=Path,
        default=CORE_TESTS_PATH,
        help="path to core-tests.json (question source for the bench)",
    )
    args = parser.parse_args()

    questions = _load_questions(args.core_tests, args.num_queries + args.warmup)
    if len(questions) < args.num_queries + args.warmup:
        print(
            f"warning: only {len(questions)} questions available; "
            f"requested {args.num_queries} + {args.warmup} warmup",
            file=sys.stderr,
        )

    warmup_qs = questions[: args.warmup]
    bench_qs = questions[args.warmup : args.warmup + args.num_queries]
    full_collection_name = f"{args.institution_id}_{args.collection_name}"

    print(f"warmup ({len(warmup_qs)} queries) against {full_collection_name}", file=sys.stderr)
    asyncio.run(
        _warmup(
            args.base_url,
            warmup_qs,
            args.institution_id,
            args.collection_name,
            args.pipeline_name,
            args.top_k,
            len(warmup_qs),
        )
    )

    print(f"sequential pass ({len(bench_qs)} queries)", file=sys.stderr)
    seq = asyncio.run(
        _run_sequential(
            args.base_url,
            bench_qs,
            args.institution_id,
            args.collection_name,
            args.pipeline_name,
            args.top_k,
        )
    )

    print(f"concurrent pass ({len(bench_qs)} queries, c={args.concurrency})", file=sys.stderr)
    conc = asyncio.run(
        _run_concurrent(
            args.base_url,
            bench_qs,
            args.institution_id,
            args.collection_name,
            args.pipeline_name,
            args.top_k,
            args.concurrency,
        )
    )

    print(f"capturing memory snapshot from Qdrant @ {args.qdrant_host}:{args.qdrant_port}", file=sys.stderr)
    memory = _qdrant_memory_snapshot(args.qdrant_host, args.qdrant_port, full_collection_name)

    out = {
        "label": args.label,
        "pipeline_config_env": os.environ.get("PIPELINE_CONFIG", "unknown"),
        "institution_id": args.institution_id,
        "collection_name": args.collection_name,
        "pipeline_name": args.pipeline_name,
        "top_k": args.top_k,
        "num_queries": len(bench_qs),
        "warmup": len(warmup_qs),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_sequential": seq,
        "latency_concurrent": conc,
        "memory": memory,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"wrote {args.output}", file=sys.stderr)
    print(
        json.dumps(
            {
                "latency_sequential": {k: seq[k] for k in ("p50_ms", "p95_ms", "p99_ms", "mean_ms")},
                "latency_concurrent": {
                    "throughput_qps": conc["throughput_qps"],
                    "p95_ms": conc["p95_ms"],
                },
                "points_count": memory.get("points_count"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
