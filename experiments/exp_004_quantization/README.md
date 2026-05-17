# exp_004 — TurboQuant 4-bit Quantization

**PIPELINE_CONFIG value:** `exp_004_quantization`

## The idea

Stock dense retrieval stores 768-dim float32 vectors entirely in RAM (~3KB/vec plus the HNSW graph). As a collection grows, the RAM footprint climbs and scans slow down. Qdrant 1.18 ships **TurboQuant** — variable-bit (1 / 1.5 / 2 / 4-bit) quantization that builds a compact in-RAM shortlist used for first-pass candidate selection, optionally rescored against the full-precision originals.

This experiment enables 4-bit TurboQuant on a clone of `test_col_1` with float32 originals pushed to disk (`on_disk=true`) and the quantized representation pinned in RAM (`always_ram=true`). At query time we force `rescore=true` with `oversampling=2.0`, so each query fetches `2× top_k` candidates via the 4-bit shortlist, then re-scores those against the originals (read from disk) before returning.

## What's new vs. base

| Layer | Base (`en_gen`) | exp_004 |
|---|---|---|
| Qdrant collection | float32 vectors in RAM, no quantization | float32 originals **on disk**, 4-bit TurboQuant pinned in RAM |
| `quantization_config` | `None` | `{"turbo": {"bits": "bits4", "always_ram": true}}` |
| `on_disk` | `false` | `true` |
| Retriever | `CustomQdrantRetriever` | `CustomQuantizedRetriever` (injects `SearchParams(quantization=QuantizationSearchParams(rescore=true, oversampling=2.0))`) |
| Indexing / embedder / generation | unchanged | unchanged |

The retriever swap is purely query-time; the new collection is built by **copying vectors and payloads from `test_col_1`** (no re-embedding) via [`rag_eval/migrate_to_quantized.py`](../../rag_eval/migrate_to_quantized.py).

## How to run

### 1. Boot the stack with this experiment selected

```bash
PIPELINE_CONFIG=exp_004_quantization make dev
```

(`make dev` exposes Qdrant 6333 to the host, which both the migration script and the latency bench use.)

### 2. Build the quantized collection from the existing dense-only one

```bash
QDRANT_HOST=localhost uv run python rag_eval/migrate_to_quantized.py \
    --source-index test_col_1 \
    --target-index test_col_1_q4
```

The script creates the target with TurboQuant 4-bit + `on_disk=true`, then scrolls `test_col_1` and batch-upserts every point (id + vector + payload) into the new collection. No dense re-encode.

### 3. Smoke-test a query

```bash
curl -s http://localhost:31415/query -H 'content-type: application/json' -d '{
    "query": "What is HNSW?",
    "pipeline_name": "search_pipeline",
    "institution_id": "test",
    "collection_name": "col_1_q4",
    "params": {"top_k": 5, "generate": false}
}' | jq '.results.documents | length'
```

Expect `5`.

### 4. Retrieval-quality eval at k=1,3,5,7

Re-run the baseline at k=7 so both result files cover the same k set:

```bash
uv run python rag_eval/run_eval.py \
    --label exp_004_baseline_rerun \
    --collection-name col_1 \
    --k-values 1,3,5,7 \
    --output rag_eval/results/baseline_k7.json

uv run python rag_eval/run_eval.py \
    --label exp_004_q4 \
    --collection-name col_1_q4 \
    --k-values 1,3,5,7 \
    --output rag_eval/results/exp_004_q4.json

uv run python rag_eval/compare.py \
    rag_eval/results/baseline_k7.json \
    rag_eval/results/exp_004_q4.json
```

### 5. Latency + memory bench

```bash
uv run python experiments/exp_004_quantization/bench_latency.py \
    --collection-name col_1 --label baseline \
    --output rag_eval/results/baseline_perf.json

uv run python experiments/exp_004_quantization/bench_latency.py \
    --collection-name col_1_q4 --label exp_004_q4 \
    --output rag_eval/results/exp_004_q4_perf.json
```

The bench script runs a 10-query warmup (discarded), then measures sequential p50/p95/p99 latency, concurrent throughput (default c=8), and Qdrant collection telemetry (`/collections/{name}`, including 1.18 memory fields when present). All output JSON lands in `rag_eval/results/`.

## Reading order

1. [`pipeline_config.py`](pipeline_config.py) — the DAG; note `_qdrant_store_params()` for the TurboQuant + `on_disk` config and `_quantized_retriever()` for the retriever swap.
2. [`components/quantized_retriever.py`](components/quantized_retriever.py) — `CustomQuantizedRetriever`. Inherits `CustomQdrantRetriever`'s runtime-`index` swap; wraps the underlying Qdrant client's `query_points` / `query_points_groups` for the duration of each call to inject `search_params.quantization`.
3. [`../../rag_eval/migrate_to_quantized.py`](../../rag_eval/migrate_to_quantized.py) — collection creation + point copy.
4. [`bench_latency.py`](bench_latency.py) — what the latency/memory results in `rag_eval/results/` are based on.

## Gotchas

- **Quantization is collection-creation-only.** Qdrant cannot enable, disable, or change quantization on an existing collection. The migration script always creates a fresh target.
- **TurboQuant `bits` is a string enum.** Use `"bits1"`, `"bits1_5"`, `"bits2"`, or `"bits4"` — passing the integer `4` fails Qdrant's pydantic validation.
- **`on_disk=true` is the RAM win, not quantization alone.** With `always_ram=true` on the quantized config and `on_disk=true` on the vector params, originals live on disk and only the 4-bit shortlist sits in RAM. Without `on_disk=true` the quantized representation is *added* to RAM — you'd see latency gains but no memory reduction.
- **Rescoring reads from disk.** With this config, every query that does `rescore=true` performs an extra disk read for the oversampled candidates. The fixed `oversampling=2.0` is a defensible default but `rescore=false` would be faster (and worse recall) — easy to A/B by editing `_quantized_retriever()` in the pipeline config.

## Files

```
experiments/exp_004_quantization/
├── README.md
├── __init__.py
├── pipeline_config.py
├── bench_latency.py
└── components/
    ├── __init__.py
    └── quantized_retriever.py
```

Plus, outside this folder:
- [`rag_eval/migrate_to_quantized.py`](../../rag_eval/migrate_to_quantized.py) — collection migration utility
- [`rag_eval/run_eval.py`](../../rag_eval/run_eval.py) — gained an additive `--k-values` flag (default unchanged)
