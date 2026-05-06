# Retrieval evaluation harness

A reproducible benchmark for the `haystack_api` retrieval pipeline. Each change to the search path — new retriever, reranker, or collection schema — gets its own results file, and `compare.py` produces a side-by-side delta against a chosen baseline.

## What's in here

| File | Purpose |
|---|---|
| `knowledge-base.json` | 1034 pre-chunked documents. Each row has `chunk_id` (sha256-style) + content + parent metadata. Ingested into Qdrant index `test_col_1` outside this harness. |
| `core-tests.json` | 509 questions whose answer is in **exactly one** chunk. `context_ids` is the ground-truth list. |
| `summary-tests.json` | 288 questions whose answer is synthesized from **multiple** chunks. `context_ids` lists all of them. |
| `run_eval.py` | Hits `/query` for every test, then `/evaluators/information-retrieval` for k ∈ {1, 3, 5}, writes aggregated metrics. |
| `compare.py` | Side-by-side table of two run_eval.py result files. |
| `migrate_to_hybrid.py` | Builds a hybrid (dense + sparse) collection from an existing dense-only one without recomputing dense embeddings. Used by exp_003. |
| `results/` | Output JSON. Gitignored. |

## Running a baseline

The default pipeline (`PIPELINE_CONFIG=en_gen`) and `col_1` are the baseline.

```bash
make up                     # boot stack
uv run python rag_eval/run_eval.py \
    --label baseline \
    --collection-name col_1 \
    --output rag_eval/results/baseline.json
```

`--limit 10` is handy for smoke runs.

## Running an experiment

Most experiments require a different `PIPELINE_CONFIG` (so the search pipeline
swaps in the new retriever) and possibly a different collection (if the
indexing path changed).

For exp_003:

```bash
make down
PIPELINE_CONFIG=exp_003_hybrid_search make dev   # use dev compose so Qdrant 6333 is host-exposed

# one-time: build hybrid collection by copying dense from col_1 + adding BM42 sparse
QDRANT_HOST=localhost uv run python rag_eval/migrate_to_hybrid.py \
    --source-index test_col_1 \
    --target-index test_col_1_hybrid

uv run python rag_eval/run_eval.py \
    --label exp_003_hybrid \
    --collection-name col_1_hybrid \
    --output rag_eval/results/exp_003_hybrid.json
```

## Comparing

```bash
uv run python rag_eval/compare.py \
    rag_eval/results/baseline.json \
    rag_eval/results/exp_003_hybrid.json
```

Prints accuracy / precision / recall / MRR / MAP per (suite × k) with deltas.

## Metric definitions

All metrics come from `haystack_api/controller/evaluators.py`. They're computed
**per query** then averaged across the suite.

- **accuracy@k** — 1 if any ground-truth chunk is in top-k, else 0
- **precision@k** — `|top_k ∩ ground_truth| / k`
- **recall@k** — `|top_k ∩ ground_truth| / |ground_truth|`
- **MRR** — `1 / (rank_of_first_hit + 1)`, capped at top-k
- **MAP@k** — average of precision-at-each-hit, normalized by `min(k, |ground_truth|)`

For `core-tests` (single ground-truth chunk), accuracy@k == recall@k.
