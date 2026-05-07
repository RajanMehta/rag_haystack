# exp_003 — Hybrid Dense + Sparse Retrieval (BM42 + weighted blend)

## The idea

Dense vector search alone misses exact-keyword matches: acronyms, codes,
proper nouns whose semantics aren't well-captured by an embedding model.
Hybrid search runs a sparse keyword retriever (BM42, computed by FastEmbed)
in parallel with the existing dense retriever, then fuses the two ranked
lists. The retained variant uses a **weighted linear blend** with `alpha = 0.85` (dense weight), picked after sweeping RRF, DBSF, and three alpha values. Full results in the Findings section.

## What's new vs. base

| Layer | Base (`en_gen`) | exp_003 |
|---|---|---|
| Qdrant collection | one default vector slot | named `text-dense` + `text-sparse` slots |
| Indexing | dense only (`SentenceTransformersDocumentEmbedder`) | dense + `FastembedSparseDocumentEmbedder` (BM42) |
| Query encoder | `SentenceTransformersTextEmbedder` | `HybridQueryEmbedder` (one component, two outputs) |
| Retriever | `CustomQdrantRetriever` (single dense `search`) | `CustomQdrantHybridRetriever` (dense + sparse `query_points` + RRF fusion) |
| Generation | unchanged | unchanged |

The `text_embedder` component in `search_pipeline` is renamed to a custom
`HybridQueryEmbedder` so that `controller/query.py` keeps wiring 
`{"text_embedder": {"text": query}}` unchanged. Internally that one component runs both dense + sparse encoders
and emits both outputs.

## How to run

### 1. Build the dev image (adds `fastembed-haystack` dep)

```bash
make build-dev
```

### 2. Boot the stack with this experiment selected

```bash
PIPELINE_CONFIG=exp_003_hybrid_search make dev
```

(`make dev` exposes Qdrant 6333 to the host, which the migration script
needs.)

### 3. Build the hybrid collection from the existing dense-only one

```bash
QDRANT_HOST=localhost uv run python rag_eval/migrate_to_hybrid.py \
    --source-index test_col_1 \
    --target-index test_col_1_hybrid
```

Phase 1 reuses the existing dense vectors verbatim; phase 2 computes BM42
sparse vectors over each chunk's content and upserts them into the
`text-sparse` slot. No dense re-encode.

### 4. Smoke-test a query

```bash
curl -s http://localhost:31415/query \
  -H 'content-type: application/json' \
  -d '{
    "query": "What is RRF?",
    "pipeline_name": "search_pipeline",
    "institution_id": "test",
    "collection_name": "col_1_hybrid",
    "params": {"top_k": 5, "generate": false}
  }' | jq '.results.documents'
```

### 5. Run the eval

```bash
uv run python rag_eval/run_eval.py \
    --label exp_003_hybrid \
    --collection-name col_1_hybrid \
    --output rag_eval/results/exp_003_hybrid.json

uv run python rag_eval/compare.py \
    rag_eval/results/baseline.json \
    rag_eval/results/exp_003_hybrid.json
```

## Reading order

1. `components/hybrid_query_embedder.py` — single-component shim that
   produces both dense and sparse query embeddings; explains why we don't
   touch `controller/query.py`.
2. `components/hybrid_retriever.py` — extends `QdrantHybridRetriever` with
   the runtime `index` override pattern from `CustomQdrantRetriever`.
3. `pipeline_config.py` — delta from `en_gen_config.py`: sparse flag flip,
   sparse doc embedder in `embedding_pipeline`, hybrid retriever + hybrid
   query embedder in `search_pipeline`.
4. `rag_eval/migrate_to_hybrid.py` (in repo root) — two-phase migration
   that reuses existing dense vectors.

## Gotchas

- **Sparse model download**: BM42 (~50 MB) downloads on first call to
  `FastembedSparseTextEmbedder.warm_up()`. First boot of the search
  pipeline is slow.
- **`use_sparse_embeddings=True` requires named-vector schema**. The
  existing `col_1` was created with `use_sparse_embeddings=False` (default
  unnamed vector). You can't toggle this in place; you must create a new
  collection. That's what `migrate_to_hybrid.py` does.
- **RRF scores are ranks, not similarities**. The `score` returned by
  `_query_hybrid_async` is the RRF rank score (typically `1/(k+rank)`),
  not a cosine similarity. The evaluator only uses rank order, so this is
  fine for our metrics, but downstream consumers expecting absolute
  similarities would need rescaling.
- **`text_embedder` is no longer a Haystack `SentenceTransformersTextEmbedder`**.
  Anything else in the codebase that pokes at the search pipeline by
  component type (vs. by component name `text_embedder`) would need
  updating. None today.

## Files

```
experiments/exp_003_hybrid_search/
├── README.md
├── __init__.py
├── components/
│   ├── __init__.py
│   ├── hybrid_query_embedder.py
│   └── hybrid_retriever.py
└── pipeline_config.py
```

## Findings

We swept six configurations (baseline + 5 hybrid variants) on 797 queries
(509 core single-chunk + 288 summary multi-chunk) and kept only the two
retained pipelines below.

### Sweep results (only retained variants shown)

Numbers are accuracy@k except where noted; **bold** = best in the row.

| Suite / k | baseline (dense) | exp_003 RRF | exp_003 weighted α=0.85 |
|---|---:|---:|---:|
| core / k=1 | **0.2024** | 0.1532 | 0.1788 |
| core / k=3 | **0.6405** | 0.5914 | 0.6326 |
| core / k=5 | 0.7682 | 0.7308 | **0.7721** |
| core / k=5 mrr | **0.4321** | 0.3808 | 0.4209 |
| summary / k=1 | 0.3264 | 0.2847 | **0.3368** |
| summary / k=3 | **0.7812** | 0.6944 | 0.7639 |
| summary / k=5 | **0.8611** | 0.8194 | 0.8576 |
| summary / k=5 mrr | 0.5523 | 0.4972 | **0.5561** |
| summary / k=5 map | 0.4113 | 0.3549 | **0.4141** |
| summary / k=5 recall | **0.6550** | 0.5975 | **0.6550** |

Reproduce the table:

```bash
uv run python rag_eval/summarize_all.py \
    rag_eval/results/baseline.json \
    rag_eval/results/exp_003_rrf.json \
    rag_eval/results/exp_003_weighted_085.json
```

### Why RRF lost (and stays only as a comparison reference)

Reciprocal Rank Fusion combines two ranked lists by summing `1/(k + rank)` for each chunk — default k = 60. Concretely:

- A chunk at rank 1 in dense contributes `1/61 ≈ 0.0164`
- That same chunk at rank 1 in sparse too → total `0.0328`
- A chunk at rank 1 in dense but rank 100 in sparse → just `0.0164`

The critical property: **RRF uses only ranks, not scores**. A dense cosine of 0.95 and a dense cosine of 0.50 contribute identically as long as they're both rank 1. That's the source of the regression.

On this corpus, the baseline dense retriever is already strong — it lands the correct chunk in top-5 about 77% of the time on core queries and 86% on summary queries. The failures aren't "dense couldn't find it anywhere"; they're "dense found it at rank 6–15."

When BM42 overlays on top, two things happen:

- **For queries where dense was already right (the majority):** BM42 also ranks the correct chunk somewhere — sometimes higher, sometimes lower. When it ranks a lexically-overlapping but irrelevant chunk above the right one, that wrong chunk now has two mediocre rank contributions (say dense rank 8 + sparse rank 1) which can outweigh the correct chunk's single strong rank (dense rank 1 + sparse rank 30). The right answer gets demoted.

- **For queries where dense had it at rank 6–15 (the precision-gap zone):** BM42 could in theory rescue it by ranking that chunk highly. In practice, it wasn't helpful enough here to compensate for the noise it introduced in the first case.

The net trade is negative because the first case is a much larger population.

We also tried bumping Prefetch fanout from the default (= top_k) to top_k × 8 to give RRF a deeper candidate pool — less than 0.5pp difference. The problem isn't candidate availability; it's the rank-equality fusion assumption.

DBSF (Qdrant's built-in Distribution-Based Score Fusion) was tried too and performed worse than RRF on this corpus. It's been dropped from the supported fusion modes.

### Why weighted α=0.85 won the hybrid bracket

Weighted blend runs dense and sparse as independent queries, min-max
normalizes each list's scores to [0, 1], then computes
`final = 0.85 · dense_norm + 0.15 · sparse_norm` per chunk. Heavily
favoring dense respects the corpus reality (dense is the better signal
here) while still letting sparse contribute a small re-ranking nudge.

α was swept across 0.5, 0.7, 0.85:
- α=0.5 (equal weight): -3 to -6pp regression
- α=0.7 (dense-leaning): biggest single win at summary/k=5 accuracy (+0.7pp) but worst aggregate
- α=0.85 (dense-heavy): smallest aggregate regression, ties baseline on summary/k=5 recall, wins on multiple individual metrics

### Honest read on the retained pipeline

Even α=0.85 is a **mixed result vs. baseline**: it wins ~5 metric cells and loses ~6. 
It is the best **hybrid** option, not a clear net win over plain dense.


### Reproducing the full sweep

The losing variants (DBSF, weighted α=0.5, α=0.7) are no longer in the
code path. To re-run them, restore `FUSION_DBSF` in
`components/hybrid_retriever.py` and set the env vars below. Otherwise:

```bash
# Baseline
make down && make dev
uv run python rag_eval/run_eval.py --label baseline \
  --collection-name col_1 --output rag_eval/results/baseline.json

# Hybrid (locked to weighted α=0.85)
make down
PIPELINE_CONFIG=exp_003_hybrid_search make dev
QDRANT_HOST=localhost uv run python rag_eval/migrate_to_hybrid.py \
  --source-index test_col_1 --target-index test_col_1_hybrid
uv run python rag_eval/run_eval.py --label exp_003_weighted_085 \
  --collection-name col_1_hybrid \
  --output rag_eval/results/exp_003_weighted_085.json

# (optional) RRF run for the comparison table
HYBRID_FUSION_MODE=rrf docker-compose -f docker-compose.dev.yml restart haystack-api
uv run python rag_eval/run_eval.py --label exp_003_rrf \
  --collection-name col_1_hybrid \
  --output rag_eval/results/exp_003_rrf.json

# Compare
uv run python rag_eval/summarize_all.py \
  rag_eval/results/baseline.json \
  rag_eval/results/exp_003_rrf.json \
  rag_eval/results/exp_003_weighted_085.json
```
