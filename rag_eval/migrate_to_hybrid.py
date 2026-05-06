"""
Migrate a dense-only Qdrant collection to a hybrid (dense + sparse) collection
WITHOUT re-running the dense encoder.

Strategy:
1. Use `migrate_to_sparse_embeddings_support` from qdrant-haystack to recreate
   the target collection with the named-vector schema (`text-dense` slot
   populated from the source collection's default vector). This is a pure
   payload+vector copy — no dense recompute.
2. Scroll the new collection, run BM42 over each point's `payload.content`,
   and upsert the resulting sparse vector into the `text-sparse` slot.

This avoids the cost of re-embedding ~1k chunks and keeps chunk_ids stable so
the existing eval suite applies unchanged.

Usage (from inside the haystack-api container, where qdrant-server is reachable):
    docker-compose exec haystack-api \\
        python /app/rag_eval/migrate_to_hybrid.py \\
            --source-index test_col_1 \\
            --target-index test_col_1_hybrid

Or from host (only if Qdrant 6333 is exposed, e.g. `make dev`):
    QDRANT_HOST=localhost uv run python rag_eval/migrate_to_hybrid.py \\
        --source-index test_col_1 \\
        --target-index test_col_1_hybrid
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("migrate_to_hybrid")

DEFAULT_BM42_MODEL = "Qdrant/bm42-all-minilm-l6-v2-attentions"


def _get_qdrant_endpoint() -> tuple[str, int, int]:
    host = os.environ.get("QDRANT_HOST", "localhost")
    http_port = int(os.environ.get("QDRANT_HTTP_PORT", "6333"))
    grpc_port = int(os.environ.get("QDRANT_GRPC_PORT", "6334"))
    return host, http_port, grpc_port


def _phase1_dense_copy(source_index: str, target_index: str) -> None:
    """Copy dense vectors + payload from source → target via qdrant-haystack helper."""
    from haystack_integrations.document_stores.qdrant import (
        QdrantDocumentStore,
        migrate_to_sparse_embeddings_support,
    )

    host, http_port, grpc_port = _get_qdrant_endpoint()
    logger.info("phase 1: copying dense vectors %s → %s (Qdrant @ %s:%s)", source_index, target_index, host, http_port)

    old_store = QdrantDocumentStore(
        host=host,
        port=http_port,
        grpc_port=grpc_port,
        prefer_grpc=False,
        index=source_index,
        embedding_dim=768,
        similarity="cosine",
        use_sparse_embeddings=False,
        recreate_index=False,
        timeout=60,
    )
    migrate_to_sparse_embeddings_support(old_store, target_index)
    logger.info("phase 1 done")


def _phase2_add_sparse(target_index: str, sparse_model: str, batch_size: int) -> None:
    """Scroll target, compute BM42 sparse for each chunk's content, upsert into text-sparse slot."""
    # FastEmbed is required at runtime; lazy import so phase 1 can run alone if needed.
    from fastembed import SparseTextEmbedding
    from haystack_integrations.document_stores.qdrant.converters import (
        DENSE_VECTORS_NAME,
        SPARSE_VECTORS_NAME,
    )
    from qdrant_client import QdrantClient
    from qdrant_client.http import models

    host, http_port, _grpc = _get_qdrant_endpoint()
    client = QdrantClient(host=host, port=http_port, prefer_grpc=False, timeout=60)

    logger.info("phase 2: loading BM42 model %s", sparse_model)
    encoder = SparseTextEmbedding(model_name=sparse_model)

    total = client.count(collection_name=target_index, exact=True).count
    logger.info("phase 2: %s points to enrich with sparse vectors", total)

    started = time.time()
    next_offset = None
    enriched = 0

    while True:
        records, next_offset = client.scroll(
            collection_name=target_index,
            limit=batch_size,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,  # we don't need to read the vectors back
        )
        if not records:
            break

        contents: list[str] = []
        ids: list = []
        for r in records:
            payload = r.payload or {}
            content = payload.get("content") or ""
            contents.append(content)
            ids.append(r.id)

        sparse_iter = list(encoder.embed(contents))

        points: list[models.PointStruct] = []
        for pid, sparse in zip(ids, sparse_iter):
            sparse_vec = models.SparseVector(
                indices=[int(i) for i in sparse.indices.tolist()],
                values=[float(v) for v in sparse.values.tolist()],
            )
            # Upsert ONLY the sparse named slot; Qdrant preserves other named vectors on upsert
            # only when the vector dict provided is the full set. To be safe we do a SET via
            # update_vectors(), which is a partial vector update.
            points.append(
                models.PointVectors(
                    id=pid,
                    vector={SPARSE_VECTORS_NAME: sparse_vec},
                )
            )

        client.update_vectors(collection_name=target_index, points=points)

        enriched += len(records)
        elapsed = time.time() - started
        rate = enriched / elapsed if elapsed > 0 else 0
        eta = (total - enriched) / rate if rate > 0 else 0
        logger.info("  %s/%s enriched (%.1f pts/s, eta %.0fs)", enriched, total, rate, eta)

        if next_offset is None:
            break

    logger.info("phase 2 done: %s points enriched in %.1fs", enriched, time.time() - started)

    # Sanity check
    sample_id = ids[0] if ids else None
    if sample_id is not None:
        retrieved = client.retrieve(collection_name=target_index, ids=[sample_id], with_vectors=True)
        if retrieved:
            v = retrieved[0].vector
            if isinstance(v, dict):
                has_dense = DENSE_VECTORS_NAME in v
                has_sparse = SPARSE_VECTORS_NAME in v
                logger.info("sanity: point %s dense=%s sparse=%s", sample_id, has_dense, has_sparse)
            else:
                logger.warning("sanity: point %s vector is not a dict — schema mismatch?", sample_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", required=True, help="e.g. test_col_1")
    parser.add_argument("--target-index", required=True, help="e.g. test_col_1_hybrid")
    parser.add_argument("--sparse-model", default=DEFAULT_BM42_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-phase1", action="store_true", help="skip dense copy (target already created)")
    parser.add_argument("--skip-phase2", action="store_true", help="skip sparse enrichment (just copy dense)")
    args = parser.parse_args()

    if not args.skip_phase1:
        _phase1_dense_copy(args.source_index, args.target_index)
    else:
        logger.info("skipping phase 1 (dense copy)")

    if not args.skip_phase2:
        _phase2_add_sparse(args.target_index, args.sparse_model, args.batch_size)
    else:
        logger.info("skipping phase 2 (sparse enrichment)")

    logger.info("migration complete: %s", args.target_index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
