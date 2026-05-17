"""
Migrate a dense-only Qdrant collection to a TurboQuant 4-bit quantized variant
WITHOUT re-running the dense encoder.

Strategy:
1. Create the target collection with the same vector geometry (768-dim cosine)
   but with `on_disk=True` and TurboQuant 4-bit quantization (`always_ram=True`,
   so the quantized shortlist stays in RAM while the float32 originals live
   on disk).
2. Scroll the source collection with `with_vectors=True`, batch-upsert into
   the target. Point IDs and payloads are preserved verbatim — `chunk_id`
   stays stable, so the existing eval suite applies unchanged.

This avoids re-embedding ~1k chunks.

Usage (from inside the haystack-api container, where qdrant-server is reachable):
    docker-compose exec haystack-api \\
        python /app/rag_eval/migrate_to_quantized.py \\
            --source-index test_col_1 \\
            --target-index test_col_1_q4

Or from host (only if Qdrant 6333 is exposed, e.g. `make dev`):
    QDRANT_HOST=localhost uv run python rag_eval/migrate_to_quantized.py \\
        --source-index test_col_1 \\
        --target-index test_col_1_q4
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("migrate_to_quantized")

EMBEDDING_DIM = 768


def _get_qdrant_endpoint() -> tuple[str, int, int]:
    host = os.environ.get("QDRANT_HOST", "localhost")
    http_port = int(os.environ.get("QDRANT_HTTP_PORT", "6333"))
    grpc_port = int(os.environ.get("QDRANT_GRPC_PORT", "6334"))
    return host, http_port, grpc_port


def _create_target_collection(client, target_index: str, recreate: bool) -> None:
    """Create target with TurboQuant 4-bit + on-disk originals."""
    from qdrant_client.http import models

    if recreate:
        client.delete_collection(collection_name=target_index)

    quantization = models.TurboQuantization(
        turbo=models.TurboQuantQuantizationConfig(
            bits=models.TurboQuantBitSize.BITS4,
            always_ram=True,
        )
    )

    client.create_collection(
        collection_name=target_index,
        vectors_config=models.VectorParams(
            size=EMBEDDING_DIM,
            distance=models.Distance.COSINE,
            on_disk=True,
        ),
        quantization_config=quantization,
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
    )
    logger.info("created target %s (TurboQuant bits4 always_ram=True, on_disk=True)", target_index)


def _copy_points(client, source_index: str, target_index: str, batch_size: int) -> int:
    """Scroll source with vectors, batch-upsert to target."""
    from qdrant_client.http import models

    total = client.count(collection_name=source_index, exact=True).count
    logger.info("copying %s points: %s -> %s", total, source_index, target_index)

    started = time.time()
    next_offset = None
    copied = 0

    while True:
        records, next_offset = client.scroll(
            collection_name=source_index,
            limit=batch_size,
            offset=next_offset,
            with_payload=True,
            with_vectors=True,
        )
        if not records:
            break

        points: list[models.PointStruct] = []
        for r in records:
            vector = r.vector
            if isinstance(vector, dict):
                # Source collection uses named vectors — extract the single dense slot.
                if len(vector) != 1:
                    raise RuntimeError(
                        f"source point {r.id} has multiple named vectors ({list(vector.keys())}); "
                        "this migration assumes a dense-only source collection"
                    )
                vector = next(iter(vector.values()))
            points.append(models.PointStruct(id=r.id, vector=vector, payload=r.payload or {}))

        client.upsert(collection_name=target_index, points=points, wait=True)
        copied += len(records)
        elapsed = time.time() - started
        rate = copied / elapsed if elapsed > 0 else 0
        eta = (total - copied) / rate if rate > 0 else 0
        logger.info("  %s/%s copied (%.1f pts/s, eta %.0fs)", copied, total, rate, eta)

        if next_offset is None:
            break

    logger.info("copy done: %s points in %.1fs", copied, time.time() - started)
    return copied


def _sanity_check(client, source_index: str, target_index: str) -> None:
    src = client.count(collection_name=source_index, exact=True).count
    dst = client.count(collection_name=target_index, exact=True).count
    if src != dst:
        raise RuntimeError(f"point count mismatch: source={src} target={dst}")
    logger.info("sanity: counts match (%s)", src)

    info = client.get_collection(collection_name=target_index)
    logger.info(
        "sanity: target config -> vectors=%s, quantization=%s",
        getattr(info.config.params, "vectors", None),
        getattr(info.config, "quantization_config", None),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", required=True, help="e.g. test_col_1")
    parser.add_argument("--target-index", required=True, help="e.g. test_col_1_q4")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="delete target before creating (default: fail if target exists)",
    )
    args = parser.parse_args()

    from qdrant_client import QdrantClient

    host, http_port, _grpc = _get_qdrant_endpoint()
    logger.info("connecting to Qdrant @ %s:%s", host, http_port)
    client = QdrantClient(host=host, port=http_port, prefer_grpc=False, timeout=60)

    _create_target_collection(client, args.target_index, args.recreate)
    _copy_points(client, args.source_index, args.target_index, args.batch_size)
    _sanity_check(client, args.source_index, args.target_index)

    logger.info("migration complete: %s", args.target_index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
