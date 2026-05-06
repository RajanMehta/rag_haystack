"""
Hybrid (dense + sparse) Qdrant retriever with two fusion strategies and
the runtime ``index`` override pattern used by ``CustomQdrantRetriever``.

Fusion modes
------------

- ``rrf`` — Qdrant builtin Reciprocal Rank Fusion (rank-only, ignores absolute
  scores). One Qdrant round-trip with two prefetch sub-queries.
- ``weighted`` — client-side weighted linear blend. Two separate Qdrant
  calls (dense-only, sparse-only), min-max normalize each list, then for
  each unique chunk compute ``alpha * dense_norm + (1 - alpha) * sparse_norm``.
  ``alpha`` is the dense weight (default 0.85 on this corpus — see findings
  in the experiment README for the sweep that picked it).

DBSF was evaluated during the sweep and lost to both RRF and weighted on
BM42 + this corpus, so it's been removed from the supported set.

Both modes explicitly set Prefetch.limit = ``top_k * PREFETCH_FANOUT``
because Qdrant's default would be ``top_k`` and would starve fusion of
candidates.

Filter handling, FilterPolicy, and response → Document conversion are
delegated to the same helpers qdrant-haystack uses internally.
"""

from typing import Any, Dict, List, Optional, Union

from haystack import Document, component
from haystack.dataclasses.sparse_embedding import SparseEmbedding
from haystack.document_stores.types import FilterPolicy
from haystack_integrations.components.retrievers.qdrant import QdrantHybridRetriever
from haystack_integrations.document_stores.qdrant.converters import (
    DENSE_VECTORS_NAME,
    SPARSE_VECTORS_NAME,
    convert_qdrant_point_to_haystack_document,
)
from haystack_integrations.document_stores.qdrant.filters import (
    convert_filters_to_qdrant,
)
from qdrant_client.http import models

# Each prefetch sub-query asks for top_k * PREFETCH_FANOUT candidates so fusion
# has enough material to actually fuse. Qdrant's default would be top_k.
PREFETCH_FANOUT = 8

# Supported fusion modes. DBSF was tried during the BM42 sweep and lost to
# both RRF and weighted blend on this corpus — removed from the live set.
FUSION_RRF = "rrf"
FUSION_WEIGHTED = "weighted"
_VALID_FUSION_MODES = {FUSION_RRF, FUSION_WEIGHTED}


def _apply_filter_policy(
    policy: FilterPolicy,
    init_filters: Optional[Union[Dict[str, Any], models.Filter]],
    runtime_filters: Optional[Union[Dict[str, Any], models.Filter]],
) -> Optional[Union[Dict[str, Any], models.Filter]]:
    if policy == FilterPolicy.MERGE and (
        isinstance(init_filters, models.Filter) or isinstance(runtime_filters, models.Filter)
    ):
        raise ValueError("FilterPolicy.MERGE is incompatible with native Qdrant filters")
    if runtime_filters is None:
        return init_filters
    if init_filters is None or policy == FilterPolicy.REPLACE:
        return runtime_filters
    merged = {**init_filters, **runtime_filters} if isinstance(init_filters, dict) else runtime_filters
    return merged


def _minmax_normalize(scores: List[float]) -> List[float]:
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    if hi - lo < 1e-12:
        # All scores identical → emit 1.0 each so they all contribute equally
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


@component
class CustomQdrantHybridRetriever(QdrantHybridRetriever):
    """
    Hybrid retriever (dense + sparse) with selectable fusion mode.

    All __init__ params are mirrored on ``self`` (without underscore prefix)
    because Haystack's ``Pipeline.to_dict()`` introspects via
    ``inspect.signature(__init__)`` and ``getattr(self, name)``.
    """

    def __init__(
        self,
        document_store,
        filters: Optional[Union[Dict[str, Any], models.Filter]] = None,
        top_k: int = 10,
        return_embedding: bool = False,
        filter_policy: Union[str, FilterPolicy] = FilterPolicy.REPLACE,
        score_threshold: Optional[float] = None,
        group_by: Optional[str] = None,
        group_size: Optional[int] = None,
        fusion_mode: str = FUSION_RRF,
        dense_weight: float = 0.7,
    ) -> None:
        # Use explicit super() form — bare super() can fail when @component
        # wraps the class because the implicit __class__ closure resolves to
        # the wrapped class, not the original.
        QdrantHybridRetriever.__init__(
            self,
            document_store=document_store,
            filters=filters,
            top_k=top_k,
            return_embedding=return_embedding,
            filter_policy=filter_policy,
            score_threshold=score_threshold,
            group_by=group_by,
            group_size=group_size,
        )
        if fusion_mode not in _VALID_FUSION_MODES:
            raise ValueError(f"fusion_mode must be one of {_VALID_FUSION_MODES}, got {fusion_mode!r}")
        if not 0.0 <= dense_weight <= 1.0:
            raise ValueError(f"dense_weight must be in [0,1], got {dense_weight}")
        self.fusion_mode = fusion_mode
        self.dense_weight = dense_weight

    def to_dict(self) -> dict:
        # Explicit super() — see __init__ comment.
        d = QdrantHybridRetriever.to_dict(self)
        d["init_parameters"]["fusion_mode"] = self.fusion_mode
        d["init_parameters"]["dense_weight"] = self.dense_weight
        return d

    async def _qdrant_fusion_query(
        self,
        client,
        query_embedding: List[float],
        query_sparse_embedding: SparseEmbedding,
        qdrant_filters: Optional[models.Filter],
        top_k: int,
        prefetch_limit: int,
        score_threshold: Optional[float],
        return_embedding: bool,
        group_by: Optional[str],
        group_size: Optional[int],
        fusion: models.Fusion,
    ) -> List[Document]:
        prefetch = [
            models.Prefetch(
                query=models.SparseVector(
                    indices=query_sparse_embedding.indices,
                    values=query_sparse_embedding.values,
                ),
                using=SPARSE_VECTORS_NAME,
                filter=qdrant_filters,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=query_embedding,
                using=DENSE_VECTORS_NAME,
                filter=qdrant_filters,
                limit=prefetch_limit,
            ),
        ]
        if group_by:
            response = await client.query_points_groups(
                collection_name=self._document_store.index,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=fusion),
                limit=top_k,
                group_by=group_by,
                group_size=group_size or 3,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=return_embedding,
            )
            points = [p for grp in response.groups for p in grp.hits]
        else:
            response = await client.query_points(
                collection_name=self._document_store.index,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=fusion),
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=return_embedding,
            )
            points = response.points
        return [convert_qdrant_point_to_haystack_document(p, use_sparse_embeddings=True) for p in points]

    async def _weighted_blend_query(
        self,
        client,
        query_embedding: List[float],
        query_sparse_embedding: SparseEmbedding,
        qdrant_filters: Optional[models.Filter],
        top_k: int,
        prefetch_limit: int,
        return_embedding: bool,
    ) -> List[Document]:
        """Two-call client-side weighted blend.

        For chunks present in only one list, the missing-side normalized
        contribution is 0. So a chunk seen only by dense at rank 1 with
        normalized score 1.0 gets blended = alpha * 1.0 + (1-alpha) * 0.
        """
        # Dense-only
        dense_resp = await client.query_points(
            collection_name=self._document_store.index,
            query=query_embedding,
            using=DENSE_VECTORS_NAME,
            query_filter=qdrant_filters,
            limit=prefetch_limit,
            with_payload=True,
            with_vectors=return_embedding,
        )
        # Sparse-only
        sparse_resp = await client.query_points(
            collection_name=self._document_store.index,
            query=models.SparseVector(
                indices=query_sparse_embedding.indices,
                values=query_sparse_embedding.values,
            ),
            using=SPARSE_VECTORS_NAME,
            query_filter=qdrant_filters,
            limit=prefetch_limit,
            with_payload=True,
            with_vectors=return_embedding,
        )

        dense_points = list(dense_resp.points)
        sparse_points = list(sparse_resp.points)

        dense_norm = _minmax_normalize([p.score for p in dense_points])
        sparse_norm = _minmax_normalize([p.score for p in sparse_points])

        alpha = self.dense_weight
        beta = 1.0 - alpha

        # Aggregate by point id; remember best ScoredPoint object so we can
        # convert it to a Document (any of the two refs is fine — payload
        # identical between calls).
        blended: Dict[Any, Dict[str, Any]] = {}
        for p, n in zip(dense_points, dense_norm):
            blended[p.id] = {"point": p, "score": alpha * n}
        for p, n in zip(sparse_points, sparse_norm):
            entry = blended.get(p.id)
            if entry is None:
                blended[p.id] = {"point": p, "score": beta * n}
            else:
                entry["score"] += beta * n

        # Sort by blended score desc, take top_k
        ranked = sorted(blended.values(), key=lambda e: e["score"], reverse=True)[:top_k]

        docs: List[Document] = []
        for entry in ranked:
            point = entry["point"]
            doc = convert_qdrant_point_to_haystack_document(point, use_sparse_embeddings=True)
            doc.score = float(entry["score"])
            docs.append(doc)
        return docs

    async def _hybrid_query(
        self,
        query_embedding: List[float],
        query_sparse_embedding: SparseEmbedding,
        qdrant_filters: Optional[models.Filter],
        top_k: int,
        score_threshold: Optional[float],
        return_embedding: bool,
        group_by: Optional[str],
        group_size: Optional[int],
    ) -> List[Document]:
        await self._document_store._initialize_async_client()
        client = self._document_store._async_client
        prefetch_limit = max(top_k * PREFETCH_FANOUT, 32)

        if self.fusion_mode == FUSION_WEIGHTED:
            if group_by:
                raise NotImplementedError("group_by is not supported with fusion_mode='weighted'")
            return await self._weighted_blend_query(
                client=client,
                query_embedding=query_embedding,
                query_sparse_embedding=query_sparse_embedding,
                qdrant_filters=qdrant_filters,
                top_k=top_k,
                prefetch_limit=prefetch_limit,
                return_embedding=return_embedding,
            )

        # Only RRF is left after the sweep. If we ever bring DBSF back, this
        # is the line to swap models.Fusion.RRF for a parameterized choice.
        return await self._qdrant_fusion_query(
            client=client,
            query_embedding=query_embedding,
            query_sparse_embedding=query_sparse_embedding,
            qdrant_filters=qdrant_filters,
            top_k=top_k,
            prefetch_limit=prefetch_limit,
            score_threshold=score_threshold,
            return_embedding=return_embedding,
            group_by=group_by,
            group_size=group_size,
            fusion=models.Fusion.RRF,
        )

    @component.output_types(documents=List[Document])
    async def run_async(
        self,
        query_embedding: List[float],
        query_sparse_embedding: SparseEmbedding,
        filters: Optional[Union[Dict[str, Any], models.Filter]] = None,
        top_k: Optional[int] = None,
        return_embedding: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        group_by: Optional[str] = None,
        group_size: Optional[int] = None,
        index: Optional[str] = None,
    ):
        original_index = self._document_store.index
        try:
            if index:
                self._document_store.index = index

            effective_filters = _apply_filter_policy(self._filter_policy, self._filters, filters)
            qdrant_filters = convert_filters_to_qdrant(effective_filters)

            docs = await self._hybrid_query(
                query_embedding=query_embedding,
                query_sparse_embedding=query_sparse_embedding,
                qdrant_filters=qdrant_filters,
                top_k=top_k or self._top_k,
                score_threshold=score_threshold or self._score_threshold,
                return_embedding=return_embedding if return_embedding is not None else self._return_embedding,
                group_by=group_by or self._group_by,
                group_size=group_size or self._group_size,
            )
            return {"documents": docs}
        finally:
            if index:
                self._document_store.index = original_index

    @component.output_types(documents=List[Document])
    def run(
        self,
        query_embedding: List[float],
        query_sparse_embedding: SparseEmbedding,
        filters: Optional[Union[Dict[str, Any], models.Filter]] = None,
        top_k: Optional[int] = None,
        return_embedding: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        group_by: Optional[str] = None,
        group_size: Optional[int] = None,
        index: Optional[str] = None,
    ):
        # Sync path: defer to parent (RRF only, no fanout, no weighted blend).
        # Search pipeline is async, so this branch is only hit by ad-hoc callers.
        original_index = self._document_store.index
        try:
            if index:
                self._document_store.index = index
            return QdrantHybridRetriever.run(
                self,
                query_embedding=query_embedding,
                query_sparse_embedding=query_sparse_embedding,
                filters=filters,
                top_k=top_k,
                return_embedding=return_embedding,
                score_threshold=score_threshold,
                group_by=group_by,
                group_size=group_size,
            )
        finally:
            if index:
                self._document_store.index = original_index
