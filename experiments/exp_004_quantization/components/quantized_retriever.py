"""
Retriever that injects Qdrant `search_params.quantization` (rescore + oversampling)
into every query. Used by the exp_004 quantized search pipeline so that quantized
top-N is re-scored with original float32 vectors before being returned.

Inherits the runtime `index` override from `CustomQdrantRetriever`. The injection
itself is done by wrapping `self._document_store._client.query_points(_groups)`
for the duration of the call — qdrant-haystack's `_query_by_embedding` does not
expose `search_params`, so we patch one layer below.

Implementation notes:
  * Bare `super()` breaks under `@component` (the implicit `__class__` closure
    resolves to the wrapped class), so all parent-method calls use the explicit
    `CustomQdrantRetriever.method(self, ...)` form — same pattern as
    `experiments/exp_003_hybrid_search/components/hybrid_retriever.py`.
  * `rescore` / `oversampling` are mirrored on `self` (no underscore prefix)
    because Haystack's `Pipeline.to_dict()` introspects via
    `inspect.signature(__init__)` and `getattr(self, name)`.
"""

from typing import Any, Dict, List, Optional, Union

from haystack import Document, component
from haystack.document_stores.types import FilterPolicy
from qdrant_client.http import models

from haystack_api.pipeline.custom_components.qdrant_retriever import (
    CustomQdrantRetriever,
)


def _build_search_params(rescore: bool, oversampling: float) -> models.SearchParams:
    return models.SearchParams(
        quantization=models.QuantizationSearchParams(
            ignore=False,
            rescore=rescore,
            oversampling=oversampling,
        ),
    )


@component
class CustomQuantizedRetriever(CustomQdrantRetriever):
    """Dense Qdrant retriever that forces rescore + oversampling on every query."""

    def __init__(
        self,
        document_store,
        filters: Optional[Union[Dict[str, Any], models.Filter]] = None,
        top_k: int = 10,
        scale_score: bool = False,
        return_embedding: bool = False,
        filter_policy: Union[str, FilterPolicy] = FilterPolicy.REPLACE,
        score_threshold: Optional[float] = None,
        group_by: Optional[str] = None,
        group_size: Optional[int] = None,
        rescore: bool = True,
        oversampling: float = 2.0,
    ) -> None:
        # Explicit parent init — bare super() can fail under @component.
        CustomQdrantRetriever.__init__(
            self,
            document_store=document_store,
            filters=filters,
            top_k=top_k,
            scale_score=scale_score,
            return_embedding=return_embedding,
            filter_policy=filter_policy,
            score_threshold=score_threshold,
            group_by=group_by,
            group_size=group_size,
        )
        self.rescore = rescore
        self.oversampling = oversampling

    def to_dict(self) -> Dict[str, Any]:
        d = CustomQdrantRetriever.to_dict(self)
        d["init_parameters"]["rescore"] = self.rescore
        d["init_parameters"]["oversampling"] = self.oversampling
        return d

    def _patch_client(self):
        """Wrap sync qdrant client's query_points/_groups to inject search_params. Returns restore fn."""
        store = self._document_store
        store._initialize_client()
        client = store._client

        search_params = _build_search_params(self.rescore, self.oversampling)
        original_qp = client.query_points
        original_qpg = client.query_points_groups

        def wrapped_qp(*args: Any, **kwargs: Any):
            kwargs.setdefault("search_params", search_params)
            return original_qp(*args, **kwargs)

        def wrapped_qpg(*args: Any, **kwargs: Any):
            kwargs.setdefault("search_params", search_params)
            return original_qpg(*args, **kwargs)

        client.query_points = wrapped_qp
        client.query_points_groups = wrapped_qpg

        def restore() -> None:
            client.query_points = original_qp
            client.query_points_groups = original_qpg

        return restore

    async def _patch_async_client(self):
        store = self._document_store
        await store._initialize_async_client()
        async_client = store._async_client
        if async_client is None:
            return lambda: None

        search_params = _build_search_params(self.rescore, self.oversampling)
        original_qp = async_client.query_points
        original_qpg = async_client.query_points_groups

        async def wrapped_qp(*args: Any, **kwargs: Any):
            kwargs.setdefault("search_params", search_params)
            return await original_qp(*args, **kwargs)

        async def wrapped_qpg(*args: Any, **kwargs: Any):
            kwargs.setdefault("search_params", search_params)
            return await original_qpg(*args, **kwargs)

        async_client.query_points = wrapped_qp
        async_client.query_points_groups = wrapped_qpg

        def restore() -> None:
            async_client.query_points = original_qp
            async_client.query_points_groups = original_qpg

        return restore

    @component.output_types(documents=List[Document])
    def run(
        self,
        query_embedding: List[float],
        filters: Optional[Union[Dict[str, Any], models.Filter]] = None,
        top_k: Optional[int] = None,
        scale_score: Optional[bool] = None,
        return_embedding: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        group_by: Optional[str] = None,
        group_size: Optional[int] = None,
        index: Optional[str] = None,
    ):
        restore = self._patch_client()
        try:
            return CustomQdrantRetriever.run(
                self,
                query_embedding=query_embedding,
                filters=filters,
                top_k=top_k,
                scale_score=scale_score,
                return_embedding=return_embedding,
                score_threshold=score_threshold,
                group_by=group_by,
                group_size=group_size,
                index=index,
            )
        finally:
            restore()

    @component.output_types(documents=List[Document])
    async def run_async(
        self,
        query_embedding: List[float],
        filters: Optional[Union[Dict[str, Any], models.Filter]] = None,
        top_k: Optional[int] = None,
        scale_score: Optional[bool] = None,
        return_embedding: Optional[bool] = None,
        score_threshold: Optional[float] = None,
        group_by: Optional[str] = None,
        group_size: Optional[int] = None,
        index: Optional[str] = None,
    ):
        restore = await self._patch_async_client()
        try:
            return await CustomQdrantRetriever.run_async(
                self,
                query_embedding=query_embedding,
                filters=filters,
                top_k=top_k,
                scale_score=scale_score,
                return_embedding=return_embedding,
                score_threshold=score_threshold,
                group_by=group_by,
                group_size=group_size,
                index=index,
            )
        finally:
            restore()
