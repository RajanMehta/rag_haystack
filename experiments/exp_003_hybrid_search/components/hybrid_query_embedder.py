"""
Hybrid query embedder — single component that takes one `text` input and
emits BOTH a dense embedding and a sparse embedding.

Why this exists: `haystack_api/controller/query.py` wires a single `text_embedder`
component for the query; we cannot edit that file (base must not import from
experiments). By packing dense + sparse encoding into one component named
`text_embedder`, the existing controller hands us the query text once and the
rest of the search pipeline reads `text_embedder.embedding` and
`text_embedder.sparse_embedding`.

Inputs:
    text: str
Outputs:
    embedding: List[float]
    sparse_embedding: SparseEmbedding
"""

from typing import Any

from haystack import component
from haystack.components.embedders.sentence_transformers_text_embedder import (
    SentenceTransformersTextEmbedder,
)
from haystack.dataclasses.sparse_embedding import SparseEmbedding
from haystack_integrations.components.embedders.fastembed import (
    FastembedSparseTextEmbedder,
)


@component
class HybridQueryEmbedder:
    """Co-located dense + sparse text embedder.

    Note: every __init__ parameter is mirrored on `self` (without underscore
    prefix) because Haystack's `Pipeline.to_dict()` introspects the component
    by walking `inspect.signature(__init__)` and reading `getattr(self, name)`.
    """

    def __init__(
        self,
        dense_model: str,
        sparse_model: str = "Qdrant/bm42-all-minilm-l6-v2-attentions",
        normalize_embeddings: bool = True,
        progress_bar: bool = False,
        token: Any | None = None,
    ) -> None:
        # Stash init params as plain attributes for Haystack's serializer.
        self.dense_model = dense_model
        self.sparse_model = sparse_model
        self.normalize_embeddings = normalize_embeddings
        self.progress_bar = progress_bar
        self.token = token

        self._dense = SentenceTransformersTextEmbedder(
            model=dense_model,
            normalize_embeddings=normalize_embeddings,
            progress_bar=progress_bar,
            token=token,
        )
        self._sparse = FastembedSparseTextEmbedder(
            model=sparse_model,
            progress_bar=progress_bar,
        )

    def warm_up(self) -> None:
        self._dense.warm_up()
        self._sparse.warm_up()

    @component.output_types(embedding=list[float], sparse_embedding=SparseEmbedding)
    def run(self, text: str) -> dict[str, Any]:
        dense_out = self._dense.run(text=text)
        sparse_out = self._sparse.run(text=text)
        return {
            "embedding": dense_out["embedding"],
            "sparse_embedding": sparse_out["sparse_embedding"],
        }
