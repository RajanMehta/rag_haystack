"""
Pipeline config for exp_003_hybrid_search.

Delta vs base (`haystack_api/pipeline/pipeline_configs/en_gen_config.py`):

1. Every QdrantDocumentStore has `use_sparse_embeddings=True` (named-vector
   schema with `text-dense` + `text-sparse` slots) so the collection accepts
   sparse vectors alongside dense.

2. `embedding_pipeline` adds a sparse document embedder
   (FastEmbed BM42) between the dense embedder and the writer. The writer
   then persists both embeddings to Qdrant.

3. `search_pipeline` swaps two components:
   - `text_embedder` is now `HybridQueryEmbedder` — one component that emits
     both dense `embedding` and `sparse_embedding` from a single `text` input.
     This avoids editing `controller/query.py` (which only addresses
     `text_embedder` by name).
   - `embedding_retriever` is now `CustomQdrantHybridRetriever`, which calls
     Qdrant's `query_points()` with two `Prefetch` sub-queries (dense + sparse)
     fused via Reciprocal Rank Fusion. Same runtime `index` override pattern
     as the base `CustomQdrantRetriever`.

4. `gen_pipeline` is identical to base.
"""

import os

from haystack_api.config import (
    OLLAMA_API_BASE,
    OLLAMA_MODEL,
    QDRANT_GRPC_PORT,
    QDRANT_HOST,
    QDRANT_HTTP_PORT,
)
from haystack_api.pipeline.pipeline_configs.pipeline_utils import get_model_path

DENSE_MODEL = "sentence-transformers/all-mpnet-base-v2"
SPARSE_MODEL = "Qdrant/bm42-all-minilm-l6-v2-attentions"


def _qdrant_store_params(index: str = "init_collection") -> dict:
    """QdrantDocumentStore init_parameters for the hybrid (dense + sparse) schema."""
    return {
        "host": QDRANT_HOST,
        "port": QDRANT_HTTP_PORT,
        "grpc_port": QDRANT_GRPC_PORT,
        "recreate_index": False,
        "embedding_dim": 768,
        "similarity": "cosine",
        "prefer_grpc": True,
        "return_embedding": False,
        "timeout": 60,
        "index": index,
        "hnsw_config": {"ef_construct": 100, "m": 16},
        "https": None,
        "api_key": None,
        "prefix": None,
        "path": None,
        "force_disable_check_same_thread": False,
        "on_disk": False,
        "use_sparse_embeddings": True,
        "sparse_idf": False,  # BM42 already incorporates IDF
        "progress_bar": True,
        "shard_number": None,
        "replication_factor": None,
        "write_consistency_factor": None,
        "on_disk_payload": None,
        "optimizers_config": None,
        "wal_config": None,
        "quantization_config": None,
        "wait_result_from_api": True,
        "metadata": {},
        "write_batch_size": 100,
        "scroll_size": 10000,
        "payload_fields_to_index": None,
    }


def _document_writer() -> dict:
    return {
        "type": "haystack.components.writers.document_writer.DocumentWriter",
        "init_parameters": {
            "document_store": {
                "type": "haystack_integrations.document_stores.qdrant.document_store.QdrantDocumentStore",
                "init_parameters": _qdrant_store_params(),
            },
            "policy": "NONE",
        },
    }


def _sparse_doc_embedder() -> dict:
    return {
        "type": "haystack_integrations.components.embedders.fastembed.fastembed_sparse_document_embedder.FastembedSparseDocumentEmbedder",
        "init_parameters": {
            "model": SPARSE_MODEL,
            "cache_dir": None,
            "threads": None,
            "batch_size": 32,
            "progress_bar": True,
            "parallel": None,
            "local_files_only": False,
            "meta_fields_to_embed": [],
            "embedding_separator": "\n",
            "model_kwargs": None,
        },
    }


pipelines = [
    {
        "name": "indexing_pipeline",
        "type": "sync",
        "configs": {
            "metadata": {},
            "max_runs_per_component": 100,
            "components": {
                "filetyperouter": {
                    "type": "haystack.components.routers.file_type_router.FileTypeRouter",
                    "init_parameters": {
                        "mime_types": [
                            "application/json",
                            "application/pdf",
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            "text/plain",
                        ],
                        "additional_mimetypes": {
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"
                        },
                    },
                },
                "jsonconverter": {
                    "type": "haystack.components.converters.json.JSONConverter",
                    "init_parameters": {
                        "jq_schema": ".[]",
                        "content_key": "content",
                        "extra_meta_fields": "*",
                        "store_full_path": False,
                    },
                },
                "pypdftodocument": {
                    "type": "haystack.components.converters.pypdf.PyPDFToDocument",
                    "init_parameters": {
                        "extraction_mode": "plain",
                        "plain_mode_orientations": [0, 90, 180, 270],
                        "plain_mode_space_width": 200.0,
                        "layout_mode_space_vertically": True,
                        "layout_mode_scale_weight": 1.25,
                        "layout_mode_strip_rotated": True,
                        "layout_mode_font_height_weight": 1.0,
                        "store_full_path": False,
                    },
                },
                "docxtodocument": {
                    "type": "haystack.components.converters.docx.DOCXToDocument",
                    "init_parameters": {"table_format": "csv", "store_full_path": False},
                },
                "textfiletodocument": {
                    "type": "haystack.components.converters.txt.TextFileToDocument",
                    "init_parameters": {"encoding": "utf-8", "store_full_path": False},
                },
                "documentjoiner": {
                    "type": "haystack.components.joiners.document_joiner.DocumentJoiner",
                    "init_parameters": {
                        "join_mode": "concatenate",
                        "weights": None,
                        "top_k": None,
                        "sort_by_score": True,
                    },
                },
                "documentcleaner": {
                    "type": "haystack.components.preprocessors.document_cleaner.DocumentCleaner",
                    "init_parameters": {
                        "remove_empty_lines": True,
                        "remove_extra_whitespaces": True,
                        "remove_repeated_substrings": False,
                        "keep_id": False,
                        "remove_substrings": None,
                        "remove_regex": None,
                        "unicode_normalization": None,
                        "ascii_only": False,
                    },
                },
                "documentsplitter": {
                    "type": "haystack.components.preprocessors.document_splitter.DocumentSplitter",
                    "init_parameters": {
                        "split_by": "word",
                        "split_length": 200,
                        "split_overlap": 0,
                        "split_threshold": 0,
                        "respect_sentence_boundary": False,
                        "language": "en",
                        "use_split_rules": True,
                        "extend_abbreviations": True,
                    },
                },
                "documentwriter": _document_writer(),
            },
            "connections": [
                {"sender": "filetyperouter.application/json", "receiver": "jsonconverter.sources"},
                {"sender": "filetyperouter.application/pdf", "receiver": "pypdftodocument.sources"},
                {
                    "sender": "filetyperouter.application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    "receiver": "docxtodocument.sources",
                },
                {"sender": "filetyperouter.text/plain", "receiver": "textfiletodocument.sources"},
                {"sender": "jsonconverter.documents", "receiver": "documentjoiner.documents"},
                {"sender": "pypdftodocument.documents", "receiver": "documentjoiner.documents"},
                {"sender": "docxtodocument.documents", "receiver": "documentjoiner.documents"},
                {"sender": "textfiletodocument.documents", "receiver": "documentjoiner.documents"},
                {"sender": "documentjoiner.documents", "receiver": "documentcleaner.documents"},
                {"sender": "documentcleaner.documents", "receiver": "documentsplitter.documents"},
                {"sender": "documentsplitter.documents", "receiver": "documentwriter.documents"},
            ],
        },
    },
    {
        "name": "document_indexing_pipeline",
        "type": "sync",
        "configs": {
            "metadata": {},
            "max_runs_per_component": 100,
            "components": {
                "documentcleaner": {
                    "type": "haystack.components.preprocessors.document_cleaner.DocumentCleaner",
                    "init_parameters": {
                        "remove_empty_lines": True,
                        "remove_extra_whitespaces": True,
                        "remove_repeated_substrings": False,
                        "keep_id": False,
                        "remove_substrings": None,
                        "remove_regex": None,
                        "unicode_normalization": None,
                        "ascii_only": False,
                    },
                },
                "documentsplitter": {
                    "type": "haystack.components.preprocessors.document_splitter.DocumentSplitter",
                    "init_parameters": {
                        "split_by": "word",
                        "split_length": 200,
                        "split_overlap": 0,
                        "split_threshold": 0,
                        "respect_sentence_boundary": False,
                        "language": "en",
                        "use_split_rules": True,
                        "extend_abbreviations": True,
                    },
                },
                "documentwriter": _document_writer(),
            },
            "connections": [
                {"sender": "documentcleaner.documents", "receiver": "documentsplitter.documents"},
                {"sender": "documentsplitter.documents", "receiver": "documentwriter.documents"},
            ],
        },
    },
    {
        "name": "embedding_pipeline",
        "type": "sync",
        "configs": {
            "metadata": {},
            "max_runs_per_component": 100,
            "components": {
                "documentembedder": {
                    "type": "haystack.components.embedders.sentence_transformers_document_embedder.SentenceTransformersDocumentEmbedder",
                    "init_parameters": {
                        "model": get_model_path(DENSE_MODEL),
                        "token": {"type": "env_var", "env_vars": ["HF_API_TOKEN", "HF_TOKEN"], "strict": False},
                        "prefix": "",
                        "suffix": "",
                        "batch_size": 32,
                        "progress_bar": True,
                        "normalize_embeddings": True,
                        "meta_fields_to_embed": [],
                        "embedding_separator": "\n",
                        "trust_remote_code": False,
                        "truncate_dim": None,
                        "model_kwargs": None,
                        "tokenizer_kwargs": None,
                        "config_kwargs": None,
                        "precision": "float32",
                        "encode_kwargs": None,
                    },
                },
                "sparse_doc_embedder": _sparse_doc_embedder(),
                "documentwriter": _document_writer(),
            },
            "connections": [
                {"sender": "documentembedder.documents", "receiver": "sparse_doc_embedder.documents"},
                {"sender": "sparse_doc_embedder.documents", "receiver": "documentwriter.documents"},
            ],
        },
    },
    {
        "name": "search_pipeline",
        "type": "async",
        "configs": {
            "metadata": {},
            "max_runs_per_component": 100,
            "components": {
                "text_embedder": {
                    "type": "experiments.exp_003_hybrid_search.components.hybrid_query_embedder.HybridQueryEmbedder",
                    "init_parameters": {
                        "dense_model": get_model_path(DENSE_MODEL),
                        "sparse_model": SPARSE_MODEL,
                        "normalize_embeddings": True,
                        "progress_bar": False,
                    },
                },
                "embedding_retriever": {
                    "type": "experiments.exp_003_hybrid_search.components.hybrid_retriever.CustomQdrantHybridRetriever",
                    "init_parameters": {
                        "document_store": {
                            "type": "haystack_integrations.document_stores.qdrant.document_store.QdrantDocumentStore",
                            "init_parameters": _qdrant_store_params(),
                        },
                        "filters": None,
                        "top_k": 10,
                        "filter_policy": "replace",
                        "return_embedding": False,
                        "score_threshold": None,
                        "group_by": None,
                        "group_size": None,
                        # Fusion mode: "rrf" | "weighted".
                        #
                        # Locked to "weighted" with dense_weight=0.85 because
                        # the BM42-on-this-corpus sweep (rrf, dbsf, weighted
                        # at alpha 0.5/0.7/0.85) found:
                        #   - rrf was a clear regression vs baseline
                        #   - dbsf was strictly worse than rrf (dropped from
                        #     supported set in hybrid_retriever.py)
                        #   - weighted alpha=0.7 won summary/k=5 accuracy by
                        #     +0.7pp but had the worst aggregate
                        #   - weighted alpha=0.85 had the best win/loss ratio
                        #     and tied baseline on summary/k=5 recall
                        #
                        # Env vars allow override for future re-tuning without
                        # editing this file.
                        "fusion_mode": os.environ.get("HYBRID_FUSION_MODE", "weighted"),
                        "dense_weight": float(os.environ.get("HYBRID_DENSE_WEIGHT", "0.85")),
                    },
                },
                "document_router": {
                    "type": "haystack_api.pipeline.custom_components.conditional_router.DocumentSerializingRouter",
                    "init_parameters": {
                        "routes": [
                            {
                                "condition": "{{ generate == true }}",
                                "output": '{{ {"documents": documents, "query": query} }}',
                                "output_name": "generation_enabled_route",
                                "output_type": "typing.Dict[str, typing.Any]",
                            },
                            {
                                "condition": "{{ generate == false }}",
                                "output": '{{ {"documents": documents, "query": query} }}',
                                "output_name": "generation_disabled_route",
                                "output_type": "typing.Dict[str, typing.Any]",
                            },
                        ],
                        "custom_filters": {},
                        "unsafe": False,
                        "validate_output_type": False,
                        "optional_variables": [],
                    },
                },
                "prompt_builder": {
                    "type": "haystack_api.pipeline.custom_components.prompt_builder.CustomPromptBuilder",
                    "init_parameters": {"template": "", "variables": None, "required_variables": None},
                },
                "local_generator": {
                    "type": "haystack_api.pipeline.custom_components.ollama_generator.CustomOllamaGenerator",
                    "init_parameters": {
                        "timeout": 120,
                        "raw": False,
                        "template": None,
                        "system_prompt": None,
                        "model": OLLAMA_MODEL,
                        "url": OLLAMA_API_BASE,
                        "keep_alive": None,
                        "generation_kwargs": {},
                        "streaming_callback": None,
                    },
                },
            },
            "connections": [
                {"sender": "text_embedder.embedding", "receiver": "embedding_retriever.query_embedding"},
                {"sender": "text_embedder.sparse_embedding", "receiver": "embedding_retriever.query_sparse_embedding"},
                {"sender": "embedding_retriever.documents", "receiver": "document_router.documents"},
                {"sender": "document_router.generation_enabled_route", "receiver": "prompt_builder.template_variables"},
                {"sender": "prompt_builder.prompt", "receiver": "local_generator.prompt"},
                {"sender": "prompt_builder.generation_kwargs", "receiver": "local_generator.generation_kwargs"},
            ],
            "connection_type_validation": False,
        },
    },
    {
        "name": "gen_pipeline",
        "type": "async",
        "configs": {
            "metadata": {},
            "max_runs_per_component": 100,
            "components": {
                "model_type_router": {
                    "type": "haystack.components.routers.conditional_router.ConditionalRouter",
                    "init_parameters": {
                        "routes": [
                            {
                                "condition": "{{ params['model_type'] == 'openai' }}",
                                "output": "{{ {'context': params['invocation_context'], 'model': params['model_name'],  'api_key': params['api_key'], 'generation_kwargs': params['generation_kwargs']} }}",
                                "output_name": "openai_route",
                                "output_type": "typing.Dict[str, typing.Any]",
                            },
                            {
                                "condition": "{{ params['model_type'] == 'local' }}",
                                "output": "{{ {'context': params['invocation_context'], 'model': params['model_name'], 'api_key': params['api_key'], 'generation_kwargs': params['generation_kwargs']} }}",
                                "output_name": "local_model_route",
                                "output_type": "typing.Dict[str, typing.Any]",
                            },
                        ],
                        "custom_filters": {},
                        "unsafe": False,
                        "validate_output_type": False,
                        "optional_variables": [],
                    },
                },
                "prompt_builder_openai": {
                    "type": "haystack_api.pipeline.custom_components.prompt_builder.CustomPromptBuilder",
                    "init_parameters": {"template": "", "variables": None, "required_variables": None},
                },
                "prompt_builder_local": {
                    "type": "haystack_api.pipeline.custom_components.prompt_builder.CustomPromptBuilder",
                    "init_parameters": {"template": "", "variables": None, "required_variables": None},
                },
                "openai_generator": {
                    "type": "haystack_api.pipeline.custom_components.openai_generator.CustomOpenAIGenerator",
                    "init_parameters": {
                        "model": "test",
                        "streaming_callback": None,
                        "api_base_url": None,
                        "organization": None,
                        "generation_kwargs": {},
                        "system_prompt": None,
                        "api_key": {"type": "env_var", "env_vars": ["OPENAI_API_KEY"], "strict": False},
                    },
                },
                "local_generator": {
                    "type": "haystack_api.pipeline.custom_components.ollama_generator.CustomOllamaGenerator",
                    "init_parameters": {
                        "timeout": 120,
                        "raw": False,
                        "template": None,
                        "system_prompt": None,
                        "model": OLLAMA_MODEL,
                        "url": OLLAMA_API_BASE,
                        "keep_alive": None,
                        "generation_kwargs": {},
                        "streaming_callback": None,
                    },
                },
            },
            "connections": [
                {"sender": "model_type_router.openai_route", "receiver": "prompt_builder_openai.template_variables"},
                {
                    "sender": "model_type_router.local_model_route",
                    "receiver": "prompt_builder_local.template_variables",
                },
                {"sender": "prompt_builder_openai.prompt", "receiver": "openai_generator.prompt"},
                {"sender": "prompt_builder_openai.generation_kwargs", "receiver": "openai_generator.generation_kwargs"},
                {"sender": "prompt_builder_local.prompt", "receiver": "local_generator.prompt"},
                {"sender": "prompt_builder_local.generation_kwargs", "receiver": "local_generator.generation_kwargs"},
            ],
            "connection_type_validation": False,
        },
    },
]
