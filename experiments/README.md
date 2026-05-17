# Experiments

Each experiment is a self-contained folder built on top of the base `haystack_api/` service. Bring one up with `PIPELINE_CONFIG=exp_NNN_<slug> make up`.

## Index

| # | Name | Idea |
|---|------|------|
| 001 | [Smart Document Splitter](exp_001_smart_document_splitter/README.md) | Strategy-pluggable chunking (markdown-header / recursive / simple) selectable per request instead of hardcoded at pipeline-build time |
| 002 | [GLiNER Metadata extraction](exp_002_gliner_biomedical_metadata/README.md) | Extract biomedical entities at index-time and at query-time using GLiNER2; query entities become Qdrant filters that narrow the search space before vector retrieval |
| 003 | [Hybrid Dense + Sparse Search (RRF)](exp_003_hybrid_search/README.md) | Index BM42 sparse vectors alongside dense and fuse the two ranked lists at query time with Reciprocal Rank Fusion; targets recall on rare keywords / acronyms that dense alone misses |
| 004 | [TurboQuant 4-bit Quantization](exp_004_quantization/README.md) | Compress dense vectors to 4-bit TurboQuant with float32 originals on disk (Qdrant 1.18); rescore at query time with `oversampling=2.0`. Measures RAM + latency win vs. baseline recall |
