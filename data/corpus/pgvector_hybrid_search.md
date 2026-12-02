# PostgreSQL & pgvector Hybrid Search Tuning

## Indexing Strategy
Hybrid search combines PostgreSQL `tsvector` full-text search backed by a GIN index with 384-dimensional dense embeddings stored in a `pgvector` HNSW index (`vector_cosine_ops`). For corpora under 500,000 chunks, recommended HNSW build parameters are `m = 16` and `ef_construction = 64`, paired with a query-time `hnsw.ef_search = 40`.

## Reciprocal Rank Fusion Formula
Candidate lists from keyword BM25 (top 40) and vector cosine search (top 40) are merged using Reciprocal Rank Fusion with constant `k = 60`: `rrf_score(d) = 1 / (60 + rank_bm25) + 1 / (60 + rank_vector)`. Using `k = 60` prevents a single high-rank lexical outlier from overpowering a chunk that ranks strongly across both retrieval signals.

## Memory & Vacuum Maintenance
Set `shared_buffers` to 128 MB on constrained 16 GB developer laptops and 25% of host RAM on dedicated database servers. Run `ANALYZE embeddings` after bulk ingestion batches exceeding 10,000 rows so the query planner selects the HNSW index reliably.
