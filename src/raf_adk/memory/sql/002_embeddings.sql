-- Applied only when EMBEDDING_MODEL is set. Memories are the rows with vectors.
-- Documents stay on full-text search. Exact nearest neighbor, no HNSW index yet.
CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE raf_adk.memories
    ADD COLUMN IF NOT EXISTS embedding vector;
