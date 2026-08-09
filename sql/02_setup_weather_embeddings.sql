-- Setup script for weather_embeddings table
-- Run this manually in your Lakebase Postgres database before running the
-- ingestion pipeline. Requires 01_setup_weather_documents.sql to have run
-- first (this table has a foreign key to weather_documents).
-- Replace {{EMBEDDING_DIM}} with your model's dimension (e.g., 384 for all-MiniLM-L6-v2).

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the embeddings table
-- IMPORTANT: Replace {{EMBEDDING_DIM}} below with the correct dimension for your model:
--   - sentence-transformers/all-MiniLM-L6-v2:  384  (default for this project)
--   - sentence-transformers/all-MiniLM-L12-v2: 384
--   - BAAI/bge-small-en-v1.5:                  384
--   - sentence-transformers/all-mpnet-base-v2: 768
--   - BAAI/bge-base-en-v1.5:                   768
--   - BAAI/bge-large-en-v1.5:                  1024
CREATE TABLE IF NOT EXISTS weather_embeddings (
    id           TEXT PRIMARY KEY,             -- f"{document_id}::{chunk_index}"
    document_id  TEXT NOT NULL REFERENCES weather_documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    chunk_text   TEXT NOT NULL,
    content_hash TEXT NOT NULL,                 -- sha256 of the parent document's narrative_text
    embedding    VECTOR({{EMBEDDING_DIM}}) NOT NULL,
    model_name   TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

-- Create HNSW index for fast cosine similarity search
CREATE INDEX IF NOT EXISTS idx_weather_embeddings_hnsw
ON weather_embeddings
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_weather_embeddings_document_id
ON weather_embeddings (document_id);

-- Verify the table was created
SELECT
    table_name,
    column_name,
    data_type,
    udt_name
FROM information_schema.columns
WHERE table_name = 'weather_embeddings'
ORDER BY ordinal_position;
