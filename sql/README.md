# SQL setup files for Lakebase

The app creates and maintains this schema itself: on startup, `app.py`'s
lifespan calls `lakebase.ensure_schema()` when `AUTO_CREATE_TABLES=true`
(the default), running the exact same `CREATE TABLE IF NOT EXISTS` /
`CREATE INDEX IF NOT EXISTS` statements as the files here. `ensure_schema()`
is idempotent - safe to call on every startup.

These files exist for the cases where you want to run setup manually
instead: a first look at the schema before running anything, a Lakebase
instance where `AUTO_CREATE_TABLES` is turned off, or debugging a schema
that ended up in an unexpected state.

## Setup order

### 1. Run `01_setup_weather_documents.sql`

Creates `weather_documents`, the raw-document table (one row per alert,
forecast period, or area forecast discussion) plus its lookup indexes.

### 2. Run `02_setup_weather_embeddings.sql`

Creates `weather_embeddings` (one row per chunk of a document's
`narrative_text`) and the HNSW index used for cosine similarity search.

**Replace `{{EMBEDDING_DIM}}`** with your embedding model's output
dimension before running:

* `sentence-transformers/all-MiniLM-L6-v2` (default): 384
* `sentence-transformers/all-MiniLM-L12-v2`: 384
* `BAAI/bge-small-en-v1.5`: 384
* `sentence-transformers/all-mpnet-base-v2`: 768
* `BAAI/bge-base-en-v1.5`: 768
* `BAAI/bge-large-en-v1.5`: 1024

This must match `settings.embedding_dim`, which is derived from
`EMBEDDING_MODEL`. A mismatch fails every insert into `weather_embeddings`
with a vector-dimension error.

### 3. (Optional) `03_hnsw_benchmark.sql`

Reference queries for comparing an HNSW-indexed search against an exact
sequential scan. `scripts/benchmark_index.py` automates this end to end
(twelve sample queries, p50/p95/mean latency, recall@k) and is what
`POST /weather/benchmark` calls; use this file if you want to run the same
comparison by hand in a SQL client. It drops and rebuilds the HNSW index -
do not run it against a shared or production database without confirming
that a brief sequential-scan fallback is acceptable.

## Why psycopg2 instead of Spark JDBC

The reference `ticker_news` pipeline writes embeddings via Spark JDBC,
which cannot execute arbitrary DDL, cannot write pgvector's `VECTOR` type
directly, and cannot use `ON CONFLICT` - so that pipeline needs a manual
post-processing cast step (see the reference repo's `sql/04_cast_arrays_to_vectors.sql`).

This project writes through `psycopg2` end to end instead (`lakebase.py`,
`weather_client.upsert_documents`, `ingest_weather_embeddings.run_embedding_pass`),
per INSTRUCTIONS.md Part 2. That means:

* Proper `VECTOR(N)` columns, cast inline with `%s::vector` - no post-processing step.
* `ON CONFLICT ... DO UPDATE` upserts, so re-running sync or embedding never duplicates rows.
* Idempotent, incremental embedding: an anti-join finds documents with no
  chunks yet, and a `content_hash` comparison finds documents whose text
  changed and need re-embedding.

The tradeoff: no Spark parallelism for the write path. That's fine here -
the embedding model itself is GIL-bound and already batches internally, so
threading the write path would not help. Table names are read from
`settings.py` and validated against `^[A-Za-z_][A-Za-z0-9_]*$` before being
interpolated into DDL/DML, since psycopg2 cannot parameterize identifiers -
never interpolate a raw table name from user input.
