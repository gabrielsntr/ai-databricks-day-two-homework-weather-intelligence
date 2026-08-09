-- Manual reference for the HNSW benchmark that scripts/benchmark_index.py
-- automates (stretch goal 5, POST /weather/benchmark). Run these by hand if
-- you want to inspect the exact-vs-indexed tradeoff outside the script.
--
-- WARNING: this drops and rebuilds idx_weather_embeddings_hnsw. Do not run
-- against a shared/production Lakebase instance without confirming first -
-- concurrent searches will fall back to a sequential scan while the index
-- is missing. Step 2 always recreates the index, so the file is safe to
-- run end to end - but if step 1 is interrupted before step 2 runs, the
-- index will stay dropped until you rerun the CREATE INDEX below by hand.
--
-- Run the whole file in one shot, e.g.:
--   psql "$LAKEBASE_URL" -f sql/03_hnsw_benchmark.sql

-- 0. A stand-in 384-dim query vector so this file runs without editing.
-- vector(384) requires an exact dimension match, so a short literal like
-- '[0,0,0]'::vector fails with "different vector dimensions 384 and 3".
-- array_fill builds a real all-zero vector of the right size; swap this
-- for a real query embedding (e.g. `SELECT embedding FROM
-- weather_embeddings LIMIT 1`) if you want a realistic similarity score
-- instead of an all-zero one.

-- 1. Baseline: drop the index and force a sequential (exact) scan.
-- SET LOCAL only takes effect inside a transaction block, hence BEGIN/COMMIT
-- - outside one it silently no-ops with a warning. enable_seqscan already
-- defaults to on, so setting it doesn't force anything; enable_indexscan =
-- off is what actually rules out an index scan. In this case dropping the
-- HNSW index already leaves no index to satisfy the ORDER BY, so the
-- planner has to use Seq Scan + Sort either way - the setting below just
-- makes that intent explicit and keeps the query honest if another
-- vector index gets added later.
BEGIN;
DROP INDEX IF EXISTS idx_weather_embeddings_hnsw;
SET LOCAL enable_indexscan = off;

EXPLAIN ANALYZE
SELECT d.id AS document_id, e.chunk_index,
       1 - (e.embedding <=> array_fill(0, ARRAY[384])::vector) AS similarity
FROM weather_embeddings e
JOIN weather_documents d ON d.id = e.document_id
ORDER BY e.embedding <=> array_fill(0, ARRAY[384])::vector
LIMIT 5;
-- Note the planner uses Seq Scan + Sort, and the execution time.
COMMIT;

-- 2. Rebuild the HNSW index and re-run the same query.
CREATE INDEX IF NOT EXISTS idx_weather_embeddings_hnsw
    ON weather_embeddings USING hnsw (embedding vector_cosine_ops);
ANALYZE weather_embeddings;

EXPLAIN ANALYZE
SELECT d.id AS document_id, e.chunk_index,
       1 - (e.embedding <=> array_fill(0, ARRAY[384])::vector) AS similarity
FROM weather_embeddings e
JOIN weather_documents d ON d.id = e.document_id
ORDER BY e.embedding <=> array_fill(0, ARRAY[384])::vector
LIMIT 5;
-- The planner should now use an Index Scan on idx_weather_embeddings_hnsw
-- and the execution time should drop noticeably once the table has enough
-- rows for the sequential scan to be expensive.

-- 3. Tuning knob: HNSW is an approximate index. If recall matters more than
-- latency for your workload, raise ef_search (default 40) at query time:
BEGIN;
SET LOCAL hnsw.ef_search = 100;

EXPLAIN ANALYZE
SELECT d.id AS document_id, e.chunk_index,
       1 - (e.embedding <=> array_fill(0, ARRAY[384])::vector) AS similarity
FROM weather_embeddings e
JOIN weather_documents d ON d.id = e.document_id
ORDER BY e.embedding <=> array_fill(0, ARRAY[384])::vector
LIMIT 5;
COMMIT;

-- scripts/benchmark_index.py runs this same drop/rebuild/compare cycle for
-- twelve bundled sample queries, reports p50/p95/mean latency and recall@k,
-- and always restores the index in a `finally` block even if it fails
-- partway through.
