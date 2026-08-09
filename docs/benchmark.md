# HNSW Benchmark

Ran against **227** embedded chunks in `weather_embeddings`, 5 timed run(s) per query after 1 discarded warmup run, `top_k=5`.

| Phase | p50 (ms) | p95 (ms) | mean (ms) |
|---|---|---|---|
| Exact (no index, seq scan) | 0.59 | 1.69 | 0.79 |
| HNSW (indexed) | 0.57 | 0.63 | 0.58 |

**Speedup (mean, baseline / indexed):** 1.37x

## Recall

**Recall@5 (chunk-level):** 1.000 — headline number. Compares the weather_embeddings row ids (`e.id`) the HNSW-indexed query returned against the ones the exact scan returned. This is what the index actually did: it operates on chunk vectors, not documents.

**Recall@5 (document-level):** 0.800 — compares document ids instead of chunk ids. A hit still counts if the index returned a *different* chunk belonging to the same document the exact scan would have returned. This is the more forgiving, user-facing relevance measure.

On this run, document-level recall reads **lower** than chunk-level: several of a query's own top-k chunks came from the same document, so the document-level ground-truth and indexed sets are smaller than top_k, which caps their possible overlap regardless of how good the underlying chunk match was. That is a property of this corpus's chunk-per-document density, not a defect.

**Duplicate chunk_text rate:** 8.8% of rows in `weather_embeddings` share their exact chunk_text with at least one other row (`count(*)` vs. `count(DISTINCT chunk_text)`). NWS commonly reissues identical advisory text across zones, producing near-identical vectors for different documents — one of the two mechanisms above that can pull chunk-level and document-level recall apart. The other is chunk density per document (see above); both are read together, not in isolation.

## Queries

1. flash flood risk this weekend near rivers and low-lying areas
2. coastal wind advisory for small craft and beach conditions
3. overnight snow accumulation and reduced visibility on roads
4. severe thunderstorm with large hail and damaging wind gusts
5. heat advisory with dangerously high temperatures and humidity
6. freezing rain making bridges and overpasses icy
7. tornado warning with rotation detected on radar
8. dense fog advisory reducing visibility on highways
9. high surf and dangerous rip currents along the coastline
10. winter storm warning with heavy snow and blowing wind
11. red flag warning for wildfire risk and low humidity
12. extended multi-day forecast outlook with a warming trend

## Notes

- HNSW is an approximate nearest-neighbor index. Recall below 1.0 is expected and correct, not a defect — it trades a small amount of accuracy for large latency and index-build wins. Recall is tunable at query time with `SET hnsw.ef_search = <value>` (default 40); raising it trades latency for recall.
- On a small corpus, Postgres's planner may legitimately pick a sequential scan even with the index present, because a seq scan can beat an index scan below some row count. A small or negative speedup here is a real result of that decision, not a bug — read it alongside the row count above.
- This benchmark drops and rebuilds the index. Do not run it against a shared or production Lakebase instance without confirming first; the index is always restored, but concurrent searches fall back to a sequential scan while it is missing.
- The index is always rebuilt in a `finally` block, on both normal exit and exceptions (verified, including on a simulated crash mid-run). That block cannot run if the process is killed outright — SIGKILL, an out-of-memory kill, or a container eviction all skip `finally`. If that happens, check `select indexname from pg_indexes where tablename='weather_embeddings'` and, if the HNSW index is missing, rerun this script or `sql/03_hnsw_benchmark.sql` to rebuild it by hand.
- A single process only ever runs one benchmark at a time (a module-level lock serializes concurrent calls); running the CLI and the API's benchmark endpoint at the same time, in two separate processes, against the same database is not protected by that lock and can corrupt the measurement — don't do both at once.
