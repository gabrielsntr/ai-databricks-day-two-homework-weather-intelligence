# Weather Intelligence

This service harvests free-text weather products from the National Weather
Service, embeds them into Postgres/pgvector, and serves semantic search over
them through a REST API. It is the weather-domain twin of the reference
`ticker_news` pipeline: same database (Lakebase), same embedding model, same
distance operator, different source.

## Deviations from the assignment

**This service is built on FastAPI, not Flask.** INSTRUCTIONS.md names Flask
twice: in the Learning Objectives ("Implement a cosine-similarity retrieval
endpoint in Flask") and in Part 3 ("Add a new endpoint to app.py"). We used
FastAPI instead. This was a deliberate requirement from the project owner,
not an oversight, and it's recorded as an approved deviation in
`tasks/weather-intelligence-spec.md` section 0. It changes the framework, not
the contract: every endpoint path, request body, and response shape
INSTRUCTIONS.md specifies exists exactly as written, including
`POST /weather/sync` and `POST /weather/search` with their documented request
and response fields. A client written against the assignment's spec works
against this service without modification.

**The endpoints live in `routers/weather.py`, not `app.py`.** INSTRUCTIONS.md
says to add the new endpoint to `app.py`. In this codebase, `app.py` is the
FastAPI application shell: it builds the `FastAPI` instance, wires up
startup/shutdown, mounts static files and templates, installs the error
handlers, and then does `app.include_router(weather.router)`. The actual
`/weather/*` handlers are in `routers/weather.py`. This is ordinary FastAPI
router composition, not routes gone missing; if you open `app.py` looking for
`/weather/search`, you won't find it there.

**Out-of-range `top_k` is rejected, not clamped.** INSTRUCTIONS.md's edge
case list says "top_k bounds (clamp to e.g. 1-20)." We reject instead:
`SearchRequest.top_k` in `schemas.py` is a pydantic field with `ge=1, le=20`,
so a request for `top_k=999` fails validation with a 422 rather than quietly
returning 20 results. The reasoning: a caller who asks for 999 and gets back
a normal-looking response with 20 items has no signal anything was off; they
might reasonably conclude the corpus only had 20 matches. A 422 tells them
immediately that the value itself was the problem.

**The search SQL's `<=>` operator is corrected from the assignment text.**
INSTRUCTIONS.md's own SQL snippet for `/weather/search` is missing the `<=>`
cosine distance operator; it renders as `1 - (e.embedding %s::vector)`, which
is not valid SQL. The rest of that same document's prose names `<=>`
correctly elsewhere, so this looks like an HTML-sanitization artifact in how
the snippet reached the handout, not an intentional omission. We ship the
corrected form, `1 - (e.embedding <=> %s::vector)`, in `routers/weather.py`.
Worth knowing if you're diffing this implementation against the assignment
text line by line.

## Data source: NWS (api.weather.gov)

We use the National Weather Service API and nothing else for weather content.
It needs no API key, its rate limits are generous, and its text is genuinely
unstructured: forecasters write it, not a template.

We ingest three product types from `api.weather.gov`, all under one provider:

- **Alerts:** `GET /alerts/active?area={state}`. Short, structured-ish
  warnings (Flash Flood Warning, Heat Advisory) with a free-text `description`
  and `instruction`.
- **Multi-day forecasts:** `GET /gridpoints/{office}/{x},{y}/forecast`. Each
  period carries a `detailedForecast` narrative string ("Showers likely,
  mainly after 2pm...").
- **Area Forecast Discussions (AFDs):** `GET /products/types/AFD/locations/{office}`
  then `GET /products/{id}` for the body. This is a two-step fetch: the list
  endpoint returns metadata only (id, issuance time, product name), and the
  text lives behind a second request per product.

The AFDs are the reason chunking matters here. They are long-form teletype
narratives, sometimes several thousand characters, where a forecaster reasons
through model guidance, confidence, and timing before landing on a forecast.
Most alerts fit in a single 800-character chunk; AFDs routinely span five to
ten. If we only ingested alerts, the chunking pipeline would have almost
nothing to do.

INSTRUCTIONS.md's Recommended Data Source section also lists
`/gridpoints/{office}/{x},{y}/forecast/hourly` as an available NWS endpoint,
and we deliberately don't ingest it. It is not called out as a required
product the way alerts, forecasts, and AFDs are; it's listed alongside them
as something you could pull from the same API. We chose not to, on purpose:
each hourly period is a one-line string ("Slight Chance Showers And
Thunderstorms, then Chance Showers And Thunderstorms"). Embedding those
produces a wall of near-duplicate single-chunk documents that dilutes
retrieval without adding meaning beyond what the multi-day forecast already
captures.

**Open-Meteo is a geocoder, not a second weather source.** NWS has no
name-to-coordinates lookup: you give it a lat/lon and it tells you which grid
cell and forecast office cover that point, but it can't resolve "Chicago, IL"
on its own. `weather_client.resolve_location` calls exactly one Open-Meteo
endpoint for that: `GET https://geocoding-api.open-meteo.com/v1/search`,
with the place name, `count=1`, and `country_code=US`. The only fields we
read from that response are `latitude`, `longitude`, `name`, and `admin1`
(the state), used to build a coordinate and a display label. No temperature,
forecast, or alert field is ever read from Open-Meteo; it contributes zero
words of weather narrative to the corpus. The assignment's "don't mix
sources" rule is about where the text comes from, and all narrative text
here comes from one place: `api.weather.gov`. Resolution also checks a
bundled table of about 25 common US cities and a raw `"lat,lon"` pattern
first, so most queries never touch the geocoder at all.

## Schema decisions

Two tables: `weather_documents` (one row per alert, forecast period, or AFD)
and `weather_embeddings` (one row per chunk of a document's narrative text).

### `weather_documents`

| Column | Notes |
|---|---|
| `id` | Stable dedup key. An NWS alert id for alerts; `forecast:{office}:{x},{y}:{period_number}:{hash of startTime}` for forecast periods; `discussion:{product_id}` for AFDs. Re-syncing upserts on this key instead of inserting duplicates. |
| `location` | The resolved display label ("Chicago, IL" from the city table, or "41.8781,-87.6298" for a raw coordinate). |
| `latitude`, `longitude` | Nullable `DOUBLE PRECISION`. Always populated in practice, but not constrained `NOT NULL` since a future source might not have coordinates. |
| `state`, `office` | NWS state abbreviation and forecast office code (e.g. `LOT` for Chicago). Used to scope alert lookups by state and to build AFD/forecast URLs. |
| `source_type` | `'alert'` \| `'forecast'` \| `'discussion'`. Plain `TEXT`, **no `CHECK` constraint**. The `SourceType` enum in `schemas.py` already validates it at the API boundary; a database `CHECK` would turn "add a fourth product type" into a migration instead of a code change. |
| `event`, `headline` | Short NWS-provided labels ("Flash Flood Warning", forecast period name). |
| `narrative_text` | The free-text body that gets chunked and embedded: alert `description` + `instruction`, forecast `detailedForecast`, or AFD `productText`. `NOT NULL`. |
| `severity`, `urgency`, `certainty` | CAP protocol fields, present only on alerts; null for forecasts and discussions. |
| `issued_at`, `effective_at`, `expires_at` | Nullable timestamps; which ones are populated depends on the source type (AFDs have no `expires_at`, for instance). |
| `payload` | The raw JSON from NWS, kept for provenance and debugging. `JSONB`. |
| `content_hash` | `sha256` of `narrative_text`. This is what makes re-embedding incremental (see below). |
| `synced_at` | Updated on every upsert, so `GET /weather/stats` can report a real "last synced" time. |

### `weather_embeddings`

| Column | Notes |
|---|---|
| `id` | `f"{document_id}::{chunk_index}"`. Deterministic, so re-embedding the same chunk is an upsert, not a new row. |
| `document_id` | `REFERENCES weather_documents(id) ON DELETE CASCADE`. Chunks live in their own table, one row per chunk, because a document can produce anywhere from one chunk (a short alert) to a dozen (a long AFD); folding that into `weather_documents` would mean either a repeating-group column or one document row per chunk, both worse than a normal foreign key. |
| `chunk_index` | Position of this chunk within its parent document's text. |
| `chunk_text` | The chunk itself, the thing that got embedded. |
| `content_hash` | A copy of the parent document's `content_hash` at the time this chunk was written. Compared against the live document hash to detect staleness (see below). |
| `embedding` | `VECTOR(384)`, `NOT NULL`. |
| `model_name` | Which model produced this vector, so a future migration to a different model can filter old vectors out during a transition. |
| `created_at` | Set on insert, refreshed on re-embed. |
| `UNIQUE (document_id, chunk_index)` | Backs the `ON CONFLICT` upsert in the embedding pass. |

**Why `content_hash` exists:** re-embedding is expensive (it calls the
model), so we only want to pay for it when text actually changed. Each
embedding pass does two things in order: first, delete any
`weather_embeddings` rows whose `content_hash` no longer matches their parent
document's current hash (the document's text changed since last embed);
second, find documents with zero embedding rows at all (an anti-join) and
embed those. An unchanged document matches on both counts, has no stale rows
to delete, and already has embedding rows, so the anti-join skips it
entirely. It costs nothing.

**Why HNSW with `vector_cosine_ops`:** the embedding model is normalized
(`normalize_embeddings=True`), so cosine distance is the correct metric, and
`vector_cosine_ops` is pgvector's operator class for it. HNSW trades a small,
tunable amount of recall for large latency and index-build wins over
`ivfflat` or no index at all, at the corpus sizes this project runs at.

## Chunking and embedding model

Chunk size 800 characters, overlap 100, sliding window, break preferably on
whitespace in the last 15% of a window so words don't split mid-token. These
are the values INSTRUCTIONS.md suggests, and we kept them: at 800 characters,
most alerts (a few hundred characters of description plus instruction) fit in
one chunk, while a multi-thousand-character AFD splits into several
overlapping chunks that each carry enough surrounding context to stand alone
in a search result.

Embeddings come from `sentence-transformers/all-MiniLM-L6-v2`, 384
dimensions, `normalize_embeddings=True`. This is the same model the reference
`ticker_news` pipeline uses. Matching it is deliberate: both pipelines'
vectors live in the same distance space, so if a downstream tool ever needs
to reason about both news and weather chunks together, it can compare them
directly without a model mismatch.

## Running it

### Local Docker

```bash
make up          # starts pgvector/pgvector:pg17 via docker-compose.yml
make install      # creates .venv, installs requirements.txt + requirements-dev.txt
cp .env.example .env   # defaults already point at the Docker Postgres above
make dev          # uvicorn app:app --reload on localhost:8000
```

The app creates its own schema on startup (`AUTO_CREATE_TABLES=true` by
default), so no manual DDL step is required. `sql/01_setup_weather_documents.sql`
and `sql/02_setup_weather_embeddings.sql` exist if you'd rather run it by
hand or `AUTO_CREATE_TABLES` is off.

Sync, embed, and search, end to end. The transcript below is a real run
against a live local server, captured while writing this document:

```bash
curl -X POST http://localhost:8000/weather/sync \
  -H 'Content-Type: application/json' \
  -d '{"locations": ["Seattle, WA"], "limit": 5}'
```

```json
{
  "synced": 12,
  "documents": 12,
  "by_source_type": {"alert": 4, "forecast": 5, "discussion": 3},
  "locations": ["Seattle, WA"],
  "errors": [],
  "took_ms": 2317.0
}
```

```bash
curl -X POST http://localhost:8000/weather/embed -H 'Content-Type: application/json' -d '{}'
```

```json
{"documents": 12, "chunks": 37, "deleted_stale": 0, "skipped": 0, "took_ms": 489.3}
```

```bash
curl -X POST http://localhost:8000/weather/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "flash flood risk this weekend", "top_k": 3}'
```

```json
{
  "query": "flash flood risk this weekend",
  "results": [
    {
      "document_id": "discussion:...",
      "location": "Chicago, IL",
      "source_type": "discussion",
      "chunk_text": "...e threat for flash flooding tonight...",
      "similarity": 0.6197,
      "duplicate_count": 0
    }
  ],
  "duplicates_collapsed": 0
}
```

That search result is also a live measurement: against the corpus already on
the server, the top hit for "flash flood risk this weekend" is an AFD chunk
containing "threat for flash flooding tonight", at similarity 0.6197. A
separate, earlier reference run against a differently-sized corpus recorded
essentially the same result at 0.620 for the same query and the same
matched phrase, which is the number to expect: this query reliably surfaces
that passage.

Separately, a recorded 3-location sync (`harvest(['Chicago, IL'], limit=5)`
returns 13 documents: 5 alert, 5 forecast, 3 discussion, 0 errors) produced
47 documents across all three locations, which chunked into 127 embedding
rows; embedding them took 7.5 seconds. Re-running embed against the same,
unchanged corpus embedded 0 documents in 1.5ms, because the anti-join
described above found nothing pending. Re-running sync against the same
locations left the document count unchanged at 47 rows, because every write
goes through `ON CONFLICT (id) DO UPDATE`.

Your own numbers will differ. Active alerts expire and new ones are issued
every hour, and forecasts and discussions are reissued through the day, so
the same three locations return a different document count depending on when
you ask. The figures above describe one recorded run; the behaviour they
illustrate (an idempotent re-sync, a near-instant no-op re-embed) is what
should reproduce, not the counts themselves.

`make sync`, `make embed`, `make search`, and `make benchmark` wrap the same
calls for convenience (see the `Makefile`).

### Databricks Lakebase

Leave `LAKEBASE_URL` unset. `lakebase.py` then fetches the connection string
lazily, on first use, from a Databricks secret scope/key
(`LAKEBASE_SECRET_SCOPE` / `LAKEBASE_SECRET_KEY`, default `database` /
`lakebase-url`), base64-decodes it, and caches it for the life of the
process. No code path differs between Docker Postgres and Lakebase; only
where the connection string comes from changes.

### Databricks Apps deployment

`app.yaml` declares the uvicorn start command and every environment variable
the app needs (table names, embedding model, NWS settings, RAG provider).
Deploy it as a Databricks App pointed at this repo; the app reads its config
from `app.yaml`'s `env` block plus whatever secret scope you've set up for
`LAKEBASE_SECRET_SCOPE`/`LAKEBASE_SECRET_KEY`.

### Scheduled sync job (Databricks Asset Bundle)

```bash
databricks bundle deploy -t dev
databricks bundle run sync_weather_embeddings_job -t dev
```

`databricks.yml` includes `resources/sync_weather_embeddings_job.yml`, which
runs `notebooks/ingest_weather_embeddings.py` on a 30-minute schedule
(alerts move fast, so this runs far more often than a typical daily batch
job). The notebook is self-contained: it does not import `weather_client.py`
or the other app modules, since a Databricks Job runs in its own cluster
environment. It reimplements the same harvest/chunk/embed logic inline,
matching `tasks/weather-intelligence-spec.md` sections 5 and 6. The job ships
`pause_status: PAUSED`; flip it to `UNPAUSED` once you've validated a manual
run. `scripts/cron_sync.sh` is the equivalent for a plain cron entry outside
Databricks.

## Endpoint reference

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Serves the single-page UI. |
| GET | `/healthz` | Liveness probe. No I/O; always returns `{"status": "ok"}`. |
| GET | `/readyz` | Readiness probe. Checks the database and the embedding model, returns 503 with an `issues` list if either is down. |
| POST | `/weather/sync` | Harvest from NWS and upsert into `weather_documents`. Body: `{"locations": [...], "limit": 50, "source_types": [...]}`, all optional. |
| POST | `/weather/embed` | Chunk and embed pending documents. Body: `{"batch_size": 32, "limit": null, "dry_run": false}`. |
| POST | `/weather/search` | Cosine similarity search. Body: `{"query": "...", "top_k": 5, "source_type": null, "location": null, "min_similarity": null, "summarize": false}`. |
| GET | `/weather/search` | Same search as a query-string GET, with `summarize` defaulting to `true` so a plain link returns a RAG summary. |
| GET | `/weather/documents` | Browse raw synced documents, most recent first. Query params: `limit`, `source_type`, `location`. |
| GET | `/weather/stats` | Document/chunk counts, embedding coverage, and last sync time, for the UI status pill. |
| POST | `/weather/benchmark` | Runs the HNSW-vs-exact benchmark. Body: `{"confirm": true, "runs": 5}`; requires `ENABLE_BENCHMARK=true` and explicit confirmation, since it drops and rebuilds the vector index. |
| GET | `/docs` | Auto-generated Swagger UI. |
| GET | `/redoc` | Auto-generated ReDoc UI. |
| GET | `/openapi.json` | The OpenAPI schema. |
| GET | `/docs/oauth2-redirect` | Swagger's OAuth2 redirect helper (unused here, but FastAPI wires it up by default). |
| — | `/static/*` | Static file mount for `app.css` / `app.js`. |

That is all 15 routes the app actually exposes, confirmed by walking the live
`FastAPI` instance's route table.

## Stretch goals

1. **RAG summary on GET search.** `GET /weather/search?query=...&summarize=true`
   (default `true` on the GET route) calls `rag.summarize()` in `rag.py`,
   which tries a Databricks Foundation Model endpoint first, falls back to
   the Anthropic API if `ANTHROPIC_API_KEY` is set, or reports
   `status: "disabled"` if neither is configured. A failed or refused
   summary never fails the underlying search.
2. **Upsert idempotency.** `weather_client.upsert_documents` and
   `ingest_weather_embeddings.run_embedding_pass` both write with
   `ON CONFLICT ... DO UPDATE`, keyed on `id`. Re-running sync or embed
   never duplicates rows; see the measured re-sync numbers above.
3. **Scheduled re-sync.** `resources/sync_weather_embeddings_job.yml` (a
   Databricks Job, every 30 minutes) and `scripts/cron_sync.sh` (a plain
   cron alternative) both run harvest-then-embed on a schedule.
4. **Multi-source filtering.** Alerts, forecasts, and discussions are all
   ingested by default; `POST /weather/search` and `GET /weather/documents`
   both accept a `source_type` filter to narrow to one.
5. **HNSW benchmark.** `scripts/benchmark_index.py` (also reachable via
   `POST /weather/benchmark` and `make benchmark`) drops the HNSW index,
   times an exact sequential scan, rebuilds the index, times an indexed
   scan, and writes `docs/benchmark.md`.

The committed `docs/benchmark.md` is the output of a real run against the
real corpus: 227 embedded chunks, `top_k=5`, 5 timed runs per query after a
discarded warmup. Exact scan p50 0.59ms / p95 1.69ms, HNSW p50 0.57ms /
p95 0.63ms, a 1.37x mean speedup. Chunk-level recall@5 was 1.000,
document-level recall@5 was 0.800, and 8.8% of chunks share their exact text
with another row.

A 1.37x speedup is a modest number and it is the honest one. At 227 rows
Postgres's planner can reasonably prefer a sequential scan, because scanning
a small table beats descending an index. The index earns its place as the
table grows, not at this size. A run against a 2000-row corpus built
specifically to stress the index showed exact p50 3.76ms against HNSW p50
0.39ms, roughly a 10x gap, but that corpus was manufactured and its numbers
describe the generator as much as the index. The 227-row figures are what
this system actually does today.

### Reading the two recall numbers

This is the most interesting result in the benchmark, and the easiest to
misread. `recall_at_k_chunk` compares chunk ids (`weather_embeddings.id`)
between the indexed and exact scans. `recall_at_k_document` compares document
ids instead. They measure different things:

- **Chunk-level recall is the honest measure of what the HNSW index did.**
  The index stores chunk vectors, not document vectors, so comparing chunk
  ids is a direct measurement of the index's own behavior.
- **Document-level recall is the user-facing relevance view.** A search
  result is "the same" to a user if it points at the same document, even if
  the index happened to surface a different chunk of it.

They move apart for two independent reasons, and both directions are real:

- **Duplicate text can push document-level recall *higher*.** NWS reissues
  identical passages, so a different chunk carrying the same text as the
  exact scan's pick still resolves to the same document once you reduce chunk
  ids to document ids. Two "wrong" chunk ids can still be a "right" document.
- **Several top-k chunks sharing one document can push document-level recall
  *lower*.** When a query's own top-k results cluster inside the same
  long document (an AFD, say), collapsing chunk ids to document ids shrinks
  both the indexed and exact result sets below `top_k`. A smaller set can
  overlap less, purely as an artifact of the collapse, independent of how
  good the underlying chunk match was.

On the real corpus, the second effect dominates: chunk-level recall was a
perfect 1.000, while document-level recall was 0.800. That is not the index
missing results; it is several genuinely-correct chunk hits belonging to the
same handful of documents, which the document-level view can't fully credit
once it's collapsed the set down.

### Near-duplicate handling in search

NWS reissues identical text often: the same alert body across multiple
zones, and successive AFD issuances where a paragraph didn't change between
updates. Left alone, those would occupy several slots in a top-k result list
with the same content. `_execute_search` in `routers/weather.py` over-fetches
`top_k * 4` rows (capped at 100), collapses rows whose chunk text is
byte-identical, and reports how many it collapsed
(`duplicates_collapsed`) plus how many duplicates each surviving result
absorbed (`duplicate_count`) rather than hiding the collapse from the
caller.

The key is a hash of the chunk text itself, which is worth explaining
because the obvious alternative fails. An earlier version keyed on the
document's `content_hash`, and it only worked half the time. `content_hash`
covers the whole parent document, so two AFD issuances that share one
identical paragraph but differ elsewhere carry different document hashes and
never collapse, while the reader still sees the same paragraph twice. On the
corpus this was measured against, that key caught the repeated alert bodies
and missed nine groups of repeated AFD passages. Only the exact chunk text
tells you two results say the same thing. Chunk position is not part of the
key either: identical text is redundant to show twice wherever it happens to
sit in its document.

This is deliberately not done with SQL `DISTINCT ON`. `DISTINCT ON` would
need to see every matching row to decide which to keep, which forces a full
scan and defeats the HNSW index that's serving the `ORDER BY`. Over-fetching
a bounded multiple of `top_k` and deduplicating in Python keeps the index in
the loop and bounds the extra work.

## Limitations and what I'd improve

- **Alert geography is state-level by default, not city-level.**
  `NWS_ALERT_SCOPE` defaults to `"state"`, so alerts come from
  `/alerts/active?area={state}`: every active alert for the whole state, not
  just the ones near the location you searched for. A search for
  "Denver, CO" can surface an alert whose coverage is really Pueblo and the
  surrounding counties: same state, different part of it. A fix that labels
  each alert with the state it was fetched under and carries NWS's own
  `areaDesc` field through to the API response is in progress, which will
  make that mismatch visible instead of buried in `payload`, but it won't
  remove it: a state-scoped alert still isn't guaranteed to be near the city
  you asked about. Setting `NWS_ALERT_SCOPE=point` switches to
  `/alerts/active?point={lat},{lon}` for narrower results instead.
- **HNSW plus a post-filter can under-return results on a large corpus.**
  `source_type` and `location` filters in `/weather/search` are applied as a
  `WHERE` clause after `ORDER BY e.embedding <=> ...`, but the HNSW index
  only ever hands the planner a bounded set of approximate nearest-neighbor
  candidates, controlled by `hnsw.ef_search` (default 40). If most of those
  candidates don't match the filter, the query can return fewer than
  `top_k` rows even though enough matching rows exist elsewhere in the
  table; the index scan never reached them. This is intrinsic to
  approximate vector indexes combined with post-filters, not specific to
  this codebase. A fix using pgvector's `iterative_scan` (which widens the
  candidate set automatically when a filtered result comes back short) is
  in progress.
- **HNSW recall is approximate by design.** Recall below 1.0 is expected,
  not a bug; it's tunable at query time with `SET hnsw.ef_search = <value>`
  (default 40), trading latency for recall.
- **`min_similarity` is filtered in Python, after the query, not in SQL.**
  Adding `AND similarity >= %(min_similarity)s` to the SQL would stop the
  planner from letting the HNSW index serve the `ORDER BY`: the index can
  only serve a pure nearest-neighbor scan, and an extra `WHERE` on the
  computed distance forces a sequential scan instead. Filtering already
  ranked rows in Python after the fact is cheap and keeps the index working.
- **AFD text is fixed-width teletype and chunks imperfectly.** These
  products were written for 1980s-era terminal displays: trailing spaces,
  forced line breaks, ASCII section dividers (`&&`). We normalize blank-line
  runs and trailing whitespace, but a chunk boundary can still land in the
  middle of a forecaster's sentence if it crosses one of those artifacts.
- **No reranking.** Results are ordered purely by cosine distance from a
  single embedding pass. A cross-encoder reranking pass over the top
  candidates would likely improve relevance, especially for longer,
  multi-topic AFD chunks.
- **No cleanup of expired alerts.** `weather_documents` keeps every alert
  ever synced, including ones long past their `expires_at`. A scheduled job
  to archive or delete expired alerts (and their embeddings) would keep the
  corpus, and search results, current.
- **Single embedding model.** Everything is `all-MiniLM-L6-v2`. `model_name`
  is stored per chunk specifically so a future migration to a larger or
  domain-tuned model could run alongside the old vectors during a
  transition, but that transition isn't built yet.
- **The benchmark drops and rebuilds a shared index.** `scripts/benchmark_index.py`
  and `POST /weather/benchmark` briefly remove `idx_weather_embeddings_hnsw`
  from a live table. Concurrent searches fall back to a sequential scan for
  that window. The index is always restored in a `finally` block, including
  on failure or `Ctrl-C`, but running this against a shared or production
  database without warning anyone first is a bad idea.
- **The app is heavier to deploy than the reference news pipeline, by
  design.** `sentence-transformers` pulls in `torch`, and on a cold start
  the app downloads the model from huggingface.co: 32 HTTP requests
  observed against a clean cache, confirmed from the app's own startup log.
  The model is cached under `EMBEDDING_CACHE_DIR` (default
  `/tmp/.cache/huggingface`), so that cost is paid once per container, not
  once per request. If outbound access to huggingface.co is blocked, model
  loading fails, but that failure is non-fatal by design: it's recorded on
  `app.state.startup_issues`, `/healthz` stays up regardless, and `/readyz`
  reports `embedding_model: false` in its `issues` list instead of the
  process crashing. The reference `ticker_news` pipeline avoids this weight
  entirely by keeping embedding out of the web app; this project puts it
  in-process instead, trading deployment weight for a simpler
  single-service architecture.
- **`databricks.yml` ships with a placeholder workspace host.** Both
  targets (`dev` and `prod`) set
  `workspace.host: https://<your-workspace-instance>.cloud.databricks.com`,
  matching the reference app's convention. `databricks bundle validate`
  fails against that literal placeholder. Substitute your real workspace
  URL before running `databricks bundle deploy`.

## Troubleshooting

**`docker compose up -d` reports the container healthy, but nothing can
connect to port 5432.** If something else on your machine was already bound
to 5432 when you first ran `docker compose up -d`, Docker creates the
container without the port mapping in `docker-compose.yml` and the
healthcheck still passes, because it runs *inside* the container against the
container's own network namespace. From the outside, the port looks closed.
Fix:

```bash
docker compose up -d --force-recreate
```

Two of us hit this independently while setting up local dev, so it's worth
knowing before you spend time debugging `psycopg2.OperationalError` instead.
