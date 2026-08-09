"""/weather/* endpoints: sync, embed, search, documents, stats, benchmark.

Every handler that touches the database or the embedding model is a plain
`def`, not `async def` — psycopg2 and sentence-transformers are blocking
calls, and FastAPI runs sync handlers in a threadpool so they never stall
the event loop.
"""

import hashlib
import time

from fastapi import APIRouter, HTTPException, Query

import embeddings
import lakebase
import rag
import weather_client
from ingest_weather_embeddings import run_embedding_pass
from schemas import (
    NO_NUL_PATTERN,
    BenchmarkPhaseStats,
    BenchmarkRequest,
    BenchmarkResponse,
    EmbedRequest,
    EmbedResponse,
    RagSummaryModel,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceType,
    StatsResponse,
    SyncRequest,
    SyncResponse,
)
from settings import get_settings

router = APIRouter(prefix="/weather", tags=["weather"])

# Identifier validation lives in lakebase so there is exactly one
# implementation. It used to be copy-pasted into four modules, and that is
# precisely how two interpolation sites ended up with no validation at all
# until a security review found them.
_validate_identifier = lakebase.validate_identifier


# --- sync ----------------------------------------------------------------


@router.post("/sync", response_model=SyncResponse)
def sync_weather(body: SyncRequest) -> SyncResponse:
    """Harvest weather documents from NWS and upsert them into Lakebase."""
    settings = get_settings()
    start = time.perf_counter()

    locations = body.locations or settings.default_location_list
    source_types = [st.value for st in body.source_types] if body.source_types else None

    result = weather_client.harvest(locations, limit=body.limit, source_types=source_types)
    synced = weather_client.upsert_documents(result.documents)

    took_ms = (time.perf_counter() - start) * 1000
    return SyncResponse(
        synced=synced,
        documents=len(result.documents),
        by_source_type=result.by_source_type,
        locations=list(locations),
        errors=result.errors,
        took_ms=took_ms,
    )


# --- embed -----------------------------------------------------------------


@router.post("/embed", response_model=EmbedResponse)
def embed_weather(body: EmbedRequest) -> EmbedResponse:
    """Chunk and embed any weather_documents rows without embeddings yet."""
    stats = run_embedding_pass(batch_size=body.batch_size, limit=body.limit, dry_run=body.dry_run)
    return EmbedResponse(
        documents=stats.documents,
        chunks=stats.chunks,
        deleted_stale=stats.deleted_stale,
        skipped=stats.skipped,
        took_ms=stats.took_ms,
    )


# --- search ------------------------------------------------------------------

# The search SQL is given verbatim in the spec, including the `<=>` cosine
# distance operator (INSTRUCTIONS.md's own snippet omits it and is invalid
# SQL). Table names are drawn from settings and validated before
# interpolation; every value is a bound parameter.
_SEARCH_SQL_TEMPLATE = """
    SELECT d.id AS document_id, d.location, d.source_type, d.event, d.headline,
           d.issued_at, d.expires_at, d.severity,
           e.chunk_index, e.chunk_text,
           1 - (e.embedding <=> %(vec)s::vector) AS similarity
    FROM {embeddings_table} e
    JOIN {documents_table} d ON d.id = e.document_id
    WHERE (%(source_type)s::text IS NULL OR d.source_type = %(source_type)s)
      AND (%(location)s::text    IS NULL OR d.location ILIKE %(location)s)
    ORDER BY e.embedding <=> %(vec)s::vector
    LIMIT %(fetch_limit)s
"""

# NWS reissues identical text: the same alert body across zones, and
# successive AFD issuances where a passage is unchanged. Those arrive as
# genuinely distinct documents (distinct ids, correctly kept by the upsert),
# but their embeddings are identical, so they'd occupy multiple top_k slots
# with the same content. We over-fetch beyond top_k, dedupe in Python, then
# trim back down — never with SQL DISTINCT ON, which would force a full scan
# and defeat the HNSW index serving the ORDER BY.
_FETCH_MULTIPLIER = 4
_MAX_FETCH_LIMIT = 100


def _fetch_limit(top_k: int) -> int:
    """Rows to over-fetch before dedupe, capped so a large top_k can't blow
    up query cost."""
    return min(top_k * _FETCH_MULTIPLIER, _MAX_FETCH_LIMIT)


def _chunk_text_hash(chunk_text: str) -> str:
    return hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()


def _dedupe_by_content(rows: list[dict]) -> tuple[list[dict], int]:
    """Collapse rows carrying byte-identical chunk text, keeping the
    best-ranked copy.

    Keyed on a hash of `chunk_text` itself — NOT on `content_hash`, which
    hashes the WHOLE parent document. Two AFD issuances can share one
    identical passage while differing everywhere else in the document,
    giving them different content_hash values that would never collapse
    under a content_hash-based key; only the exact chunk text tells you two
    results say the same thing. `chunk_index` is dropped from the key too —
    identical text is redundant to show twice regardless of where it sits
    in its document. `rows` is already distance-ordered from SQL, so
    keeping the first occurrence per key keeps the best-ranked copy. Each
    surviving row gets `_duplicate_count` set to how many other rows it
    absorbed; returns the deduped rows plus the total number dropped.
    """
    kept: dict[str, dict] = {}
    order: list[str] = []

    for row in rows:
        key = _chunk_text_hash(row["chunk_text"])
        if key in kept:
            kept[key]["_duplicate_count"] += 1
            continue
        row["_duplicate_count"] = 0
        kept[key] = row
        order.append(key)

    deduped = [kept[key] for key in order]
    duplicates_collapsed = len(rows) - len(deduped)
    return deduped, duplicates_collapsed


def _run_search_query(sql: str, params: dict) -> list[dict]:
    """Run the ranked search query with HNSW iterative scan relaxed for
    this transaction only.

    pgvector's HNSW index hands back at most `hnsw.ef_search` nearest
    candidates, and the source_type/location filter is applied to that
    fixed-size batch afterward — not pushed into the index scan. With a
    narrow filter over a large corpus, that can silently return fewer than
    top_k rows, or zero, even when thousands of matching rows exist
    elsewhere in the index. `hnsw.iterative_scan = relaxed_order`
    (pgvector >= 0.8) tells the index to keep scanning additional
    candidates until it has enough post-filter matches instead of giving up
    after one ef_search-sized batch.

    Scoped with SET LOCAL inside an explicit transaction on a single
    connection — never a bare SET, which would leak the setting to every
    other query that later borrows this connection from the pool once it's
    returned. lakebase.run_query() can't express "two statements, one
    connection, one transaction", so this goes around it via
    lakebase.get_connection() directly. The transaction is committed (a
    no-op for a read-only query) once results are fetched, closing it out
    so the LOCAL setting can't outlive this request.
    """
    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            cur.execute(sql, params)
            rows = cur.fetchall()
        conn.commit()
    return rows


def _execute_search(body: SearchRequest) -> SearchResponse:
    settings = get_settings()
    start = time.perf_counter()

    documents_table = _validate_identifier(settings.documents_table)
    embeddings_table = _validate_identifier(settings.embeddings_table)

    vec = embeddings.to_pgvector(embeddings.embed_query(body.query))
    sql = _SEARCH_SQL_TEMPLATE.format(embeddings_table=embeddings_table, documents_table=documents_table)
    params = {
        "vec": vec,
        "source_type": body.source_type.value if body.source_type else None,
        "location": f"%{body.location}%" if body.location else None,
        "fetch_limit": _fetch_limit(body.top_k),
    }
    rows = _run_search_query(sql, params)

    rows, duplicates_collapsed = _dedupe_by_content(rows)

    # min_similarity filters in Python, after the query and after dedupe.
    # Filtering similarity in SQL (e.g. `AND similarity >= %(min_similarity)s`)
    # would stop the planner from letting the HNSW index serve the ORDER BY —
    # the index can only serve a pure nearest-neighbor scan, so an extra
    # WHERE on the computed distance forces a sequential scan instead.
    # Filtering the already ranked rows in Python is cheap and keeps the
    # index in the loop.
    if body.min_similarity is not None:
        rows = [row for row in rows if row["similarity"] >= body.min_similarity]

    rows = rows[: body.top_k]

    results = [
        SearchResult(
            **{k: v for k, v in row.items() if k != "_duplicate_count"},
            duplicate_count=row["_duplicate_count"],
        )
        for row in rows
    ]

    summary = None
    if body.summarize:
        rag_summary = rag.summarize(body.query, rows)
        summary = RagSummaryModel(
            text=rag_summary.text,
            status=rag_summary.status,
            provider=rag_summary.provider,
            model=rag_summary.model,
            detail=rag_summary.detail,
        )

    took_ms = (time.perf_counter() - start) * 1000
    return SearchResponse(
        query=body.query,
        top_k=body.top_k,
        count=len(results),
        results=results,
        summary=summary,
        took_ms=took_ms,
        duplicates_collapsed=duplicates_collapsed,
    )


@router.post("/search", response_model=SearchResponse)
def search_weather_post(body: SearchRequest) -> SearchResponse:
    """POST /weather/search — the shape INSTRUCTIONS.md specifies. summarize
    defaults to False here."""
    return _execute_search(body)


@router.get("/search", response_model=SearchResponse)
def search_weather_get(
    query: str = Query(..., min_length=1, max_length=1000, pattern=NO_NUL_PATTERN),
    top_k: int = Query(5, ge=1, le=20),
    source_type: SourceType | None = Query(None),  # noqa: B008 - FastAPI Query default, not a mutable-call bug
    location: str | None = Query(None, max_length=200, pattern=NO_NUL_PATTERN),
    summarize: bool = Query(True),
) -> SearchResponse:
    """GET /weather/search — stretch goal 1. Same search, but summarize
    defaults to True so a plain link/curl gets the RAG summary."""
    body = SearchRequest(
        query=query,
        top_k=top_k,
        source_type=source_type,
        location=location,
        summarize=summarize,
    )
    return _execute_search(body)


# --- documents -----------------------------------------------------------------


@router.get("/documents")
def list_documents(
    limit: int = Query(100, ge=1, le=200),
    source_type: SourceType | None = Query(None),  # noqa: B008 - FastAPI Query default, not a mutable-call bug
    location: str | None = Query(None, max_length=200, pattern=NO_NUL_PATTERN),
) -> list[dict]:
    """Browse raw synced documents, most recent first."""
    settings = get_settings()
    documents_table = _validate_identifier(settings.documents_table)

    sql = f"""
        SELECT id, location, latitude, longitude, state, office, source_type,
               event, headline, narrative_text, severity, urgency, certainty,
               issued_at, effective_at, expires_at, payload, content_hash, synced_at
        FROM {documents_table}
        WHERE (%(source_type)s::text IS NULL OR source_type = %(source_type)s)
          AND (%(location)s::text    IS NULL OR location ILIKE %(location)s)
        ORDER BY synced_at DESC
        LIMIT %(limit)s
    """
    params = {
        "source_type": source_type.value if source_type else None,
        "location": f"%{location}%" if location else None,
        "limit": limit,
    }
    return lakebase.run_query(sql, params)


# --- stats -----------------------------------------------------------------


@router.get("/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    """Document/chunk counts and embedding coverage, for the UI status pill."""
    settings = get_settings()
    documents_table = _validate_identifier(settings.documents_table)
    embeddings_table = _validate_identifier(settings.embeddings_table)

    documents = lakebase.run_query(f"SELECT COUNT(*) AS n FROM {documents_table}")[0]["n"]
    chunks = lakebase.run_query(f"SELECT COUNT(*) AS n FROM {embeddings_table}")[0]["n"]

    by_source_type_rows = lakebase.run_query(
        f"SELECT source_type, COUNT(*) AS n FROM {documents_table} GROUP BY source_type"
    )
    by_source_type = {row["source_type"]: row["n"] for row in by_source_type_rows}

    embedded_documents = lakebase.run_query(
        f"SELECT COUNT(DISTINCT document_id) AS n FROM {embeddings_table}"
    )[0]["n"]
    embedding_coverage = (embedded_documents / documents) if documents else 0.0

    last_synced_at = lakebase.run_query(f"SELECT MAX(synced_at) AS ts FROM {documents_table}")[0]["ts"]

    return StatsResponse(
        documents=documents,
        chunks=chunks,
        by_source_type=by_source_type,
        embedding_coverage=embedding_coverage,
        last_synced_at=last_synced_at,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
    )


# --- benchmark ---------------------------------------------------------------


@router.post("/benchmark", response_model=BenchmarkResponse)
def run_benchmark(body: BenchmarkRequest) -> BenchmarkResponse:
    """HNSW vs. exact-scan benchmark — stretch goal 5. Refuses to run unless
    ENABLE_BENCHMARK is true and the caller explicitly confirms, because it
    drops and rebuilds the vector index."""
    settings = get_settings()
    if not settings.enable_benchmark:
        raise HTTPException(
            status_code=409,
            detail="Benchmarking is disabled (ENABLE_BENCHMARK=false).",
        )
    if not body.confirm:
        raise HTTPException(
            status_code=400,
            detail="Set confirm=true to run the benchmark — it drops and rebuilds the HNSW index.",
        )

    # Imported lazily: scripts/benchmark_index.py is a standalone CLI module
    # and shouldn't be paid for at app import time.
    from scripts.benchmark_index import (
        BenchmarkDisabledError,
        InsufficientDataError,
    )
    from scripts.benchmark_index import run_benchmark as run_benchmark_index

    start = time.perf_counter()
    try:
        result = run_benchmark_index(runs=body.runs)
    except BenchmarkDisabledError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except InsufficientDataError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    took_ms = (time.perf_counter() - start) * 1000

    return BenchmarkResponse(
        exact=BenchmarkPhaseStats(**result["exact"]),
        indexed=BenchmarkPhaseStats(**result["indexed"]),
        speedup=result["speedup"],
        # Chunk-level recall is the headline: the index operates on chunk vectors,
        # so comparing chunk ids measures what it actually did. Document-level is
        # the user-facing relevance view and can read either higher (duplicate text
        # recovering a hit) or lower (several top-k chunks sharing one document,
        # which shrinks both sets below top_k).
        recall_at_k=result["recall_at_k_chunk"],
        recall_at_k_chunk=result["recall_at_k_chunk"],
        recall_at_k_document=result["recall_at_k_document"],
        duplicate_chunk_text_rate=result["duplicate_chunk_text_rate"],
        queries=result["queries"],
        runs=result["runs"],
        markdown=result["markdown"],
        took_ms=took_ms,
    )
