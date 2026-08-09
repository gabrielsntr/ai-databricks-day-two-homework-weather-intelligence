"""Pydantic request/response models for the weather intelligence REST API.

Field constraints (min/max length, ge/le bounds) do the input validation so
route handlers stay thin — FastAPI turns a constraint violation into a 422
automatically via the RequestValidationError handler in app.py.
"""

from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field


class SourceType(StrEnum):
    """The three NWS product types this service ingests."""

    ALERT = "alert"
    FORECAST = "forecast"
    DISCUSSION = "discussion"


# Postgres text columns cannot store a NUL byte at all - psycopg2 raises
# "A string literal cannot contain NUL (0x00) characters" when a query
# param has one, and that ValueError previously reached the database
# uncaught and surfaced as a 500. Applied to every free-text field the API
# accepts, so the request is rejected with a 422 before it ever reaches SQL.
NO_NUL_PATTERN = r"^[^\x00]*$"

# A single location string, bounded so one item in the list can't itself be
# an amplification vector.
LocationString = Annotated[str, Field(max_length=100, pattern=NO_NUL_PATTERN)]


# --- /weather/sync ----------------------------------------------------------


class SyncRequest(BaseModel):
    """Body for POST /weather/sync."""

    # Unbounded, this fans out one geocoder call and one NWS call per
    # location via weather_client.harvest's thread pool - a large list (or
    # a client disconnect mid-run, which does not cancel the request) turns
    # one POST into an effectively unbounded background job. 20 covers any
    # legitimate use of this API by a wide margin.
    locations: list[LocationString] | None = Field(None, max_length=20)
    limit: int = Field(50, ge=1, le=200)
    source_types: list[SourceType] | None = None


class SyncResponse(BaseModel):
    """Response for POST /weather/sync."""

    synced: int
    documents: int
    by_source_type: dict[str, int]
    locations: list[str]
    errors: list[dict]
    took_ms: float


# --- /weather/search ---------------------------------------------------------


class SearchRequest(BaseModel):
    """Body for POST /weather/search, and the parsed form of the GET variant."""

    query: str = Field(min_length=1, max_length=1000, pattern=NO_NUL_PATTERN)
    top_k: int = Field(5, ge=1, le=20)
    source_type: SourceType | None = None
    location: str | None = Field(None, max_length=200, pattern=NO_NUL_PATTERN)
    min_similarity: float | None = Field(None, ge=0, le=1)
    summarize: bool = False


class SearchResult(BaseModel):
    """One ranked chunk hit."""

    document_id: str
    location: str
    source_type: str
    event: str | None
    headline: str | None
    chunk_index: int
    chunk_text: str
    similarity: float
    issued_at: datetime | None
    expires_at: datetime | None
    severity: str | None
    # How many additional documents carried this byte-identical chunk text,
    # collapsed out of this slot. 0 when this text is unique among the
    # fetched candidates.
    duplicate_count: int = 0


class RagSummaryModel(BaseModel):
    """API-facing mirror of rag.RagSummary."""

    text: str | None
    status: str
    provider: str | None
    model: str | None
    detail: str | None


class SearchResponse(BaseModel):
    """Response for both POST /weather/search and GET /weather/search."""

    query: str
    top_k: int
    count: int
    results: list[SearchResult]
    summary: RagSummaryModel | None
    took_ms: float
    # Total rows dropped by chunk_text dedupe, before the min_similarity
    # filter and the top_k trim. 0 when nothing collapsed.
    duplicates_collapsed: int = 0


# --- /weather/embed -----------------------------------------------------------


class EmbedRequest(BaseModel):
    """Body for POST /weather/embed — triggers an embedding pass."""

    batch_size: int = Field(32, ge=1, le=256)
    # Unbounded above, an absurd value (e.g. 1e28) reaches the SQL LIMIT
    # clause and fails as a raw "bigint out of range" 500 instead of a
    # rejected request. 10000 is far beyond any real corpus this API embeds.
    limit: int | None = Field(None, ge=1, le=10000)
    dry_run: bool = False


class EmbedResponse(BaseModel):
    """Response for POST /weather/embed — mirrors ingest_weather_embeddings.EmbedStats."""

    documents: int
    chunks: int
    deleted_stale: int
    skipped: int
    took_ms: float


# --- /weather/stats -----------------------------------------------------------


class StatsResponse(BaseModel):
    """Response for GET /weather/stats — powers the UI status pill."""

    documents: int
    chunks: int
    by_source_type: dict[str, int]
    embedding_coverage: float
    last_synced_at: datetime | None
    embedding_model: str
    embedding_dim: int


# --- /weather/benchmark --------------------------------------------------------


class BenchmarkRequest(BaseModel):
    """Body for POST /weather/benchmark. Requires explicit confirmation because
    the benchmark drops and rebuilds the HNSW index."""

    confirm: bool
    runs: int = Field(5, ge=1, le=50)


class BenchmarkPhaseStats(BaseModel):
    """Latency stats for one benchmark phase (exact scan or HNSW-indexed)."""

    p50_ms: float
    p95_ms: float
    mean_ms: float


class BenchmarkResponse(BaseModel):
    """Response for POST /weather/benchmark — mirrors scripts/benchmark_index.py's output."""

    exact: BenchmarkPhaseStats
    indexed: BenchmarkPhaseStats
    speedup: float
    recall_at_k: float = Field(
        description="Alias for recall_at_k_chunk, kept so existing clients keep working."
    )
    recall_at_k_chunk: float = Field(
        description=(
            "Overlap of chunk ids between the indexed and exact scans. HNSW indexes "
            "chunk vectors, so this measures what the index actually did. Values below "
            "1.0 are expected for an approximate index, and are tunable via hnsw.ef_search."
        )
    )
    recall_at_k_document: float = Field(
        description=(
            "Overlap of document ids. The user-facing relevance view. It can read higher "
            "than the chunk figure when duplicate text recovers a hit, or lower when "
            "several top-k chunks share one document and both sets shrink below top_k."
        )
    )
    duplicate_chunk_text_rate: float = Field(
        description=(
            "Share of chunks whose text is not unique in the corpus. The NWS reissues "
            "identical passages across zones and successive products, which is what "
            "drives the two recall figures apart."
        )
    )
    queries: int
    runs: int
    markdown: str
    took_ms: float
