"""Application configuration.

Reads from the environment (and a local .env file) via pydantic-settings.
Access the singleton through get_settings() rather than instantiating
Settings() directly, so the whole process shares one parsed config.
"""

from functools import lru_cache
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration for the weather intelligence service."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Lakebase / Postgres
    lakebase_url: str | None = None
    lakebase_secret_scope: str = "database"
    lakebase_secret_key: str = "lakebase-url"
    # validation_alias pins these to the WEATHER_-prefixed names used by
    # .env.example, app.yaml, and the sync job - the plain DOCUMENTS_TABLE /
    # EMBEDDINGS_TABLE that pydantic-settings would otherwise bind by default
    # are silently ignored env vars nobody sets, which once caused a probe
    # against a "custom" table name to resolve to the real table and drop it.
    documents_table: str = Field(default="weather_documents", validation_alias="WEATHER_DOCUMENTS_TABLE")
    embeddings_table: str = Field(default="weather_embeddings", validation_alias="WEATHER_EMBEDDINGS_TABLE")

    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 100

    # NWS client
    nws_base_url: str = "https://api.weather.gov"
    nws_user_agent: str = "weather-intelligence/1.0 (gabriel.bressan@talentify.io)"
    nws_max_workers: int = 4
    nws_requests_per_second: float = 5.0
    nws_alert_scope: str = "state"  # "state" or "point"
    default_locations: str = "Chicago, IL;Austin, TX;Miami, FL;Denver, CO"
    http_timeout: int = 30

    # Connection pool
    # db_pool_min defaults to db_pool_max (see _default_pool_min_to_pool_max
    # below) unless explicitly set: psycopg2's ThreadedConnectionPool only
    # returns a connection to its free list while len(pool) < minconn, and
    # otherwise closes it on putconn - a small minconn under concurrency
    # means a fresh TCP+auth handshake on nearly every borrow.
    db_pool_min: int = 1
    db_pool_max: int = 8

    # RAG / summarization
    rag_provider: str = "auto"  # "auto" | "databricks" | "anthropic" | "none"
    databricks_model_endpoint: str = "databricks-claude-sonnet-4-5"
    anthropic_model: str = "claude-opus-5"
    rag_max_tokens: int = 700
    rag_timeout: int = 30

    # Misc
    enable_benchmark: bool = True
    auto_create_tables: bool = True

    @property
    def embedding_dim(self) -> int:
        """Vector width for the configured embedding model.

        Mirrors the reference notebook's model -> dimension table. Unknown
        models fail loudly at settings construction rather than producing a
        silently mismatched VECTOR() column later.
        """
        match self.embedding_model:
            case "sentence-transformers/all-MiniLM-L6-v2" | "all-MiniLM-L6-v2":
                return 384
            case "sentence-transformers/all-MiniLM-L12-v2" | "all-MiniLM-L12-v2":
                return 384
            case "BAAI/bge-small-en-v1.5" | "bge-small-en-v1.5":
                return 384
            case "sentence-transformers/all-mpnet-base-v2" | "all-mpnet-base-v2":
                return 768
            case "BAAI/bge-base-en-v1.5" | "bge-base-en-v1.5":
                return 768
            case "BAAI/bge-large-en-v1.5" | "bge-large-en-v1.5":
                return 1024
            case _:
                raise ValueError(
                    f"Unknown embedding model {self.embedding_model!r}: no known "
                    "vector dimension. Add it to Settings.embedding_dim."
                )

    @property
    def default_location_list(self) -> list[str]:
        """default_locations split on ';', stripped, with empties dropped."""
        return [loc.strip() for loc in self.default_locations.split(";") if loc.strip()]

    @model_validator(mode="after")
    def _validate_embedding_model(self) -> Self:
        """Fail fast at construction time if embedding_model has no known dimension."""
        self.embedding_dim  # noqa: B018 - property access raises ValueError on unknown model
        return self

    @model_validator(mode="after")
    def _validate_chunk_params(self) -> Self:
        """Reject chunk settings that would blow up embeddings.py's chunker.

        chunk_size <= 0 yields one chunk per character; chunk_overlap >=
        chunk_size makes the chunker's step clamp to 1, so a single document
        can explode into thousands of near-duplicate chunks; a negative
        chunk_overlap opens gaps between windows, so most of the document is
        silently never embedded. All three are cheap to catch here, before
        any text is ever chunked.
        """
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if not (0 <= self.chunk_overlap < self.chunk_size):
            raise ValueError(
                "chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size, got "
                f"chunk_overlap={self.chunk_overlap}, chunk_size={self.chunk_size}"
            )
        return self

    @model_validator(mode="after")
    def _default_pool_min_to_pool_max(self) -> Self:
        """When db_pool_min is left at its default, pin it to db_pool_max.

        `model_fields_set` only contains fields that came from the
        environment/.env/explicit kwargs, not ones that fell back to their
        declared default - so this leaves an explicitly configured
        db_pool_min alone.
        """
        if "db_pool_min" not in self.model_fields_set:
            self.db_pool_min = self.db_pool_max
        return self


@lru_cache
def get_settings() -> Settings:
    """Process-wide singleton Settings instance."""
    return Settings()
