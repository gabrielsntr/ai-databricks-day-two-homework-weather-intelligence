"""Unit tests for settings.py.

No database and no network. Every test builds `Settings` directly with
`_env_file=None` so it never reads a local .env, and drives configuration
purely through constructor kwargs or `monkeypatch.setenv` - this keeps tests
isolated from each other and from whatever the developer's shell happens to
export. `lakebase_url` is always supplied so tests never depend on (or
trip over) real Databricks secret-scope resolution.
"""

import pydantic
import pytest

from settings import Settings

_BASE_KWARGS = {"_env_file": None, "lakebase_url": "postgresql://weather:weather@localhost:5432/weather"}


# --------------------------------------------------------------------------
# WEATHER_DOCUMENTS_TABLE / WEATHER_EMBEDDINGS_TABLE
#
# Regression test for the defect that dropped the live weather_embeddings
# table: documents_table/embeddings_table used to bind the unprefixed
# DOCUMENTS_TABLE/EMBEDDINGS_TABLE env vars, which nothing sets, so the
# WEATHER_-prefixed names documented everywhere (.env.example, app.yaml, the
# sync job) were silently ignored and the field always resolved to its
# default - masking the bug until a probe with a *different* custom name
# still landed on the real table.
# --------------------------------------------------------------------------


def test_weather_prefixed_table_env_vars_are_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_DOCUMENTS_TABLE", "custom_docs")
    monkeypatch.setenv("WEATHER_EMBEDDINGS_TABLE", "custom_embeddings")

    settings = Settings(**_BASE_KWARGS)

    assert settings.documents_table == "custom_docs"
    assert settings.embeddings_table == "custom_embeddings"


def test_unprefixed_table_env_vars_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bug this guards against: DOCUMENTS_TABLE/EMBEDDINGS_TABLE (no
    WEATHER_ prefix) must NOT resolve to anything - only the documented
    WEATHER_-prefixed names are authoritative."""
    monkeypatch.setenv("DOCUMENTS_TABLE", "should_be_ignored_docs")
    monkeypatch.setenv("EMBEDDINGS_TABLE", "should_be_ignored_embeddings")

    settings = Settings(**_BASE_KWARGS)

    assert settings.documents_table == "weather_documents"
    assert settings.embeddings_table == "weather_embeddings"


def test_table_names_default_when_unset() -> None:
    settings = Settings(**_BASE_KWARGS)

    assert settings.documents_table == "weather_documents"
    assert settings.embeddings_table == "weather_embeddings"


# --------------------------------------------------------------------------
# chunk_size / chunk_overlap validation
# --------------------------------------------------------------------------


def test_chunk_params_accepts_documented_defaults() -> None:
    settings = Settings(**_BASE_KWARGS, chunk_size=800, chunk_overlap=100)

    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 100


@pytest.mark.parametrize("chunk_size,chunk_overlap", [(800, 800), (100, 500)])
def test_chunk_params_rejects_overlap_at_or_above_size(chunk_size, chunk_overlap) -> None:
    """overlap >= size clamps the chunker's step to 1, so a single document
    can explode into thousands of near-duplicate chunks."""
    with pytest.raises(pydantic.ValidationError, match="chunk_overlap"):
        Settings(**_BASE_KWARGS, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_chunk_params_rejects_negative_overlap() -> None:
    """A negative overlap opens gaps between chunk windows, so most of a
    document is silently never embedded."""
    with pytest.raises(pydantic.ValidationError, match="chunk_overlap"):
        Settings(**_BASE_KWARGS, chunk_size=800, chunk_overlap=-1)


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_chunk_params_rejects_non_positive_chunk_size(chunk_size) -> None:
    """chunk_size <= 0 yields one chunk per character."""
    with pytest.raises(pydantic.ValidationError, match="chunk_size"):
        Settings(**_BASE_KWARGS, chunk_size=chunk_size, chunk_overlap=0)


def test_chunk_params_error_message_names_the_offending_values() -> None:
    with pytest.raises(pydantic.ValidationError, match="chunk_overlap=800, chunk_size=800"):
        Settings(**_BASE_KWARGS, chunk_size=800, chunk_overlap=800)


# --------------------------------------------------------------------------
# db_pool_min defaults to db_pool_max
#
# psycopg2's ThreadedConnectionPool.putconn only returns a connection to the
# free list while len(pool) < minconn - otherwise it closes it, so a small
# minconn under concurrency means a fresh TCP+auth handshake on nearly every
# borrow. Defaulting minconn to maxconn avoids that churn out of the box.
# --------------------------------------------------------------------------


def test_db_pool_min_defaults_to_db_pool_max() -> None:
    settings = Settings(**_BASE_KWARGS)

    assert settings.db_pool_min == settings.db_pool_max == 8


def test_db_pool_min_follows_db_pool_max_when_only_max_is_set() -> None:
    settings = Settings(**_BASE_KWARGS, db_pool_max=20)

    assert settings.db_pool_min == 20
    assert settings.db_pool_max == 20


def test_db_pool_min_explicit_value_is_preserved() -> None:
    settings = Settings(**_BASE_KWARGS, db_pool_max=20, db_pool_min=3)

    assert settings.db_pool_min == 3
    assert settings.db_pool_max == 20


def test_db_pool_min_from_env_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DB_POOL_MAX", "20")
    monkeypatch.setenv("DB_POOL_MIN", "2")

    settings = Settings(**_BASE_KWARGS)

    assert settings.db_pool_min == 2
    assert settings.db_pool_max == 20
