"""Unit and integration tests for lakebase.py.

Unit tests need no database and no network: `_resolve_url`, `_get_pool`, and
`get_connection` are exercised with fakes for `ThreadedConnectionPool`,
`databricks.sdk.WorkspaceClient`, and the pool itself. `lakebase._resolved_url`
and `lakebase._pool` are module-level caches, so every test resets them via
an autouse fixture instead of relying on test order.

Integration tests (`@pytest.mark.integration`) run `ensure_schema()` and
`run_query`/`run_write` against a real Postgres and are skipped unless
LAKEBASE_URL is set. They write only rows whose id/document_id is prefixed
`test:lakebase:` and delete exactly those rows in a fixture teardown, so
they never touch pre-existing data.
"""

import builtins
import json
import os
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import psycopg2
import pytest

import lakebase
from settings import get_settings

# --------------------------------------------------------------------------
# Shared fixtures
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_module_globals():
    """`_resolved_url`, `_pool`, and `_pool_semaphore` are process-wide
    caches; isolate tests."""
    lakebase._resolved_url = None
    lakebase._pool = None
    lakebase._pool_semaphore = None
    yield
    lakebase._resolved_url = None
    lakebase._pool = None
    lakebase._pool_semaphore = None


# --------------------------------------------------------------------------
# _validate_identifier
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "weather_documents",
        "weather_embeddings",
        "_leading_underscore",
        "a",
        "Table123",
        "CamelCase_ok",
    ],
)
def test_validate_identifier_accepts_legitimate_table_names(name):
    assert lakebase._validate_identifier(name) == name


# Cyrillic "e" (U+0435) and "a" (U+0430) look identical to ASCII e/a but are
# outside [A-Za-z]. Built with chr() (not pasted glyphs) so the source file
# stays plain ASCII and ruff's ambiguous-unicode check has nothing to flag.
_HOMOGLYPH_TABLE_NAME = "w" + chr(0x0435) + chr(0x0430) + "ther_documents"


@pytest.mark.parametrize(
    "name",
    [
        "weather; DROP TABLE x",
        "a b",
        '"quoted"',
        "tbl--",
        "",
        "3leading_digit",
        _HOMOGLYPH_TABLE_NAME,
        "table;--",
        "table/*comment*/",
        "table'",
    ],
)
def test_validate_identifier_rejects_injection_shaped_input(name):
    with pytest.raises(ValueError, match="Invalid identifier"):
        lakebase._validate_identifier(name)


def test_validate_identifier_accepts_a_name_at_the_63_byte_limit():
    """63 bytes is the longest identifier Postgres stores without truncating."""
    name = "w" * 63
    assert lakebase._validate_identifier(name) == name


@pytest.mark.parametrize("length", [64, 200])
def test_validate_identifier_rejects_names_over_the_63_byte_limit(length):
    """Postgres truncates identifiers past NAMEDATALEN-1 silently rather than
    erroring, so two long configured table names could pass the pattern check
    and then collide on the same truncated name. Refuse them up front."""
    name = "weather_" + "x" * (length - 8)
    assert len(name) == length
    with pytest.raises(ValueError, match="63-byte limit"):
        lakebase._validate_identifier(name)


def test_validate_identifier_length_bound_counts_bytes_not_characters():
    """The server truncates by byte, so a multi-byte name under 63 characters
    can still exceed the limit."""
    name = "w" + "é" * 40  # 41 characters, 81 bytes
    assert len(name) < 63 < len(name.encode("utf-8"))
    with pytest.raises(ValueError):
        lakebase._validate_identifier(name)


def test_validate_identifier_rejects_a_trailing_newline():
    """Regex `$` matches just before a trailing "\\n" as well as at the true
    end of string, so "weather_documents\\n" would pass a `$`-anchored
    pattern even though nothing can legitimately follow the newline. The
    pattern is anchored with `\\Z` specifically to close this off."""
    with pytest.raises(ValueError, match="Invalid identifier"):
        lakebase._validate_identifier("weather_documents\n")


def test_validate_identifier_still_rejects_a_trailing_newline_plus_payload():
    with pytest.raises(ValueError, match="Invalid identifier"):
        lakebase._validate_identifier("weather_documents\ndrop")


def test_validate_identifier_is_public():
    """Exported so lakebase.py's copy is the single allowlist every module
    that f-strings a configured table name should import, instead of
    reimplementing the pattern - `_validate_identifier` stays as an alias
    for existing call sites."""
    assert lakebase.validate_identifier is lakebase._validate_identifier
    assert lakebase.validate_identifier("weather_documents") == "weather_documents"


# --------------------------------------------------------------------------
# _resolve_url
# --------------------------------------------------------------------------


def test_resolve_url_lakebase_url_wins_and_sdk_is_not_imported(monkeypatch):
    fake_settings = SimpleNamespace(
        lakebase_url="postgresql://weather:weather@localhost:5432/weather",
        lakebase_secret_scope="database",
        lakebase_secret_key="lakebase-url",
    )
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "databricks" or name.startswith("databricks."):
            raise AssertionError(
                "databricks.sdk must not be imported when LAKEBASE_URL is set"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    assert lakebase._resolve_url() == fake_settings.lakebase_url


def test_resolve_url_falls_back_to_secret_scope_when_env_unset(monkeypatch):
    import databricks.sdk as db_sdk

    fake_settings = SimpleNamespace(
        lakebase_url=None,
        lakebase_secret_scope="database",
        lakebase_secret_key="lakebase-url",
    )
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)

    expected_url = "postgresql://role:pass@lakebase-host.example.com:5432/databricks_postgres"
    calls = []

    class FakeSecretsAPI:
        def get_secret(self, scope, key):
            calls.append((scope, key))
            import base64

            return SimpleNamespace(value=base64.b64encode(expected_url.encode()).decode())

    class FakeWorkspaceClient:
        def __init__(self):
            self.secrets = FakeSecretsAPI()

    monkeypatch.setattr(db_sdk, "WorkspaceClient", FakeWorkspaceClient)

    assert lakebase._resolve_url() == expected_url
    assert calls == [("database", "lakebase-url")]


def test_resolve_url_raises_lakebase_unavailable_naming_both_paths(monkeypatch):
    import databricks.sdk as db_sdk

    fake_settings = SimpleNamespace(
        lakebase_url=None,
        lakebase_secret_scope="database",
        lakebase_secret_key="lakebase-url",
    )
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)

    class ExplodingWorkspaceClient:
        def __init__(self):
            raise RuntimeError("no workspace auth configured")

    monkeypatch.setattr(db_sdk, "WorkspaceClient", ExplodingWorkspaceClient)

    with pytest.raises(lakebase.LakebaseUnavailable) as exc_info:
        lakebase._resolve_url()

    message = str(exc_info.value)
    assert "LAKEBASE_URL" in message
    assert "database" in message
    assert "lakebase-url" in message


def test_resolve_url_caches_after_first_success(monkeypatch):
    fake_settings = SimpleNamespace(
        lakebase_url="postgresql://weather:weather@localhost:5432/weather",
        lakebase_secret_scope="database",
        lakebase_secret_key="lakebase-url",
    )
    settings_calls = []

    def fake_get_settings():
        settings_calls.append(1)
        return fake_settings

    monkeypatch.setattr(lakebase, "get_settings", fake_get_settings)

    first = lakebase._resolve_url()
    second = lakebase._resolve_url()

    assert first == second == fake_settings.lakebase_url
    assert len(settings_calls) == 1  # second call hit the module-level cache


# --------------------------------------------------------------------------
# get_connection() contract
# --------------------------------------------------------------------------


def test_get_connection_returns_conn_to_pool_on_success(monkeypatch):
    fake_conn = MagicMock(name="conn")
    fake_pool = MagicMock(name="pool")
    fake_pool.getconn.return_value = fake_conn
    monkeypatch.setattr(lakebase, "_get_pool", lambda: fake_pool)

    with lakebase.get_connection() as conn:
        assert conn is fake_conn

    fake_pool.putconn.assert_called_once_with(fake_conn)
    fake_conn.rollback.assert_not_called()


def test_get_connection_rolls_back_before_returning_to_pool_on_exception(monkeypatch):
    manager = MagicMock()
    fake_conn = manager.conn
    fake_pool = manager.pool
    fake_pool.getconn.return_value = fake_conn
    monkeypatch.setattr(lakebase, "_get_pool", lambda: fake_pool)

    with pytest.raises(RuntimeError, match="boom"), lakebase.get_connection():
        raise RuntimeError("boom")

    fake_conn.rollback.assert_called_once()
    fake_pool.putconn.assert_called_once_with(fake_conn)

    # Order matters: a connection returned to the pool before rollback
    # poisons the next borrower with an open transaction.
    rollback_call = call.conn.rollback()
    putconn_call = call.pool.putconn(fake_conn)
    calls = manager.mock_calls
    assert calls.index(rollback_call) < calls.index(putconn_call)


# --------------------------------------------------------------------------
# get_connection() pool-exhaustion semaphore
#
# ThreadedConnectionPool.getconn() raises psycopg2.pool.PoolError
# immediately at maxconn rather than waiting, so get_connection() gates
# itself on a semaphore sized to db_pool_max: callers past that limit queue
# (up to _POOL_ACQUIRE_TIMEOUT_SECONDS) instead of failing outright. These
# fakes replace `_get_pool()` entirely - `getconn`/`putconn` behavior itself
# is already covered above, these tests are only about the semaphore gate.
# --------------------------------------------------------------------------


class _FakeConnPool:
    def __init__(self, raise_on_getconn: Exception | None = None):
        self._raise_on_getconn = raise_on_getconn
        self.getconn_calls = 0
        self.putconn_calls = 0

    def getconn(self):
        self.getconn_calls += 1
        if self._raise_on_getconn is not None:
            raise self._raise_on_getconn
        return MagicMock(name=f"conn-{self.getconn_calls}")

    def putconn(self, conn):
        self.putconn_calls += 1


def test_get_connection_queues_concurrent_callers_past_db_pool_max_instead_of_raising(
    monkeypatch,
):
    fake_settings = SimpleNamespace(db_pool_max=2)
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(lakebase, "_get_pool", lambda: _FakeConnPool())

    n_threads = 6
    max_concurrent = 0
    current = 0
    state_lock = threading.Lock()
    barrier = threading.Barrier(n_threads)
    errors: list[Exception] = []

    def worker():
        nonlocal max_concurrent, current
        barrier.wait()
        try:
            with lakebase.get_connection():
                with state_lock:
                    current += 1
                    max_concurrent = max(max_concurrent, current)
                time.sleep(0.05)
                with state_lock:
                    current -= 1
        except Exception as exc:  # pragma: no cover - would fail the assert below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert errors == []  # nobody got PoolError - all six queued instead of failing
    assert max_concurrent <= 2  # never more than db_pool_max held concurrently


def test_get_connection_releases_the_permit_when_the_connection_is_returned(monkeypatch):
    fake_settings = SimpleNamespace(db_pool_max=1)
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(lakebase, "_get_pool", lambda: _FakeConnPool())

    with lakebase.get_connection():
        pass

    semaphore = lakebase._get_pool_semaphore()
    # The single permit must be free again - acquiring it must not block.
    assert semaphore.acquire(timeout=0.1)
    semaphore.release()


def test_get_connection_releases_the_permit_when_getconn_itself_raises(monkeypatch):
    """The leak case: a permit held past a getconn() failure would
    eventually deadlock every future caller."""
    fake_settings = SimpleNamespace(db_pool_max=1)
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(
        lakebase, "_get_pool", lambda: _FakeConnPool(raise_on_getconn=RuntimeError("db down"))
    )

    with pytest.raises(RuntimeError, match="db down"), lakebase.get_connection():
        pass  # unreachable - getconn() raises before yield

    semaphore = lakebase._get_pool_semaphore()
    assert semaphore.acquire(timeout=0.1)  # not leaked - still acquirable
    semaphore.release()


def test_get_connection_raises_pool_error_when_no_permit_frees_up_in_time(monkeypatch):
    """Bounded wait, not an unbounded one: a caller that never gets a permit
    fails fast as a PoolError (mapped to 503 by app.py) rather than hanging
    a worker forever."""
    fake_settings = SimpleNamespace(db_pool_max=1)
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(lakebase, "_get_pool", lambda: _FakeConnPool())
    monkeypatch.setattr(lakebase, "_POOL_ACQUIRE_TIMEOUT_SECONDS", 0.05)

    semaphore = lakebase._get_pool_semaphore()
    semaphore.acquire()  # hold the only permit so nothing frees up
    try:
        start = time.monotonic()
        with pytest.raises(psycopg2.pool.PoolError, match="exhausted"):
            with lakebase.get_connection():
                pass
        assert time.monotonic() - start < 1.0  # failed fast, did not hang
    finally:
        semaphore.release()


# --------------------------------------------------------------------------
# Pool construction: lazy and thread-safe
# --------------------------------------------------------------------------


def test_pool_is_not_built_until_first_use(monkeypatch):
    build_calls = []

    class FakePool:
        def __init__(self, minconn, maxconn, dsn, cursor_factory=None):
            build_calls.append((minconn, maxconn, dsn))

    monkeypatch.setattr(lakebase, "ThreadedConnectionPool", FakePool)

    assert lakebase._pool is None
    assert build_calls == []  # importing/resetting the module never builds a pool


def test_pool_construction_is_thread_safe_single_pool_for_concurrent_first_callers(
    monkeypatch,
):
    fake_settings = SimpleNamespace(db_pool_min=1, db_pool_max=8)
    monkeypatch.setattr(lakebase, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(lakebase, "_resolve_url", lambda: "postgresql://fake/db")

    build_calls = []

    class FakePool:
        def __init__(self, minconn, maxconn, dsn, cursor_factory=None):
            # Widen the race window so the lock is actually exercised instead
            # of the test passing by GIL-scheduling luck.
            time.sleep(0.01)
            build_calls.append((minconn, maxconn, dsn))

    monkeypatch.setattr(lakebase, "ThreadedConnectionPool", FakePool)

    n_threads = 16
    barrier = threading.Barrier(n_threads)
    results: list[object] = []
    results_lock = threading.Lock()

    def worker():
        barrier.wait()
        pool = lakebase._get_pool()
        with results_lock:
            results.append(pool)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(build_calls) == 1
    assert len(results) == n_threads
    assert len({id(p) for p in results}) == 1


# --------------------------------------------------------------------------
# ensure_schema() advisory lock
#
# `CREATE TABLE IF NOT EXISTS` is not race-safe in Postgres: concurrent
# processes can both pass the existence check and then collide, one raising
# UniqueViolation. ensure_schema() wraps its DDL in a session-level
# pg_advisory_lock/pg_advisory_unlock pair to serialize it across processes.
# These tests fake `get_connection` itself (rather than the pool underneath
# it) so they can inspect the exact SQL issued on the connection, in order.
# --------------------------------------------------------------------------


class _FakeSchemaCursor:
    """Records every `execute()` call; can raise on the DDL statement to
    exercise ensure_schema()'s failure path."""

    def __init__(self, raise_on_ddl: Exception | None = None):
        self.execute_calls: list[tuple[str, tuple | dict | None]] = []
        self._raise_on_ddl = raise_on_ddl

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def execute(self, sql, params=None):
        self.execute_calls.append((sql, params))
        if self._raise_on_ddl is not None and "CREATE TABLE" in sql:
            raise self._raise_on_ddl


class _FakeSchemaConn:
    def __init__(self, cursor: _FakeSchemaCursor):
        self._cursor = cursor
        self.commit_calls = 0
        self.rollback_calls = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commit_calls += 1

    def rollback(self):
        self.rollback_calls += 1


def _fake_ensure_schema_settings() -> SimpleNamespace:
    return SimpleNamespace(
        documents_table="weather_documents",
        embeddings_table="weather_embeddings",
        embedding_dim=384,
    )


def _sql_calls(cursor: _FakeSchemaCursor) -> list[str]:
    return [sql for sql, _params in cursor.execute_calls]


def test_ensure_schema_wraps_the_ddl_in_an_advisory_lock(monkeypatch):
    monkeypatch.setattr(lakebase, "get_settings", _fake_ensure_schema_settings)

    cursor = _FakeSchemaCursor()
    conn = _FakeSchemaConn(cursor)
    monkeypatch.setattr(lakebase, "get_connection", lambda: _yield_conn(conn))

    lakebase.ensure_schema()

    sqls = _sql_calls(cursor)
    lock_idx = next(i for i, sql in enumerate(sqls) if "pg_advisory_lock" in sql)
    ddl_idx = next(i for i, sql in enumerate(sqls) if "CREATE TABLE" in sql)
    unlock_idx = next(i for i, sql in enumerate(sqls) if "pg_advisory_unlock" in sql)

    assert lock_idx < ddl_idx < unlock_idx

    lock_key = cursor.execute_calls[lock_idx][1]
    unlock_key = cursor.execute_calls[unlock_idx][1]
    assert lock_key == (lakebase._SCHEMA_DDL_LOCK_KEY,)
    assert unlock_key == (lakebase._SCHEMA_DDL_LOCK_KEY,)


def test_ensure_schema_releases_the_advisory_lock_even_if_the_ddl_fails(monkeypatch):
    """A held session-level lock would block every future ensure_schema()
    call on this process, so the unlock must run on the failure path too."""
    monkeypatch.setattr(lakebase, "get_settings", _fake_ensure_schema_settings)

    cursor = _FakeSchemaCursor(raise_on_ddl=RuntimeError("boom"))
    conn = _FakeSchemaConn(cursor)
    monkeypatch.setattr(lakebase, "get_connection", lambda: _yield_conn(conn))

    with pytest.raises(RuntimeError, match="boom"):
        lakebase.ensure_schema()

    sqls = _sql_calls(cursor)
    assert any("pg_advisory_lock" in sql for sql in sqls)
    assert any("pg_advisory_unlock" in sql for sql in sqls)
    # Rolled back before the unlock statement, or the aborted transaction
    # would make the unlock itself fail and leave the lock held.
    assert conn.rollback_calls == 1


@contextmanager
def _yield_conn(conn):
    yield conn


# --------------------------------------------------------------------------
# Integration tests: require a reachable Postgres
# --------------------------------------------------------------------------

requires_lakebase = pytest.mark.skipif(
    not os.environ.get("LAKEBASE_URL"),
    reason="LAKEBASE_URL not set; skipping integration tests against a live Postgres",
)


@pytest.fixture
def cleanup_test_rows():
    """Delete only rows this test suite created (id/document_id prefixed
    `test:lakebase:`), regardless of pass/fail, so the pre-existing sync/embed
    data in the live database is never touched."""
    settings = get_settings()
    docs_table = lakebase._validate_identifier(settings.documents_table)
    embeddings_table = lakebase._validate_identifier(settings.embeddings_table)
    yield
    lakebase.run_write(
        f"DELETE FROM {embeddings_table} WHERE document_id LIKE 'test:lakebase:%'"
    )
    lakebase.run_write(f"DELETE FROM {docs_table} WHERE id LIKE 'test:lakebase:%'")


@pytest.mark.integration
@requires_lakebase
def test_ensure_schema_is_idempotent_and_creates_expected_objects():
    lakebase.ensure_schema()
    lakebase.ensure_schema()  # must not raise the second time

    settings = get_settings()
    docs_table = settings.documents_table
    embeddings_table = settings.embeddings_table

    extension_rows = lakebase.run_query(
        "SELECT extname FROM pg_extension WHERE extname = 'vector'"
    )
    assert len(extension_rows) == 1

    table_rows = lakebase.run_query(
        "SELECT table_name FROM information_schema.tables WHERE table_name = ANY(%s)",
        ([docs_table, embeddings_table],),
    )
    assert {row["table_name"] for row in table_rows} == {docs_table, embeddings_table}

    index_rows = lakebase.run_query(
        "SELECT indexname FROM pg_indexes WHERE tablename = %s", (embeddings_table,)
    )
    index_names = {row["indexname"] for row in index_rows}
    assert f"idx_{embeddings_table}_hnsw" in index_names

    unique_columns = lakebase.run_query(
        """
        SELECT kcu.column_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        WHERE tc.table_name = %s AND tc.constraint_type = 'UNIQUE'
        ORDER BY kcu.ordinal_position
        """,
        (embeddings_table,),
    )
    assert [row["column_name"] for row in unique_columns] == ["document_id", "chunk_index"]


@pytest.mark.integration
@requires_lakebase
def test_run_query_and_run_write_roundtrip_and_healthcheck(cleanup_test_rows):
    lakebase.ensure_schema()
    settings = get_settings()
    docs_table = lakebase._validate_identifier(settings.documents_table)

    doc_id = "test:lakebase:roundtrip"
    payload = json.dumps({"source": "test_lakebase"})

    affected = lakebase.run_write(
        f"""
        INSERT INTO {docs_table}
            (id, location, source_type, narrative_text, payload, content_hash)
        VALUES (%s, %s, %s, %s, %s::jsonb, %s)
        ON CONFLICT (id) DO NOTHING
        """,
        (doc_id, "Test City, TS", "alert", "roundtrip narrative", payload, "deadbeef"),
    )
    assert affected == 1

    rows = lakebase.run_query(
        f"SELECT id, location FROM {docs_table} WHERE id = %s", (doc_id,)
    )
    assert rows == [{"id": doc_id, "location": "Test City, TS"}]

    assert lakebase.healthcheck() is True
