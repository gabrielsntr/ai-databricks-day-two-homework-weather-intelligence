"""Lakebase (Databricks-managed Postgres) connection pooling and schema DDL.

Same code path for local Docker Postgres and Databricks Lakebase - only the
resolved connection URL differs. LAKEBASE_URL wins when set (local dev,
CI); otherwise the URL is fetched lazily from a Databricks secret scope, so
importing this module never requires the Databricks SDK or a workspace
connection to be available.
"""

import base64
import logging
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool

from settings import get_settings

logger = logging.getLogger(__name__)

# \Z (not $) so a trailing newline can't sneak an identifier past the
# pattern: $ matches immediately before a trailing "\n" as well as at the
# true end of string, so "weather_documents\n" would otherwise pass.
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

# Postgres NAMEDATALEN is 64, giving a 63-byte usable identifier length. Longer
# names are truncated silently, not rejected.
_MAX_IDENT_BYTES = 63

_resolved_url: str | None = None
_resolve_lock = threading.Lock()

_pool: ThreadedConnectionPool | None = None
_pool_lock = threading.Lock()

# Gates get_connection() at db_pool_max. ThreadedConnectionPool.getconn()
# raises psycopg2.pool.PoolError immediately at maxconn instead of waiting,
# so without this a burst of callers past db_pool_max fails outright rather
# than queuing - FastAPI alone runs sync handlers on a 40-slot threadpool
# against a default db_pool_max of 8. Lazily created by
# _get_pool_semaphore(), sized from settings.db_pool_max.
_pool_semaphore: threading.Semaphore | None = None

# How long a caller waits for a permit before giving up. Bounded, not
# infinite: an unbounded wait would convert a burst into a hung worker,
# which is worse than the PoolError it replaces. The caller still gets a
# fast, honest failure - just after smoothing over a brief spike instead of
# rejecting it immediately.
_POOL_ACQUIRE_TIMEOUT_SECONDS = 5.0

# Arbitrary fixed key for the session-level advisory lock ensure_schema()
# takes around its DDL. Any int8 works as long as every process racing
# ensure_schema() uses the same constant - it need not mean anything to
# Postgres, it just has to not collide with another lock this app takes
# (there are none today).
_SCHEMA_DDL_LOCK_KEY = 587_234_119


class LakebaseUnavailable(RuntimeError):
    """Raised when no usable Lakebase connection URL could be resolved."""


def _resolve_url() -> str:
    """Resolve the Lakebase connection URL.

    LAKEBASE_URL wins when set. Otherwise fetch and base64-decode the URL
    from the configured Databricks secret scope/key, importing the SDK
    lazily so local development never needs it installed or authenticated.
    The resolved URL is cached in a module global after the first success.
    """
    global _resolved_url

    if _resolved_url is not None:
        return _resolved_url

    with _resolve_lock:
        if _resolved_url is not None:
            return _resolved_url

        settings = get_settings()

        if settings.lakebase_url:
            _resolved_url = settings.lakebase_url
            return _resolved_url

        try:
            from databricks.sdk import WorkspaceClient

            client = WorkspaceClient()
            secret = client.secrets.get_secret(
                scope=settings.lakebase_secret_scope, key=settings.lakebase_secret_key
            )
            _resolved_url = base64.b64decode(secret.value).decode("utf-8")
            return _resolved_url
        except Exception as exc:
            raise LakebaseUnavailable(
                "No usable Lakebase connection: LAKEBASE_URL is not set, and "
                f"fetching secret '{settings.lakebase_secret_scope}/"
                f"{settings.lakebase_secret_key}' from Databricks failed: {exc}"
            ) from exc


def _get_pool() -> ThreadedConnectionPool:
    """Return the process-wide connection pool, creating it on first use."""
    global _pool

    if _pool is not None:
        return _pool

    with _pool_lock:
        if _pool is not None:
            return _pool

        settings = get_settings()
        dsn = _resolve_url()
        _pool = ThreadedConnectionPool(
            settings.db_pool_min,
            settings.db_pool_max,
            dsn,
            cursor_factory=RealDictCursor,
        )
        return _pool


def _get_pool_semaphore() -> threading.Semaphore:
    """Return the process-wide pool-access semaphore, creating it on first use.

    Sized to db_pool_max independently of `_get_pool()` (its own lock, its
    own lazy init) so the two stay decoupled - a caller that swaps out the
    pool (e.g. tests faking `_get_pool`) doesn't also need to fake this.
    """
    global _pool_semaphore

    if _pool_semaphore is not None:
        return _pool_semaphore

    with _pool_lock:
        if _pool_semaphore is not None:
            return _pool_semaphore

        settings = get_settings()
        _pool_semaphore = threading.Semaphore(settings.db_pool_max)
        return _pool_semaphore


@contextmanager
def get_connection() -> Iterator[psycopg2.extensions.connection]:
    """Borrow a connection from the pool.

    Gated on a semaphore sized to db_pool_max so a caller past that limit
    queues (up to `_POOL_ACQUIRE_TIMEOUT_SECONDS`) instead of `getconn()`
    raising PoolError outright - ThreadedConnectionPool.getconn() raises
    immediately at maxconn rather than waiting. The permit is released on
    every exit path, including when `getconn()` itself raises, because a
    leaked permit would eventually deadlock every future caller.

    Rolls back on exception before re-raising, so a poisoned mid-transaction
    connection is never returned to the pool healthy-looking. Always
    returns the connection to the pool in `finally`.
    """
    pool = _get_pool()
    semaphore = _get_pool_semaphore()

    if not semaphore.acquire(timeout=_POOL_ACQUIRE_TIMEOUT_SECONDS):
        raise psycopg2.pool.PoolError(
            "connection pool exhausted: no permit available within "
            f"{_POOL_ACQUIRE_TIMEOUT_SECONDS}s"
        )

    try:
        conn = pool.getconn()
    except Exception:
        semaphore.release()
        raise

    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)
        semaphore.release()


def run_query(sql: str, params: tuple | dict | None = None) -> list[dict]:
    """Run a read query and return rows as a list of dicts."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def run_write(sql: str, params: tuple | dict | None = None) -> int:
    """Run an INSERT/UPDATE/DELETE, commit, and return the affected row count."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        conn.commit()
        return cur.rowcount


def close_pool() -> None:
    """Close all pooled connections. Call from the FastAPI lifespan shutdown."""
    global _pool, _pool_semaphore

    with _pool_lock:
        if _pool is not None:
            _pool.closeall()
            _pool = None
            _pool_semaphore = None


def healthcheck() -> bool:
    """Return True if a trivial query against the pool succeeds."""
    try:
        rows = run_query("SELECT 1 AS ok")
        return bool(rows) and rows[0]["ok"] == 1
    except Exception:
        logger.warning("Lakebase healthcheck failed", exc_info=True)
        return False


def validate_identifier(name: str) -> str:
    """Validate a table name against the identifier allowlist before f-string interpolation.

    Two separate checks. The pattern blocks anything that could break out of an
    identifier position. The length bound exists because Postgres silently
    truncates identifiers at NAMEDATALEN-1 (63 bytes) rather than erroring, so
    two distinct configured table names could pass the pattern and then collide
    on the same truncated name - a confusing failure we would rather refuse up
    front. The bound is on encoded bytes, not characters, since the server
    truncates by byte.

    Public: this is the one allowlist every module that f-strings a
    configured table name into DDL/SQL should import, rather than
    reimplementing the pattern - a copy-pasted allowlist is exactly how two
    call sites went unvalidated before this was consolidated.
    """
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid identifier for SQL interpolation: {name!r}")
    if len(name.encode("utf-8")) > _MAX_IDENT_BYTES:
        raise ValueError(
            f"Identifier exceeds Postgres' {_MAX_IDENT_BYTES}-byte limit and would be "
            f"silently truncated: {name!r}"
        )
    return name


# Kept for existing call sites/tests within this module; new code should
# prefer the public name above.
_validate_identifier = validate_identifier


def ensure_schema() -> None:
    """Create the weather_documents / weather_embeddings tables and indexes if absent.

    Idempotent - safe to call on every app startup. Table names are drawn
    from settings and validated against _IDENT_RE before being f-strung into
    DDL, since psycopg2 cannot parameterize identifiers. The vector column
    width comes from settings.embedding_dim, also f-strung in (an int, not
    user input).

    `CREATE TABLE IF NOT EXISTS` is not race-safe in Postgres: concurrent
    processes can both pass the existence check and then collide creating
    the same pg_type/pg_class row, one of them raising UniqueViolation. That
    happens routinely with multiple uvicorn workers or a scaled Databricks
    App all calling this on startup. A session-level advisory lock
    serializes the DDL across processes so only one of them ever runs it at
    a time - the losers simply wait, then find everything already there.
    """
    settings = get_settings()
    documents_table = validate_identifier(settings.documents_table)
    embeddings_table = validate_identifier(settings.embeddings_table)
    embedding_dim = settings.embedding_dim

    ddl = f"""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS {documents_table} (
        id             TEXT PRIMARY KEY,
        location       TEXT NOT NULL,
        latitude       DOUBLE PRECISION,
        longitude      DOUBLE PRECISION,
        state          TEXT,
        office         TEXT,
        source_type    TEXT NOT NULL,
        event          TEXT,
        headline       TEXT,
        narrative_text TEXT NOT NULL,
        severity       TEXT,
        urgency        TEXT,
        certainty      TEXT,
        issued_at      TIMESTAMPTZ,
        effective_at   TIMESTAMPTZ,
        expires_at     TIMESTAMPTZ,
        payload        JSONB NOT NULL,
        content_hash   TEXT NOT NULL,
        synced_at      TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    CREATE INDEX IF NOT EXISTS idx_{documents_table}_source_type ON {documents_table} (source_type);
    CREATE INDEX IF NOT EXISTS idx_{documents_table}_location    ON {documents_table} (location);
    CREATE INDEX IF NOT EXISTS idx_{documents_table}_issued_at   ON {documents_table} (issued_at DESC);

    CREATE TABLE IF NOT EXISTS {embeddings_table} (
        id           TEXT PRIMARY KEY,
        document_id  TEXT NOT NULL REFERENCES {documents_table}(id) ON DELETE CASCADE,
        chunk_index  INT NOT NULL,
        chunk_text   TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        embedding    VECTOR({embedding_dim}) NOT NULL,
        model_name   TEXT NOT NULL,
        created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (document_id, chunk_index)
    );
    CREATE INDEX IF NOT EXISTS idx_{embeddings_table}_hnsw
        ON {embeddings_table} USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX IF NOT EXISTS idx_{embeddings_table}_document_id
        ON {embeddings_table} (document_id);
    """

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(%s)", (_SCHEMA_DDL_LOCK_KEY,))
        try:
            cur.execute(ddl)
            conn.commit()
        except Exception:
            # Roll back first: pg_advisory_unlock is still just a SQL
            # statement, and a failed DDL statement leaves the transaction
            # aborted, so the unlock below would itself fail (and leave the
            # session-level lock held) unless we clear that state first.
            conn.rollback()
            raise
        finally:
            # Session-level (not pg_advisory_xact_lock), so it survives the
            # commit/rollback above and must be released explicitly here -
            # otherwise it would hold until this pooled connection closes,
            # blocking every future ensure_schema() call on this process.
            cur.execute("SELECT pg_advisory_unlock(%s)", (_SCHEMA_DDL_LOCK_KEY,))
            conn.commit()
