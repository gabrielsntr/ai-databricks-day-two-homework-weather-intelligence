"""Shared pytest fixtures for the API test suite.

Unit tests run with no database and no network: `lakebase` and `embeddings`
are monkeypatched at the module level before `app` is imported, so FastAPI's
lifespan never touches Postgres or downloads/loads the sentence-transformers
model. Route handlers import these modules by name (`import lakebase`,
`import embeddings`) rather than importing individual functions, so
patching the module attributes here is visible everywhere they're used.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


class _FakeCursor:
    """Stands in for a psycopg2 cursor. `execute` routes SELECTs through the
    same `query_handler` `run_query` uses, so a test only has to configure
    one thing regardless of whether the code path goes through
    `lakebase.run_query` or `lakebase.get_connection()` + a raw cursor (as
    routers/weather.py's search does, to scope `SET LOCAL`). Non-SELECT
    statements (the `SET LOCAL ...` itself) are no-ops.
    """

    def __init__(self, fake: FakeLakebase) -> None:
        self._fake = fake
        self._rows: list[dict] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def execute(self, sql: str, params: dict | tuple | None = None) -> None:
        if sql.strip().upper().startswith("SET "):
            return
        self._rows = self._fake.run_query(sql, params)

    def fetchall(self) -> list[dict]:
        return self._rows


class _FakeConnection:
    def __init__(self, fake: FakeLakebase) -> None:
        self._fake = fake

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._fake)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None


class FakeLakebase:
    """In-memory stand-in for lakebase.py.

    `run_query` is driven by a caller-supplied handler so each test can
    return whatever rows it needs (empty results, a fixed set of hits,
    etc.) without a real Postgres connection.
    """

    def __init__(self) -> None:
        self.query_handler: Callable[[str, dict | tuple | None], list[dict]] | None = None
        self.healthy = True
        self.write_calls: list[tuple[str, Any]] = []

    def run_query(self, sql: str, params: dict | tuple | None = None) -> list[dict]:
        if self.query_handler is not None:
            return self.query_handler(sql, params)
        return []

    def run_write(self, sql: str, params: dict | tuple | None = None) -> int:
        self.write_calls.append((sql, params))
        return 0

    def healthcheck(self) -> bool:
        return self.healthy

    def ensure_schema(self) -> None:
        return None

    def close_pool(self) -> None:
        return None

    @contextmanager
    def get_connection(self) -> Iterator[_FakeConnection]:
        yield _FakeConnection(self)


@pytest.fixture
def fake_lakebase(monkeypatch: pytest.MonkeyPatch) -> FakeLakebase:
    """Monkeypatch the `lakebase` module with an in-memory fake.

    Patches the module object shared by app.py and routers/*.py so every
    `lakebase.run_query(...)` / `lakebase.get_connection(...)` call in the
    app hits the fake, not Postgres.
    """
    fake = FakeLakebase()
    import lakebase as lakebase_module

    monkeypatch.setattr(lakebase_module, "run_query", fake.run_query)
    monkeypatch.setattr(lakebase_module, "run_write", fake.run_write)
    monkeypatch.setattr(lakebase_module, "healthcheck", fake.healthcheck)
    monkeypatch.setattr(lakebase_module, "ensure_schema", fake.ensure_schema)
    monkeypatch.setattr(lakebase_module, "close_pool", fake.close_pool)
    monkeypatch.setattr(lakebase_module, "get_connection", fake.get_connection)
    return fake


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Monkeypatch the `embeddings` module so no model is ever loaded.

    `embed_query` returns a fixed-length zero vector; `to_pgvector` uses the
    real formatting logic (pure string formatting, no model needed).
    """
    import embeddings as embeddings_module

    fake_model = MagicMock(name="fake_sentence_transformer")
    monkeypatch.setattr(embeddings_module, "get_model", lambda: fake_model)
    monkeypatch.setattr(embeddings_module, "warmup", lambda: None)
    monkeypatch.setattr(embeddings_module, "embed_query", lambda text: [0.0] * 384)
    monkeypatch.setattr(
        embeddings_module, "embed_texts", lambda texts, batch_size=32: [[0.0] * 384 for _ in texts]
    )
    return fake_model


@pytest.fixture
def client(fake_lakebase: FakeLakebase, fake_embeddings: MagicMock) -> TestClient:
    """A TestClient over the real app, with lakebase and embeddings faked out
    so the lifespan and every route run with no database and no network.

    `raise_server_exceptions=False` matters for more than convenience. By
    default TestClient re-raises an unhandled exception instead of letting it
    reach the app's catch-all handler, so a test asserting on the 500 body
    would never see one - it would just see the exception. That default hides
    exactly the behaviour we care about here: that the generic handler does
    not echo internal detail (row contents, connection strings, table names)
    to the client. Verified against a real uvicorn server, which returns
    {"error": "Internal server error", "type": "<ExceptionClass>"}; this
    setting makes TestClient agree with that instead of short-circuiting.
    """
    from app import app

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
