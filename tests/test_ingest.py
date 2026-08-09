"""Unit tests for ingest_weather_embeddings.py. No database, no network.

Two layers, matching the two things a reviewer needs to trust:

- `_purge_and_insert` (the only function that issues a DELETE or an INSERT)
  is exercised against a fake `lakebase.get_connection()` - only
  `lakebase._get_pool` is monkeypatched, so the real `get_connection`
  context manager (commit/rollback/putconn ordering) runs unmodified, same
  as tests/test_lakebase.py's own convention. This proves the DELETE is
  scoped to exactly the batch's document IDs (never the whole table) and
  that a failure between DELETE and INSERT rolls back instead of leaving
  the batch purged with nothing written back.

- `run_embedding_pass` orchestration (dry_run gating, limit propagation,
  per-batch commit independence) is exercised with the module's own
  private helpers (`_select_pending_document_ids`, `_fetch_documents`,
  `_count_existing_chunks`, `_purge_and_insert`) monkeypatched directly,
  since those are the module's only points of contact with the database.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import embeddings
import ingest_weather_embeddings as ingest
import lakebase

# --------------------------------------------------------------------------
# _batched
# --------------------------------------------------------------------------


def test_batched_splits_into_fixed_size_groups():
    assert list(ingest._batched(["a", "b", "c", "d", "e"], 2)) == [["a", "b"], ["c", "d"], ["e"]]


def test_batched_empty_input_yields_nothing():
    assert list(ingest._batched([], 5)) == []


# --------------------------------------------------------------------------
# _purge_and_insert - fake lakebase.get_connection via a fake pool, same
# convention as tests/test_lakebase.py: only _get_pool is faked, so the real
# get_connection() commit/rollback/putconn logic runs unmodified.
# --------------------------------------------------------------------------


class _FakeChunksState:
    """Durable (post-commit) chunk counts per document_id, plus commit/rollback counters."""

    def __init__(self, initial: dict[str, int]):
        self.confirmed = dict(initial)
        self.commits = 0
        self.rollbacks = 0


class _FakeCursor:
    def __init__(self, conn: _FakeConnection):
        self.conn = conn
        self.rowcount = 0

    def execute(self, sql: str, params=None) -> None:
        normalized = " ".join(sql.split()).upper()
        assert normalized.startswith("DELETE FROM"), f"unexpected direct execute: {sql!r}"
        ids = params[0] if params else []
        self.conn.staged_delete_ids = list(ids)
        self.rowcount = sum(self.conn.state.confirmed.get(i, 0) for i in ids)

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeConnection:
    def __init__(self, state: _FakeChunksState):
        self.state = state
        self.staged_delete_ids: list[str] | None = None
        self.staged_insert_rows: list[tuple] | None = None
        self.committed = False
        self.rolled_back = False

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.committed = True
        for doc_id in self.staged_delete_ids or []:
            self.state.confirmed[doc_id] = 0
        for row in self.staged_insert_rows or []:
            document_id = row[1]
            self.state.confirmed[document_id] = self.state.confirmed.get(document_id, 0) + 1
        self.state.commits += 1

    def rollback(self) -> None:
        self.rolled_back = True
        self.state.rollbacks += 1


class _FakePool:
    def __init__(self, conn: _FakeConnection):
        self._conn = conn
        self.putconn_calls = 0

    def getconn(self):
        return self._conn

    def putconn(self, conn) -> None:
        self.putconn_calls += 1


@pytest.fixture
def fake_pool(monkeypatch):
    """Install a fake connection pool and return (state, connection) for assertions."""

    def _install(initial_counts: dict[str, int]):
        state = _FakeChunksState(initial_counts)
        conn = _FakeConnection(state)
        pool = _FakePool(conn)
        monkeypatch.setattr(lakebase, "_get_pool", lambda: pool)
        return state, conn, pool

    return _install


def _row(document_id: str, chunk_index: int = 0) -> tuple:
    return (f"{document_id}::{chunk_index}", document_id, chunk_index, "text", "hash", "[0.0]", "model")


def test_purge_and_insert_scopes_delete_to_batch_and_leaves_other_docs_alone(monkeypatch, fake_pool):
    state, conn, pool = fake_pool({"a": 2, "b": 1, "c": 5})
    monkeypatch.setattr(
        ingest, "execute_values", lambda cur, sql, rows, template=None, page_size=100: setattr(
            cur.conn, "staged_insert_rows", list(rows)
        )
    )

    deleted = ingest._purge_and_insert("weather_embeddings", ["a", "b"], [_row("a")])

    assert deleted == 3  # 2 (a) + 1 (b), never touching c's 5
    assert state.confirmed == {"a": 1, "b": 0, "c": 5}  # c is untouched - the delete was scoped
    assert state.commits == 1
    assert conn.committed is True
    assert conn.rolled_back is False
    assert pool.putconn_calls == 1


def test_purge_and_insert_rolls_back_on_insert_failure_leaving_state_unchanged(monkeypatch, fake_pool):
    state, conn, pool = fake_pool({"a": 2, "b": 1, "c": 5})

    def _boom(cur, sql, rows, template=None, page_size=100):
        raise RuntimeError("insert failed")

    monkeypatch.setattr(ingest, "execute_values", _boom)

    with pytest.raises(RuntimeError, match="insert failed"):
        ingest._purge_and_insert("weather_embeddings", ["a", "b"], [_row("a")])

    # Nothing durable changed: the staged DELETE was never committed.
    assert state.confirmed == {"a": 2, "b": 1, "c": 5}
    assert state.commits == 0
    assert state.rollbacks == 1
    assert conn.committed is False
    assert conn.rolled_back is True
    assert pool.putconn_calls == 1  # still returned to the pool


# --------------------------------------------------------------------------
# run_embedding_pass orchestration - the module's DB helpers are monkeypatched
# directly, since they're its only points of contact with lakebase.
# --------------------------------------------------------------------------


def _doc(doc_id: str) -> dict:
    return {
        "id": doc_id,
        "content_hash": f"hash-{doc_id}",
        "narrative_text": f"narrative for {doc_id}",
        "source_type": "alert",
        "location": "Chicago, IL",
    }


@pytest.fixture(autouse=True)
def _fake_embeddings(monkeypatch):
    """One chunk per document; a fixed vector per chunk. Real to_pgvector."""
    monkeypatch.setattr(embeddings, "chunk_text", lambda text, size=None, overlap=None: [f"chunk::{text}"])
    monkeypatch.setattr(embeddings, "embed_texts", lambda texts, batch_size=32: [[0.0, 1.0] for _ in texts])


def test_dry_run_makes_no_durable_writes_but_reports_would_be_stats(monkeypatch):
    purge_and_insert = MagicMock(name="_purge_and_insert")
    embed_texts = MagicMock(name="embed_texts", side_effect=AssertionError("must not embed in a dry run"))
    monkeypatch.setattr(ingest, "_select_pending_document_ids", lambda *a, **k: ["d1", "d2", "d3"])
    monkeypatch.setattr(ingest, "_fetch_documents", lambda table, ids: [_doc(i) for i in ids])
    monkeypatch.setattr(ingest, "_count_existing_chunks", lambda table, ids: 5)
    monkeypatch.setattr(ingest, "_purge_and_insert", purge_and_insert)
    monkeypatch.setattr(embeddings, "embed_texts", embed_texts)

    stats = ingest.run_embedding_pass(dry_run=True)

    assert stats.documents == 3
    assert stats.chunks == 3  # one chunk per document, from the fake chunk_text
    assert stats.deleted_stale == 5  # the would-be count, from _count_existing_chunks
    purge_and_insert.assert_not_called()  # no DELETE, no INSERT
    embed_texts.assert_not_called()


def test_limit_is_forwarded_to_selection_and_purge_never_reaches_beyond_it(monkeypatch):
    seen_limits = []

    def fake_select(documents_table, embeddings_table, limit):
        seen_limits.append(limit)
        return ["d1"]  # only the one document the (real, DB-side) LIMIT would return

    purge_calls = []

    def fake_purge(embeddings_table, batch_ids, rows):
        purge_calls.append(list(batch_ids))
        return 1

    monkeypatch.setattr(ingest, "_select_pending_document_ids", fake_select)
    monkeypatch.setattr(ingest, "_fetch_documents", lambda table, ids: [_doc(i) for i in ids])
    monkeypatch.setattr(ingest, "_purge_and_insert", fake_purge)

    stats = ingest.run_embedding_pass(limit=1)

    assert seen_limits == [1]
    assert purge_calls == [["d1"]]  # never anything beyond what selection scoped to the limit
    assert stats.documents == 1


def test_embedding_failure_leaves_batch_unpurged(monkeypatch):
    """A failure raised while embedding must not purge that batch's existing chunks -
    _purge_and_insert (the only thing that issues a DELETE) must never be called."""
    purge_and_insert = MagicMock(name="_purge_and_insert")
    monkeypatch.setattr(ingest, "_select_pending_document_ids", lambda *a, **k: ["d1", "d2"])
    monkeypatch.setattr(ingest, "_fetch_documents", lambda table, ids: [_doc(i) for i in ids])
    monkeypatch.setattr(ingest, "_purge_and_insert", purge_and_insert)
    monkeypatch.setattr(
        embeddings, "embed_texts", MagicMock(side_effect=[[[0.0, 1.0]], RuntimeError("model blew up")])
    )

    with pytest.raises(RuntimeError, match="model blew up"):
        ingest.run_embedding_pass()

    purge_and_insert.assert_not_called()


def test_batches_commit_independently_failure_stops_before_untouched_documents(monkeypatch):
    """4 documents, 1 per batch. Batch 3 fails: batches 1-2 already called
    _purge_and_insert (durably committed, in the real function), batch 4 is
    never reached, so its (unprocessed) document is never touched."""
    monkeypatch.setattr(ingest, "_DOCS_PER_BATCH", 1)
    monkeypatch.setattr(ingest, "_select_pending_document_ids", lambda *a, **k: ["d1", "d2", "d3", "d4"])
    monkeypatch.setattr(ingest, "_fetch_documents", lambda table, ids: [_doc(i) for i in ids])

    purge_and_insert = MagicMock(name="_purge_and_insert", side_effect=[1, 1, RuntimeError("db error")])
    monkeypatch.setattr(ingest, "_purge_and_insert", purge_and_insert)

    with pytest.raises(RuntimeError, match="db error"):
        ingest.run_embedding_pass()

    calls = [call.args[1] for call in purge_and_insert.call_args_list]
    assert calls == [["d1"], ["d2"], ["d3"]]  # batch 4 ("d4") was never attempted


def test_validate_identifier_is_applied_to_both_table_names(monkeypatch):
    validate_calls = []
    monkeypatch.setattr(
        lakebase, "_validate_identifier", lambda name: validate_calls.append(name) or name
    )
    monkeypatch.setattr(ingest, "_select_pending_document_ids", lambda *a, **k: [])

    ingest.run_embedding_pass()

    from settings import get_settings

    settings = get_settings()
    assert settings.documents_table in validate_calls
    assert settings.embeddings_table in validate_calls
