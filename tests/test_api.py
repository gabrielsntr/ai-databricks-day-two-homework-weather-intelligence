"""API-level tests. No database, no network: `lakebase` and `embeddings` are
monkeypatched via the `client` fixture in conftest.py, and every RAG-provider
test either short-circuits before touching a provider (empty results, an
explicit "none" provider) or forces a provider call to fail locally (a
missing API key) rather than reaching the network.
"""

from __future__ import annotations

from types import SimpleNamespace

import psycopg2
import psycopg2.errors
import psycopg2.pool
import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeLakebase

SAMPLE_ROW = {
    "document_id": "alert:urn:test-1",
    "location": "Chicago, IL",
    "source_type": "alert",
    "event": "Flash Flood Warning",
    "headline": "Flash Flood Warning issued",
    "issued_at": "2026-08-09T14:22:00Z",
    "expires_at": "2026-08-09T20:00:00Z",
    "severity": "Severe",
    "chunk_index": 0,
    "chunk_text": "Flash flooding is expected along the river.",
    "similarity": 0.87,
    "content_hash": "hash-1",
}


# --- health ------------------------------------------------------------------


def test_healthz_never_touches_the_database(client: TestClient, fake_lakebase: FakeLakebase) -> None:
    calls = []
    fake_lakebase.query_handler = lambda sql, params: calls.append((sql, params)) or []

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert calls == []


def test_readyz_reports_503_when_database_is_down(client: TestClient, fake_lakebase: FakeLakebase) -> None:
    fake_lakebase.healthy = False

    response = client.get("/readyz")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"] is False
    assert body["issues"]


def test_readyz_reports_200_when_everything_is_up(client: TestClient, fake_lakebase: FakeLakebase) -> None:
    fake_lakebase.healthy = True
    fake_lakebase.query_handler = lambda sql, params: [{"n": 0}]

    response = client.get("/readyz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] is True
    assert body["embedding_model"] is True
    assert body["issues"] == []


# --- database unavailable degrades to 503, never leaks connection details ------

# Mirrors what psycopg2 actually raises when the pool can't reach a real,
# dead database — the message embeds host and port, which is exactly what
# must never reach the client (see database_unavailable_handler in app.py).
_CONNECTION_REFUSED = psycopg2.OperationalError(
    'connection to server at "127.0.0.1", port 59999 failed: Connection refused\n'
    "\tIs the server running on that host and accepting TCP/IP connections?"
)


def _raise_connection_refused(*args, **kwargs):
    raise _CONNECTION_REFUSED


def _assert_no_connection_details_leaked(response) -> None:
    body_text = response.text.lower()
    for fragment in ("port", "127.0.0.1", "password", "connection to server"):
        assert fragment not in body_text, f"leaked {fragment!r} in: {response.text}"


def test_stats_returns_503_when_database_is_down(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    fake_lakebase.query_handler = _raise_connection_refused

    response = client.get("/weather/stats")

    assert response.status_code == 503
    assert response.json() == {"error": "Database unavailable", "type": "ServiceUnavailable"}
    _assert_no_connection_details_leaked(response)


def test_documents_returns_503_when_database_is_down(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    fake_lakebase.query_handler = _raise_connection_refused

    response = client.get("/weather/documents")

    assert response.status_code == 503
    assert response.json() == {"error": "Database unavailable", "type": "ServiceUnavailable"}
    _assert_no_connection_details_leaked(response)


def test_search_returns_503_when_database_is_down(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    fake_lakebase.query_handler = _raise_connection_refused

    response = client.post("/weather/search", json={"query": "flooding"})

    assert response.status_code == 503
    assert response.json() == {"error": "Database unavailable", "type": "ServiceUnavailable"}
    _assert_no_connection_details_leaked(response)


def test_search_returns_503_on_pool_exhaustion(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    """ThreadedConnectionPool.getconn() raises PoolError immediately (rather
    than waiting) when every pooled connection is checked out — a burst of
    concurrent requests above db_pool_max hits this, not OperationalError.
    Must degrade the same way: 503, generic body, nothing leaked."""

    def _raise_pool_exhausted(*args, **kwargs):
        raise psycopg2.pool.PoolError("connection pool exhausted")

    fake_lakebase.query_handler = _raise_pool_exhausted

    response = client.post("/weather/search", json={"query": "flooding"})

    assert response.status_code == 503
    assert response.json() == {"error": "Database unavailable", "type": "ServiceUnavailable"}
    _assert_no_connection_details_leaked(response)


def test_healthz_returns_200_even_when_database_is_down(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    fake_lakebase.query_handler = _raise_connection_refused
    fake_lakebase.healthy = False

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_validation_error_still_returns_useful_field_detail(client: TestClient) -> None:
    """The generic-body fix must not swallow FastAPI's own 422 detail — that
    is safe, user-facing input feedback, not an internal leak."""
    response = client.post("/weather/search", json={"query": "", "top_k": 0})

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "Request validation failed"
    locs = [tuple(e["loc"]) for e in body["detail"]]
    assert ("body", "query") in locs
    assert ("body", "top_k") in locs


# --- bounds and injection guards (DoS hardening) --------------------------------


def test_sync_rejects_too_many_locations(client: TestClient) -> None:
    """Unbounded, `locations` fans out one geocoder call and one NWS call per
    entry via weather_client.harvest's thread pool — 10,000 locations turns
    one POST into an effectively unbounded background job."""
    response = client.post("/weather/sync", json={"locations": ["Chicago, IL"] * 10_000})
    assert response.status_code == 422


def test_sync_accepts_the_locations_boundary_and_rejects_one_over(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import weather_client
    from weather_client import HarvestResult

    monkeypatch.setattr(
        weather_client, "harvest", lambda locations, limit=50, source_types=None: HarvestResult()
    )
    monkeypatch.setattr(weather_client, "upsert_documents", lambda docs: 0)

    at_limit = client.post("/weather/sync", json={"locations": ["Chicago, IL"] * 20})
    assert at_limit.status_code == 200

    over_limit = client.post("/weather/sync", json={"locations": ["Chicago, IL"] * 21})
    assert over_limit.status_code == 422


def test_sync_rejects_an_oversized_single_location(client: TestClient) -> None:
    response = client.post("/weather/sync", json={"locations": ["x" * 101]})
    assert response.status_code == 422


def test_embed_rejects_an_absurdly_large_limit(client: TestClient) -> None:
    """Previously reached the SQL LIMIT clause and failed as a raw
    'bigint out of range' 500 instead of a rejected request."""
    response = client.post("/weather/embed", json={"limit": 99999999999999999999999999})
    assert response.status_code == 422


def test_search_location_with_nul_byte_is_422_not_500(client: TestClient) -> None:
    """A NUL byte in a text field used to reach psycopg2 uncaught
    ('A string literal cannot contain NUL (0x00) characters') and surface
    as a 500."""
    response = client.get("/weather/search", params={"query": "storm", "location": "ab\x00cd"})
    assert response.status_code == 422


def test_search_post_body_location_with_nul_byte_is_422(client: TestClient) -> None:
    response = client.post("/weather/search", json={"query": "storm", "location": "ab\x00cd"})
    assert response.status_code == 422


def test_search_query_with_nul_byte_is_422(client: TestClient) -> None:
    response = client.post("/weather/search", json={"query": "storm\x00"})
    assert response.status_code == 422


def test_documents_location_with_nul_byte_is_422(client: TestClient) -> None:
    response = client.get("/weather/documents", params={"location": "ab\x00cd"})
    assert response.status_code == 422


def test_oversized_body_is_rejected_without_being_echoed(client: TestClient) -> None:
    """A body over the Content-Length ceiling is rejected before Starlette
    reads it — the client gets a small, fixed error, never its own payload
    read back at it."""
    huge_query = "x" * 50_000_000
    response = client.post("/weather/search", json={"query": huge_query})

    assert response.status_code == 413
    assert response.json() == {"error": "Request body too large", "type": "RequestEntityTooLarge"}
    # The whole point: the 50 MB payload must not appear anywhere in the response.
    assert len(response.content) < 1000


def test_large_but_under_the_body_cap_is_rejected_by_field_validation_not_the_middleware(
    client: TestClient,
) -> None:
    """A body under the Content-Length ceiling but still over query's
    max_length=1000 reaches field validation as normal (422, not 413), and
    the echoed `input` is truncated rather than reflecting the full value."""
    long_query = "x" * 5000
    response = client.post("/weather/search", json={"query": long_query})

    assert response.status_code == 422
    body = response.json()
    error = next(e for e in body["detail"] if tuple(e["loc"]) == ("body", "query"))
    assert len(error["input"]) < 300
    assert "5000 chars total" in error["input"]


def test_lakebase_unavailable_returns_generic_body_no_scope_or_key_names(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LakebaseUnavailable composes its own message with the configured
    secret scope/key names baked in — must never reach the client."""
    import lakebase as lakebase_module

    def _raise_lakebase_unavailable(*args, **kwargs):
        raise lakebase_module.LakebaseUnavailable(
            "No usable Lakebase connection: LAKEBASE_URL is not set, and fetching "
            "secret 'nope-scope/nope-key' from Databricks failed: Scope nope-scope "
            "does not exist!"
        )

    monkeypatch.setattr(lakebase_module, "get_connection", _raise_lakebase_unavailable)

    response = client.post("/weather/search", json={"query": "flooding"})

    assert response.status_code == 503
    assert response.json() == {"error": "Database unavailable", "type": "ServiceUnavailable"}
    body_text = response.text.lower()
    for fragment in ("nope-scope", "nope-key", "lakebase_url", "databricks"):
        assert fragment not in body_text, f"leaked {fragment!r} in: {response.text}"


def test_generic_exception_never_echoes_row_contents(
    fake_lakebase: FakeLakebase, fake_embeddings
) -> None:
    """Regression guard for the pre-fix catch-all, which leaked the DB
    username, table names, and — via a NotNullViolation — actual row
    contents through str(exc).

    Builds its own TestClient with raise_server_exceptions=False: Starlette's
    ServerErrorMiddleware re-raises an exception to the caller even after
    invoking a registered `Exception` handler and sending its response — by
    design, so uvicorn logs it and TestClient's default surfaces it during
    tests. That's the right default everywhere else in this file (a
    genuinely unhandled exception should fail the test), but this test's
    whole point is to inspect the response our own handler produces for one.
    """
    from app import app

    def _raise_integrity_error(*args, **kwargs):
        raise psycopg2.errors.NotNullViolation(
            'null value in column "narrative_text" violates not-null constraint\n'
            "DETAIL:  Failing row contains (alert:123, Chicago IL, secret-internal-value, ...)."
        )

    fake_lakebase.query_handler = _raise_integrity_error

    with TestClient(app, raise_server_exceptions=False) as local_client:
        response = local_client.post("/weather/search", json={"query": "flooding"})

    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error", "type": "NotNullViolation"}
    assert "secret-internal-value" not in response.text
    assert "Failing row" not in response.text


def test_concurrent_requests_beyond_pool_size_queue_instead_of_failing(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    """The sync-handler thread pool is capped to settings.db_pool_max at
    startup (app.py lifespan), so a burst of concurrent requests queues for
    a thread instead of racing psycopg2's getconn() past the pool size.

    Verified by measuring the peak number of DB-touching handlers actually
    running at once, not by guessing from status codes: the fake DB layer
    has no real pool to exhaust, so PoolError itself can't reproduce here —
    but the concurrency cap that prevents it can be measured directly.
    """
    import concurrent.futures
    import threading
    import time as time_module

    from settings import get_settings

    db_pool_max = get_settings().db_pool_max
    lock = threading.Lock()
    state = {"current": 0, "peak": 0}

    def slow_query(sql, params):
        with lock:
            state["current"] += 1
            state["peak"] = max(state["peak"], state["current"])
        time_module.sleep(0.05)
        with lock:
            state["current"] -= 1
        return []

    fake_lakebase.query_handler = slow_query

    request_count = db_pool_max * 3

    def make_request():
        return client.post("/weather/search", json={"query": "flooding"})

    with concurrent.futures.ThreadPoolExecutor(max_workers=request_count) as pool:
        responses = list(pool.map(lambda _: make_request(), range(request_count)))

    status_codes = [r.status_code for r in responses]
    assert all(code == 200 for code in status_codes), status_codes
    assert state["peak"] <= db_pool_max, f"peak concurrency {state['peak']} exceeded db_pool_max {db_pool_max}"


# --- search validation ---------------------------------------------------------


def test_search_missing_query_is_422(client: TestClient) -> None:
    response = client.post("/weather/search", json={})
    assert response.status_code == 422


def test_search_blank_query_is_422(client: TestClient) -> None:
    response = client.post("/weather/search", json={"query": ""})
    assert response.status_code == 422


def test_search_non_string_query_is_422(client: TestClient) -> None:
    response = client.post("/weather/search", json={"query": 12345})
    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [0, -1, 21, 100])
def test_search_top_k_out_of_range_is_422(client: TestClient, top_k: int) -> None:
    response = client.post("/weather/search", json={"query": "flooding", "top_k": top_k})
    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [1, 5, 20])
def test_search_top_k_in_range_is_accepted(
    client: TestClient, fake_lakebase: FakeLakebase, top_k: int
) -> None:
    fake_lakebase.query_handler = lambda sql, params: []

    response = client.post("/weather/search", json={"query": "flooding", "top_k": top_k})

    assert response.status_code == 200
    assert response.json()["top_k"] == top_k


def test_search_get_requires_query(client: TestClient) -> None:
    response = client.get("/weather/search")
    assert response.status_code == 422


def test_search_get_blank_query_is_422(client: TestClient) -> None:
    response = client.get("/weather/search", params={"query": ""})
    assert response.status_code == 422


# --- empty index -----------------------------------------------------------------


def test_search_empty_embeddings_table_returns_empty_results(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    fake_lakebase.query_handler = lambda sql, params: []

    response = client.post(
        "/weather/search",
        json={"query": "flash flood risk this weekend", "summarize": True},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["results"] == []
    assert body["count"] == 0
    assert body["summary"]["status"] == "no_results"


# --- source_type filter reaches SQL params --------------------------------------


def test_search_source_type_filter_reaches_sql_params(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    captured: dict = {}

    def handler(sql: str, params: dict) -> list[dict]:
        captured["sql"] = sql
        captured["params"] = params
        return [SAMPLE_ROW]

    fake_lakebase.query_handler = handler

    response = client.post(
        "/weather/search",
        json={"query": "flooding", "source_type": "alert", "location": "Chicago, IL"},
    )

    assert response.status_code == 200
    assert captured["params"]["source_type"] == "alert"
    assert captured["params"]["location"] == "%Chicago, IL%"
    assert "<=>" in captured["sql"]

    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["document_id"] == SAMPLE_ROW["document_id"]
    assert body["results"][0]["source_type"] == "alert"


def test_search_min_similarity_filters_in_python(client: TestClient, fake_lakebase: FakeLakebase) -> None:
    # Distinct chunk_text: these are two genuinely different documents, not
    # dedupe candidates.
    low = dict(SAMPLE_ROW, document_id="low", similarity=0.1, chunk_text="Low-similarity text.")
    high = dict(SAMPLE_ROW, document_id="high", similarity=0.9, chunk_text="High-similarity text.")
    fake_lakebase.query_handler = lambda sql, params: [low, high]

    response = client.post(
        "/weather/search",
        json={"query": "flooding", "min_similarity": 0.5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["document_id"] == "high"
    assert body["duplicates_collapsed"] == 0


# --- dedupe of near-identical rows -----------------------------------------------


def test_search_collapses_identical_duplicate_rows(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    """NWS reissues identical text across distinct documents (e.g. the same
    alert body in two zones): whole-document duplicates, so both document_id
    and content_hash differ per copy, but chunk_text is byte-identical. Two
    rows sharing chunk_text collapse to one, keeping the best-ranked
    (first) copy."""
    first = dict(SAMPLE_ROW, document_id="alert:aaa", similarity=0.62)
    second = dict(SAMPLE_ROW, document_id="alert:bbb", similarity=0.62)
    fake_lakebase.query_handler = lambda sql, params: [first, second]

    response = client.post("/weather/search", json={"query": "flooding", "top_k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["document_id"] == "alert:aaa"
    assert body["duplicates_collapsed"] == 1


def test_search_collapses_shared_passage_across_different_parent_documents(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    """The failure mode the original (content_hash, chunk_index) key missed:
    two AFD issuances that are NOT identical documents — different
    document_id, different content_hash (the parent document's full-text
    hash) — but share one identical passage verbatim. Only a chunk_text-level
    key catches this; a content_hash-based key never would, because the
    parent documents genuinely differ elsewhere."""
    morning = dict(
        SAMPLE_ROW,
        document_id="discussion:0900z",
        content_hash="hash-morning-issuance",
        chunk_index=3,
        chunk_text="A prolonged, convectively-active period is expected across the Midwest.",
        similarity=0.62,
    )
    afternoon = dict(
        SAMPLE_ROW,
        document_id="discussion:1400z",
        content_hash="hash-afternoon-issuance",
        chunk_index=5,  # different position in the later, longer discussion
        chunk_text="A prolonged, convectively-active period is expected across the Midwest.",
        similarity=0.60,
    )
    fake_lakebase.query_handler = lambda sql, params: [morning, afternoon]

    response = client.post("/weather/search", json={"query": "flooding", "top_k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["document_id"] == "discussion:0900z"
    assert body["results"][0]["duplicate_count"] == 1
    assert body["duplicates_collapsed"] == 1


def test_search_duplicate_count_reflects_collapsed_rows(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    rows = [dict(SAMPLE_ROW, document_id=f"discussion:{i}") for i in range(3)]
    fake_lakebase.query_handler = lambda sql, params: rows

    response = client.post("/weather/search", json={"query": "flooding", "top_k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["duplicate_count"] == 2
    assert body["duplicates_collapsed"] == 2


def test_search_does_not_collapse_distinct_chunks_of_the_same_document(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    """Two different passages (different chunk_text) of the same parent
    document — same document_id, same content_hash, different chunk_index —
    must not be collapsed, since dedupe is keyed on text, not position."""
    chunk_0 = dict(
        SAMPLE_ROW, document_id="discussion:same-doc", chunk_index=0, chunk_text="First passage of text."
    )
    chunk_1 = dict(
        SAMPLE_ROW, document_id="discussion:same-doc", chunk_index=1, chunk_text="Second passage of text."
    )
    fake_lakebase.query_handler = lambda sql, params: [chunk_0, chunk_1]

    response = client.post("/weather/search", json={"query": "flooding", "top_k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["duplicates_collapsed"] == 0
    assert all(r["duplicate_count"] == 0 for r in body["results"])


def test_search_zero_duplicates_is_unchanged(client: TestClient, fake_lakebase: FakeLakebase) -> None:
    rows = [
        dict(SAMPLE_ROW, document_id="a", chunk_text="Text A, unique to this document."),
        dict(SAMPLE_ROW, document_id="b", chunk_text="Text B, unique to this document."),
        dict(SAMPLE_ROW, document_id="c", chunk_text="Text C, unique to this document."),
    ]
    fake_lakebase.query_handler = lambda sql, params: rows

    response = client.post("/weather/search", json={"query": "flooding", "top_k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert body["duplicates_collapsed"] == 0
    assert all(r["duplicate_count"] == 0 for r in body["results"])


def test_search_min_similarity_applied_after_dedupe(
    client: TestClient, fake_lakebase: FakeLakebase
) -> None:
    # Two duplicates below the threshold, one distinct row above it. If
    # min_similarity ran before dedupe, this wouldn't change the outcome —
    # the point is dedupe must not accidentally interact with the filter.
    dup_a = dict(SAMPLE_ROW, document_id="dup-a", similarity=0.2, chunk_text="Duplicated low-similarity text.")
    dup_b = dict(SAMPLE_ROW, document_id="dup-b", similarity=0.2, chunk_text="Duplicated low-similarity text.")
    unique = dict(SAMPLE_ROW, document_id="unique", similarity=0.9, chunk_text="Distinct high-similarity text.")
    fake_lakebase.query_handler = lambda sql, params: [dup_a, dup_b, unique]

    response = client.post(
        "/weather/search",
        json={"query": "flooding", "top_k": 3, "min_similarity": 0.5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["document_id"] == "unique"
    # The low-similarity pair still collapses to one before the filter runs.
    assert body["duplicates_collapsed"] == 1


def test_fetch_limit_respects_the_cap() -> None:
    from routers.weather import _fetch_limit

    assert _fetch_limit(5) == 20
    assert _fetch_limit(20) == 80
    assert _fetch_limit(30) == 100
    assert _fetch_limit(1000) == 100


def test_dedupe_never_exposes_content_hash(client: TestClient, fake_lakebase: FakeLakebase) -> None:
    fake_lakebase.query_handler = lambda sql, params: [SAMPLE_ROW]

    response = client.post("/weather/search", json={"query": "flooding"})

    assert response.status_code == 200
    for result in response.json()["results"]:
        assert "content_hash" not in result


# --- summarize wiring --------------------------------------------------------------


def test_search_summarize_false_omits_summary(client: TestClient, fake_lakebase: FakeLakebase) -> None:
    fake_lakebase.query_handler = lambda sql, params: [SAMPLE_ROW]

    response = client.post("/weather/search", json={"query": "flooding", "summarize": False})

    assert response.status_code == 200
    assert response.json()["summary"] is None


def test_search_summarize_true_with_no_provider_configured_is_honest(
    client: TestClient, fake_lakebase: FakeLakebase, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag

    fake_lakebase.query_handler = lambda sql, params: [SAMPLE_ROW]
    monkeypatch.setattr(rag, "get_settings", lambda: SimpleNamespace(rag_provider="none"))

    response = client.post("/weather/search", json={"query": "flooding", "summarize": True})

    assert response.status_code == 200
    summary = response.json()["summary"]
    assert summary["status"] == "disabled"
    assert summary["text"] is None


def test_search_get_defaults_summarize_true(client: TestClient, fake_lakebase: FakeLakebase, monkeypatch: pytest.MonkeyPatch) -> None:
    import rag

    fake_lakebase.query_handler = lambda sql, params: [SAMPLE_ROW]
    monkeypatch.setattr(rag, "get_settings", lambda: SimpleNamespace(rag_provider="none"))

    response = client.get("/weather/search", params={"query": "flooding"})

    assert response.status_code == 200
    assert response.json()["summary"] is not None


# --- RAG failure never fails the search -------------------------------------------


def test_rag_provider_failure_degrades_to_error_status_with_200(
    client: TestClient, fake_lakebase: FakeLakebase, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag

    fake_lakebase.query_handler = lambda sql, params: [SAMPLE_ROW]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        rag,
        "get_settings",
        lambda: SimpleNamespace(
            rag_provider="anthropic",
            anthropic_model="claude-opus-5",
            rag_max_tokens=700,
        ),
    )

    response = client.post("/weather/search", json={"query": "flooding", "summarize": True})

    assert response.status_code == 200
    summary = response.json()["summary"]
    assert summary["status"] == "error"
    assert summary["detail"]


def test_rag_summarize_never_raises_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit-level guard on rag.py itself: a provider failure must return an
    error-status RagSummary, never propagate."""
    import rag

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        rag,
        "get_settings",
        lambda: SimpleNamespace(
            rag_provider="anthropic",
            anthropic_model="claude-opus-5",
            rag_max_tokens=700,
        ),
    )

    result = rag.summarize("flooding", [SAMPLE_ROW])

    assert result.status == "error"
    assert result.text is None


def test_rag_summarize_no_results_short_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    import rag

    result = rag.summarize("flooding", [])

    assert result.status == "no_results"
    assert result.text is None


# --- sync ----------------------------------------------------------------------


def test_sync_wires_harvest_and_upsert(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import weather_client
    from weather_client import HarvestResult, WeatherDocument

    doc = WeatherDocument(
        id="alert:test-1",
        location="Chicago, IL",
        latitude=41.8,
        longitude=-87.6,
        state="IL",
        office="LOT",
        source_type="alert",
        event="Flood Watch",
        headline="Flood Watch",
        narrative_text="Flooding is possible.",
        severity="Moderate",
        urgency="Expected",
        certainty="Likely",
        issued_at="2026-08-09T12:00:00Z",
        effective_at="2026-08-09T12:00:00Z",
        expires_at="2026-08-09T20:00:00Z",
        payload={},
        content_hash="hash-1",
    )
    result = HarvestResult(documents=[doc], errors=[], by_source_type={"alert": 1})

    harvest_calls = []

    def fake_harvest(locations, limit=50, source_types=None):
        harvest_calls.append((list(locations), limit, source_types))
        return result

    monkeypatch.setattr(weather_client, "harvest", fake_harvest)
    monkeypatch.setattr(weather_client, "upsert_documents", lambda docs: len(docs))

    response = client.post("/weather/sync", json={"locations": ["Chicago, IL"], "limit": 10})

    assert response.status_code == 200
    body = response.json()
    assert body["synced"] == 1
    assert body["documents"] == 1
    assert body["by_source_type"] == {"alert": 1}
    assert body["locations"] == ["Chicago, IL"]
    assert body["errors"] == []
    assert harvest_calls == [(["Chicago, IL"], 10, None)]


def test_sync_defaults_to_configured_locations_when_none_given(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weather_client
    from weather_client import HarvestResult

    monkeypatch.setattr(
        weather_client, "harvest", lambda locations, limit=50, source_types=None: HarvestResult()
    )
    monkeypatch.setattr(weather_client, "upsert_documents", lambda docs: 0)

    response = client.post("/weather/sync", json={})

    assert response.status_code == 200
    body = response.json()
    assert body["synced"] == 0
    assert body["documents"] == 0
    assert body["locations"]  # settings.default_location_list, non-empty


def test_sync_reports_per_location_errors_without_failing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weather_client
    from weather_client import HarvestResult

    result = HarvestResult(
        documents=[], errors=[{"location": "Nowhere, XX", "error": "outside NWS coverage"}]
    )
    monkeypatch.setattr(
        weather_client, "harvest", lambda locations, limit=50, source_types=None: result
    )
    monkeypatch.setattr(weather_client, "upsert_documents", lambda docs: 0)

    response = client.post("/weather/sync", json={"locations": ["Nowhere, XX"]})

    assert response.status_code == 200
    body = response.json()
    assert body["errors"] == [{"location": "Nowhere, XX", "error": "outside NWS coverage"}]


# --- embed -----------------------------------------------------------------------


def test_embed_wires_run_embedding_pass(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import routers.weather as weather_router
    from ingest_weather_embeddings import EmbedStats

    stats = EmbedStats(documents=3, chunks=12, deleted_stale=1, skipped=2, took_ms=42.5)
    calls = []

    def fake_run_embedding_pass(batch_size=32, limit=None, dry_run=False):
        calls.append((batch_size, limit, dry_run))
        return stats

    monkeypatch.setattr(weather_router, "run_embedding_pass", fake_run_embedding_pass)

    response = client.post("/weather/embed", json={"batch_size": 16, "limit": 5, "dry_run": True})

    assert response.status_code == 200
    assert response.json() == {
        "documents": 3,
        "chunks": 12,
        "deleted_stale": 1,
        "skipped": 2,
        "took_ms": 42.5,
    }
    assert calls == [(16, 5, True)]


# --- benchmark -------------------------------------------------------------------


def test_benchmark_requires_confirm(client: TestClient) -> None:
    response = client.post("/weather/benchmark", json={"confirm": False, "runs": 5})
    assert response.status_code == 400


def test_benchmark_returns_409_when_disabled(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import routers.weather as weather_router

    monkeypatch.setattr(weather_router, "get_settings", lambda: SimpleNamespace(enable_benchmark=False))

    response = client.post("/weather/benchmark", json={"confirm": True, "runs": 5})

    assert response.status_code == 409


def test_benchmark_returns_409_when_disabled_error_raised(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.benchmark_index as benchmark_module

    def _raise_disabled(runs=5, **kwargs):
        raise benchmark_module.BenchmarkDisabledError("Benchmarking is disabled.")

    monkeypatch.setattr(benchmark_module, "run_benchmark", _raise_disabled)

    response = client.post("/weather/benchmark", json={"confirm": True, "runs": 5})

    assert response.status_code == 409


def test_benchmark_returns_409_when_corpus_too_small(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.benchmark_index as benchmark_module

    def _raise_insufficient(runs=5, **kwargs):
        raise benchmark_module.InsufficientDataError("not enough rows")

    monkeypatch.setattr(benchmark_module, "run_benchmark", _raise_insufficient)

    response = client.post("/weather/benchmark", json={"confirm": True, "runs": 5})

    assert response.status_code == 409


def test_benchmark_maps_real_run_benchmark_return_shape(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for the interface mismatch that made every benchmark
    call 500: mirrors the ACTUAL dict scripts.benchmark_index.run_benchmark()
    returns, key for key, so a future field rename in either file breaks
    this test instead of shipping silently."""
    fake_result = {
        "row_count": 227,
        "runs": 5,
        "top_k": 5,
        "queries": 12,  # a count, not the query list
        "query_texts": ["flash flood risk", "coastal wind advisory"],
        "exact": {"p50_ms": 12.0, "p95_ms": 20.0, "mean_ms": 14.0},
        "indexed": {"p50_ms": 2.0, "p95_ms": 4.0, "mean_ms": 2.5},
        "speedup": 5.6,
        "recall_at_k": 0.92,
        "recall_at_k_chunk": 0.92,
        "recall_at_k_document": 0.95,
        "duplicate_chunk_text_rate": 0.08,
        "took_ms": 1234.5,
    }
    fake_result["markdown"] = "| phase | p50 |\n|---|---|\n"

    import scripts.benchmark_index as benchmark_module

    monkeypatch.setattr(benchmark_module, "run_benchmark", lambda runs=5, **kwargs: fake_result)

    response = client.post("/weather/benchmark", json={"confirm": True, "runs": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["exact"] == {"p50_ms": 12.0, "p95_ms": 20.0, "mean_ms": 14.0}
    assert body["indexed"] == {"p50_ms": 2.0, "p95_ms": 4.0, "mean_ms": 2.5}
    assert body["speedup"] == 5.6
    assert body["recall_at_k_chunk"] == 0.92
    assert body["recall_at_k_document"] == 0.95
    assert body["duplicate_chunk_text_rate"] == 0.08
    assert body["queries"] == 12
    assert body["runs"] == 5
    assert body["markdown"] == fake_result["markdown"]
