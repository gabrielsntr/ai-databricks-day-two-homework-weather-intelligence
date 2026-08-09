"""Weather Intelligence FastAPI app: lifespan startup/shutdown, static/template
mounting, router wiring, and JSON-always error handling.

Run locally:
    uvicorn app:app --reload
Deploy as a Databricks App using app.yaml.
"""

import logging
from contextlib import asynccontextmanager

import anyio.to_thread
import psycopg2
import psycopg2.pool
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send

import embeddings
import lakebase
from lakebase import LakebaseUnavailable
from routers import health, weather
from settings import get_settings
from weather_client import LocationNotFound

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weather-intelligence")

templates = Jinja2Templates(directory="templates")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: cap the sync-handler thread pool, warm the embedding model,
    and ensure the DB schema. Neither the model nor the schema check
    crashes startup on failure — /healthz stays up and /readyz reports the
    problem. Shutdown: close the DB connection pool.
    """
    app.state.startup_issues = []
    settings = get_settings()

    # FastAPI runs every `def` (as opposed to `async def`) handler in
    # AnyIO's worker thread pool, defaulted to 40 threads — well above
    # db_pool_max (8 by default). A burst of concurrent requests can then
    # run more DB-touching handlers at once than there are pooled
    # connections, and psycopg2's getconn() raises PoolError immediately
    # for whichever ones lose the race rather than waiting — five people
    # clicking "Search" at once was enough to reproduce it. Matching the
    # thread pool to the connection pool makes the extra requests queue for
    # a thread (and therefore a connection) instead of failing.
    limiter = anyio.to_thread.current_default_thread_limiter()
    limiter.total_tokens = settings.db_pool_max

    try:
        await run_in_threadpool(embeddings.warmup)
    except Exception as exc:
        logger.warning("Embedding model warmup failed: %s", exc, exc_info=True)
        app.state.startup_issues.append(f"embedding_model: {exc}")

    if settings.auto_create_tables:
        try:
            await run_in_threadpool(lakebase.ensure_schema)
        except Exception as exc:
            logger.warning("Database schema setup failed: %s", exc, exc_info=True)
            app.state.startup_issues.append(f"database: {exc}")

    yield

    lakebase.close_pool()


# Every legitimate body this API accepts (a search query, a bounded
# locations list, embed/benchmark params) is a few KB at most. Without a
# ceiling, a large body is read and buffered in full before any field-level
# validation gets a chance to reject it — a 50 MB POST against a field with
# max_length=1000 was previously buffered, rejected, and then echoed back
# into the 422 response (see _truncate_validation_errors below), a 1:1
# request/response amplification at ~2x peak memory. A few of those in
# parallel is enough to OOM a Databricks App container.
_MAX_BODY_BYTES = 1_000_000  # 1 MB


class _MaxBodySizeMiddleware:
    """Reject an oversized body via its declared Content-Length, before
    Starlette reads any of it.

    Raw ASGI middleware rather than Starlette's BaseHTTPMiddleware, so nothing
    downstream ever touches the body for a rejected request — this only
    inspects the header. It only catches requests that declare
    Content-Length; a request using chunked transfer-encoding with no
    declared length is not covered here.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            content_length = next(
                (value for name, value in scope.get("headers", []) if name == b"content-length"),
                None,
            )
            if content_length is not None:
                try:
                    declared_bytes = int(content_length)
                except ValueError:
                    declared_bytes = None
                if declared_bytes is not None and declared_bytes > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={"error": "Request body too large", "type": "RequestEntityTooLarge"},
                    )
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


app = FastAPI(title="Weather Intelligence", lifespan=lifespan)

app.add_middleware(_MaxBodySizeMiddleware, max_bytes=_MAX_BODY_BYTES)

app.mount("/static", StaticFiles(directory="static"), name="static")

app.include_router(health.router)
app.include_router(weather.router)


@app.get("/")
async def index(request: Request):
    """Serve the single-page UI."""
    return templates.TemplateResponse(request, "index.html", {})


# How much of a rejected field's raw value to echo back in a 422. Pydantic's
# error objects include the offending `input` verbatim, which is genuinely
# useful feedback for a normal-sized mistake — the `loc`/`msg`/`type` fields
# that make the error actionable are never touched, only `input`. Left
# unbounded, an oversized value that failed a max_length check gets read
# back out at full size, turning the request body size cap above into a
# no-op: nothing stops the same amplification happening in the response.
_MAX_ECHOED_INPUT_CHARS = 200
_MAX_ECHOED_INPUT_ITEMS = 20


def _truncate_validation_errors(errors: list[dict]) -> list[dict]:
    """Cap the size of any echoed `input` value in a validation error."""
    truncated = []
    for error in errors:
        error = dict(error)
        value = error.get("input")
        if isinstance(value, str) and len(value) > _MAX_ECHOED_INPUT_CHARS:
            error["input"] = value[:_MAX_ECHOED_INPUT_CHARS] + f"... ({len(value)} chars total)"
        elif isinstance(value, list) and len(value) > _MAX_ECHOED_INPUT_ITEMS:
            error["input"] = f"[{len(value)} items, truncated]"
        truncated.append(error)
    return truncated


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"error": "Request validation failed", "detail": _truncate_validation_errors(exc.errors())},
    )


async def database_unavailable_handler(request: Request, exc: Exception) -> JSONResponse:
    """The database is down or unreachable — a service-unavailable condition
    (retry later), not a broken request (do not retry). Covers both failure
    points: LakebaseUnavailable (URL/secret couldn't be resolved) and
    psycopg2.OperationalError / psycopg2.pool.PoolError (the pool resolved a
    URL fine but couldn't connect, or is exhausted) — that second case is
    what actually surfaces when a real database is down, and LakebaseUnavailable
    alone doesn't cover it.

    The body is deliberately generic: str(exc) on a connection failure
    includes the DB host and port (and would include Lakebase's real
    hostname in production), so it is logged server-side, at WARNING with a
    traceback for whoever's on call, and never echoed to the client.
    """
    logger.warning("Database unavailable: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=503,
        content={"error": "Database unavailable", "type": "ServiceUnavailable"},
    )


app.add_exception_handler(LakebaseUnavailable, database_unavailable_handler)
app.add_exception_handler(psycopg2.OperationalError, database_unavailable_handler)
app.add_exception_handler(psycopg2.pool.PoolError, database_unavailable_handler)


@app.exception_handler(LocationNotFound)
async def location_not_found_handler(request: Request, exc: LocationNotFound) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": str(exc), "type": exc.__class__.__name__},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Ensure every unhandled error returns JSON, never an HTML error page —
    mirrors the reference Flask app's rationale: a frontend fetch().json()
    call should never choke on an HTML 500 page.

    The full exception, with traceback, is logged server-side at ERROR —
    genuinely useful to an operator. The client gets a generic message plus
    the exception class name only: str(exc) can carry internal details
    (connection strings, file paths, query fragments) that shouldn't leave
    the process, and this is the catch-all backstop for exception types we
    haven't given a specific, safer handler.
    """
    logger.error("Unhandled exception while processing request", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "type": exc.__class__.__name__},
    )
