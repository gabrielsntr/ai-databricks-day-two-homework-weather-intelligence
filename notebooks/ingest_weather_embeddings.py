# Databricks notebook source
# MAGIC %md
# MAGIC # Ingest Weather Documents -> Vector Embeddings (Lakebase)
# MAGIC
# MAGIC This notebook is part of the **Weather Intelligence** homework. It is
# MAGIC self-contained on purpose: it runs on a Databricks cluster with only
# MAGIC pip-installed dependencies, so it does **not** import `weather_client.py`,
# MAGIC `lakebase.py`, `settings.py`, or `embeddings.py` from the app package. All
# MAGIC of the logic those modules provide - NWS harvesting, document
# MAGIC normalization, chunking, and the Lakebase connection - is reimplemented
# MAGIC inline below, mirroring their behavior exactly (see
# MAGIC `tasks/weather-intelligence-spec.md` sections 5 and 6 for the frozen
# MAGIC contract this notebook follows).
# MAGIC
# MAGIC It:
# MAGIC 1. Resolves each configured location to a NWS grid point and harvests
# MAGIC    active alerts, the multi-day forecast, and area forecast discussions
# MAGIC    directly from `api.weather.gov` - no API key required, just a
# MAGIC    descriptive `User-Agent`.
# MAGIC 2. Upserts the normalized documents into `weather_documents`.
# MAGIC 3. Chunks and embeds any document that has no rows yet in
# MAGIC    `weather_embeddings` (skipping documents that are already embedded and
# MAGIC    unchanged, and purging stale chunks for documents whose text changed).
# MAGIC 4. Upserts the resulting vectors into `weather_embeddings` via psycopg2 +
# MAGIC    `execute_values`, casting each vector with `::vector` - no Spark, no
# MAGIC    `spark.write.jdbc` (see `INSTRUCTIONS.md` Part 2).
# MAGIC
# MAGIC It reuses the same Lakebase secret (scope `database`, key `lakebase-url`)
# MAGIC that `lakebase.py` uses in the FastAPI app, so no extra secrets need to be
# MAGIC created for this notebook.

# COMMAND ----------

# DBTITLE 1,Install all required packages
# MAGIC %pip uninstall -y psycopg2 psycopg2-binary
# MAGIC %pip install -q 'databricks-sdk>=0.30.0' psycopg2-binary sentence-transformers requests

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Config
# MAGIC
# MAGIC Widgets let you override every parameter without editing the notebook -
# MAGIC useful when running this as a scheduled Databricks Job
# MAGIC (`resources/sync_weather_embeddings_job.yml`).

# COMMAND ----------

dbutils.widgets.text("documents_table_name", "weather_documents", "Destination table (raw documents)")
dbutils.widgets.text("embeddings_table_name", "weather_embeddings", "Destination table (vectors)")
dbutils.widgets.text("embedding_model", "sentence-transformers/all-MiniLM-L6-v2", "Embedding model")
dbutils.widgets.text("lakebase_secret_scope", "database", "Lakebase secret scope")
dbutils.widgets.text("lakebase_secret_key", "lakebase-url", "Lakebase secret key")
dbutils.widgets.text("locations", "Chicago, IL;Austin, TX;Miami, FL;Denver, CO", "Locations (';' separated)")
dbutils.widgets.text("source_types", "alert,forecast,discussion", "Source types (',' separated)")
dbutils.widgets.text("fetch_limit", "50", "Max alerts/discussions to fetch per location")
dbutils.widgets.text("nws_base_url", "https://api.weather.gov", "NWS API base URL")
dbutils.widgets.text("nws_user_agent", "weather-intelligence/1.0 (gabriel.bressan@talentify.io)", "NWS User-Agent")
dbutils.widgets.text("nws_alert_scope", "state", "Alert scope: 'state' or 'point'")
dbutils.widgets.text("max_requests_per_minute", "30", "NWS request rate limit (serial requests)")
dbutils.widgets.text("chunk_size", "800", "Narrative text chunk size (chars)")
dbutils.widgets.text("chunk_overlap", "100", "Narrative text chunk overlap (chars)")
dbutils.widgets.text("embed_batch_size", "32", "Chunks per encode() batch")

import re

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_MAX_IDENTIFIER_LENGTH = 63  # Postgres identifier limit


def _validate_table_name(name: str, widget_name: str) -> str:
    """Validate a widget-sourced table name before it reaches any SQL string.

    Table names come from dbutils.widgets.get(...) - i.e. Databricks Job
    parameters, settable by anyone who can trigger this job, not just
    whoever controls the app environment. psycopg2 cannot parameterize
    identifiers, so this allowlist is the only thing standing between a
    malicious job parameter and arbitrary SQL reaching the f-strings below.
    Note `\\Z`, not `$`: Python's `$` also matches immediately before a
    trailing newline, which would let "weather_documents\n" slip through.
    """
    if not name or len(name) > _MAX_IDENTIFIER_LENGTH or not _IDENTIFIER_RE.match(name):
        raise ValueError(
            f"Invalid identifier for widget {widget_name!r}: {name!r} - must match "
            f"{_IDENTIFIER_RE.pattern!r} and be at most {_MAX_IDENTIFIER_LENGTH} characters."
        )
    return name


DOCUMENTS_TABLE = _validate_table_name(dbutils.widgets.get("documents_table_name"), "documents_table_name")
EMBEDDINGS_TABLE = _validate_table_name(dbutils.widgets.get("embeddings_table_name"), "embeddings_table_name")
EMBEDDING_MODEL_NAME = dbutils.widgets.get("embedding_model")
LAKEBASE_SECRET_SCOPE = dbutils.widgets.get("lakebase_secret_scope")
LAKEBASE_SECRET_KEY = dbutils.widgets.get("lakebase_secret_key")
LOCATIONS = [loc.strip() for loc in dbutils.widgets.get("locations").split(";") if loc.strip()]
SOURCE_TYPES = [s.strip() for s in dbutils.widgets.get("source_types").split(",") if s.strip()]
FETCH_LIMIT = int(dbutils.widgets.get("fetch_limit"))
NWS_BASE_URL = dbutils.widgets.get("nws_base_url").rstrip("/")
NWS_USER_AGENT = dbutils.widgets.get("nws_user_agent")
NWS_ALERT_SCOPE = dbutils.widgets.get("nws_alert_scope")
MAX_REQUESTS_PER_MINUTE = int(dbutils.widgets.get("max_requests_per_minute"))
CHUNK_SIZE = int(dbutils.widgets.get("chunk_size"))
CHUNK_OVERLAP = int(dbutils.widgets.get("chunk_overlap"))
EMBED_BATCH_SIZE = int(dbutils.widgets.get("embed_batch_size"))

# Different sentence-transformers models emit different vector sizes, and the
# pgvector column type (VECTOR(N)) must match exactly - mirrors
# settings.Settings.embedding_dim and the reference notebook's match/case.
match EMBEDDING_MODEL_NAME:
    case "sentence-transformers/all-MiniLM-L6-v2" | "all-MiniLM-L6-v2":
        EMBEDDING_DIM = 384
    case "sentence-transformers/all-MiniLM-L12-v2" | "all-MiniLM-L12-v2":
        EMBEDDING_DIM = 384
    case "BAAI/bge-small-en-v1.5" | "bge-small-en-v1.5":
        EMBEDDING_DIM = 384
    case "sentence-transformers/all-mpnet-base-v2" | "all-mpnet-base-v2":
        EMBEDDING_DIM = 768
    case "BAAI/bge-base-en-v1.5" | "bge-base-en-v1.5":
        EMBEDDING_DIM = 768
    case "BAAI/bge-large-en-v1.5" | "bge-large-en-v1.5":
        EMBEDDING_DIM = 1024
    case _:
        raise ValueError(
            f"Unknown embedding model {EMBEDDING_MODEL_NAME!r} - add its output "
            "dimension to the match/case block above before running this notebook."
        )

print(f"Using model {EMBEDDING_MODEL_NAME!r} -> {EMBEDDING_DIM}-dim vectors")
print(f"Locations: {LOCATIONS}")
print(f"Source types: {SOURCE_TYPES}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resolve the Lakebase connection URL
# MAGIC
# MAGIC Same secret, same decoding scheme as `lakebase.py`: a single
# MAGIC base64-encoded Postgres URL stored in a Databricks secret scope.

# COMMAND ----------

# DBTITLE 1,Resolve Lakebase URL and connect
import base64

import psycopg2
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()


def get_lakebase_url() -> str:
    secret = w.secrets.get_secret(scope=LAKEBASE_SECRET_SCOPE, key=LAKEBASE_SECRET_KEY)
    return base64.b64decode(secret.value).decode("utf-8")


lakebase_url = get_lakebase_url()

with psycopg2.connect(lakebase_url) as _test_conn, _test_conn.cursor() as _test_cur:
    _test_cur.execute("SELECT version()")
    print(f"Connected to Lakebase: {_test_cur.fetchone()[0]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Harvest weather documents from NWS (`api.weather.gov`)
# MAGIC
# MAGIC A minimal, self-contained reimplementation of `weather_client.py`'s
# MAGIC resolution, grid-point lookup, fetch, and normalization logic. Requests
# MAGIC run serially with a sleep between them (like the reference notebook does
# MAGIC against Massive) rather than via a thread pool - simpler to reason about
# MAGIC in a notebook cell, and NWS's free-tier rate limit is generous enough
# MAGIC that serial requests comfortably keep up.

# COMMAND ----------

# DBTITLE 1,Harvest helpers (location resolution, NWS fetch, normalization)
import hashlib
import random
import re
import time
from datetime import UTC, datetime

import requests

HTTP_TIMEOUT = 30

session = requests.Session()
session.headers.update({"User-Agent": NWS_USER_AGENT, "Accept": "application/geo+json"})

_LATLON_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")


def resolve_location(raw: str) -> tuple[str, float, float]:
    """Return (label, lat, lon) for a "City, ST" string or a "lat,lon" pair.

    Falls back to the Open-Meteo geocoder for city names - a geocoder, not a
    weather source, so it doesn't count against the "single data source"
    requirement (see README_WEATHER.md).
    """
    match = _LATLON_RE.match(raw)
    if match:
        lat, lon = float(match.group(1)), float(match.group(2))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"lat/lon out of range: {raw!r}")
        return f"{lat:.4f},{lon:.4f}", lat, lon

    city = raw.split(",")[0].strip()
    resp = session.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "country_code": "US", "language": "en", "format": "json"},
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    results = resp.json().get("results") or []
    if not results:
        raise ValueError(f"Could not resolve location: {raw!r}")
    result = results[0]
    label = f"{result['name']}, {result.get('admin1', raw.split(',')[-1].strip())}"
    return label, float(result["latitude"]), float(result["longitude"])


def get_with_retry(url: str, params: dict | None = None, max_attempts: int = 3):
    """GET with explicit retry on 429/5xx (honoring Retry-After, else
    exponential backoff with jitter). A 404 means "not found here" - not
    fatal, returns None without retrying.
    """
    for attempt in range(max_attempts):
        resp = session.get(url, params=params, timeout=HTTP_TIMEOUT)
        if resp.status_code == 404:
            return None
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else (0.5 * (2**attempt)) + random.uniform(0, 0.25)
            time.sleep(delay)
            continue
        resp.raise_for_status()
        return resp
    resp.raise_for_status()
    return resp


def get_point(lat: float, lon: float) -> dict | None:
    resp = get_with_retry(f"{NWS_BASE_URL}/points/{lat:.4f},{lon:.4f}")
    if resp is None:
        return None
    props = resp.json()["properties"]
    rel = (props.get("relativeLocation") or {}).get("properties") or {}
    return {
        "office": props.get("gridId"),
        "grid_x": props.get("gridX"),
        "grid_y": props.get("gridY"),
        "state": rel.get("state"),
    }


def fetch_alerts(point: dict, lat: float, lon: float, limit: int) -> list[dict]:
    if NWS_ALERT_SCOPE == "state" and point.get("state"):
        resp = get_with_retry(f"{NWS_BASE_URL}/alerts/active", params={"area": point["state"]})
    else:
        resp = get_with_retry(f"{NWS_BASE_URL}/alerts/active", params={"point": f"{lat},{lon}"})
    if resp is None:
        return []
    return resp.json().get("features", [])[:limit]


def fetch_forecast(point: dict) -> dict | None:
    resp = get_with_retry(f"{NWS_BASE_URL}/gridpoints/{point['office']}/{point['grid_x']},{point['grid_y']}/forecast")
    if resp is None:
        return None
    return resp.json()["properties"]


def fetch_discussions(point: dict, limit: int) -> list[dict]:
    resp = get_with_retry(f"{NWS_BASE_URL}/products/types/AFD/locations/{point['office']}")
    if resp is None:
        return []
    products = []
    for item in resp.json().get("@graph", [])[: min(limit, 3)]:
        product_resp = get_with_retry(f"{NWS_BASE_URL}/products/{item['id']}")
        if product_resp is not None:
            products.append(product_resp.json())
    return products


def normalize_text(text: str) -> str:
    """Collapse runs of 3+ blank lines to 2 and strip trailing spaces per
    line - AFD products are fixed-width teletype text and chunk badly
    otherwise."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_nul_bytes(value):
    """Recursively remove NUL bytes (\\x00) from strings, dicts, and lists.

    Postgres text/varchar columns reject any \\x00 byte outright
    (`ValueError: A string literal cannot contain NUL (0x00) characters`),
    and jsonb rejects it too - so this must run on narrative text, the other
    free-text fields, and the raw payload (which round-trips arbitrary NWS
    JSON) before any of it reaches psycopg2.
    """
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {key: strip_nul_bytes(v) for key, v in value.items()}
    if isinstance(value, list):
        return [strip_nul_bytes(v) for v in value]
    return value


def alert_to_document(feature: dict, ctx: dict) -> dict | None:
    props = feature.get("properties", {})
    feature_id = feature.get("id") or props.get("id")
    if not feature_id:
        # A malformed feature with no id can't be a stable dedup key - skip
        # it rather than letting a null id reach the insert and take down
        # the whole batch.
        return None
    description = props.get("description") or ""
    instruction = props.get("instruction")
    narrative = normalize_text(description + (f"\n\n{instruction}" if instruction else ""))
    if not narrative:
        return None
    return {
        "id": feature_id,
        "location": ctx["label"],
        "latitude": ctx["lat"],
        "longitude": ctx["lon"],
        "state": ctx["state"],
        "office": ctx["office"],
        "source_type": "alert",
        "event": props.get("event"),
        "headline": props.get("headline"),
        "narrative_text": narrative,
        "severity": props.get("severity"),
        "urgency": props.get("urgency"),
        "certainty": props.get("certainty"),
        "issued_at": props.get("sent"),
        "effective_at": props.get("effective"),
        "expires_at": props.get("expires"),
        "payload": feature,
        "content_hash": content_hash(narrative),
    }


def forecast_period_to_document(period: dict, updated: str | None, ctx: dict) -> dict | None:
    narrative = normalize_text(period.get("detailedForecast") or "")
    if not narrative:
        return None
    start_time = period.get("startTime", "")
    suffix = hashlib.sha1(start_time.encode("utf-8")).hexdigest()[:12]
    doc_id = f"forecast:{ctx['office']}:{ctx['grid_x']},{ctx['grid_y']}:{period['number']}:{suffix}"
    return {
        "id": doc_id,
        "location": ctx["label"],
        "latitude": ctx["lat"],
        "longitude": ctx["lon"],
        "state": ctx["state"],
        "office": ctx["office"],
        "source_type": "forecast",
        "event": "Forecast",
        "headline": f"{period.get('name')} — {period.get('shortForecast')}",
        "narrative_text": narrative,
        "severity": None,
        "urgency": None,
        "certainty": None,
        "issued_at": updated,
        "effective_at": period.get("startTime"),
        "expires_at": period.get("endTime"),
        "payload": period,
        "content_hash": content_hash(narrative),
    }


def discussion_to_document(product: dict, ctx: dict) -> dict | None:
    narrative = normalize_text(product.get("productText") or "")
    if not narrative:
        return None
    return {
        "id": f"discussion:{product['id']}",
        "location": ctx["label"],
        "latitude": ctx["lat"],
        "longitude": ctx["lon"],
        "state": ctx["state"],
        "office": ctx["office"],
        "source_type": "discussion",
        "event": "Area Forecast Discussion",
        "headline": product.get("productName"),
        "narrative_text": narrative,
        "severity": None,
        "urgency": None,
        "certainty": None,
        "issued_at": product.get("issuanceTime"),
        "effective_at": None,
        "expires_at": None,
        "payload": product,
        "content_hash": content_hash(narrative),
    }

# COMMAND ----------

# DBTITLE 1,Run the harvest
seconds_between_requests = 60.0 / MAX_REQUESTS_PER_MINUTE

documents: list[dict] = []
errors: list[dict] = []
by_source_type = {"alert": 0, "forecast": 0, "discussion": 0}

for i, raw_location in enumerate(LOCATIONS):
    if i > 0:
        time.sleep(seconds_between_requests)
    try:
        label, lat, lon = resolve_location(raw_location)
        point = get_point(lat, lon)
        if point is None:
            errors.append({"location": raw_location, "error": "outside NWS coverage"})
            continue
        ctx = {"label": label, "lat": lat, "lon": lon, "state": point["state"], "office": point["office"],
               "grid_x": point["grid_x"], "grid_y": point["grid_y"]}

        if "alert" in SOURCE_TYPES:
            for feature in fetch_alerts(point, lat, lon, FETCH_LIMIT):
                doc = alert_to_document(feature, ctx)
                if doc:
                    documents.append(doc)
                    by_source_type["alert"] += 1

        if "forecast" in SOURCE_TYPES:
            forecast = fetch_forecast(point)
            if forecast:
                # The live /gridpoints/.../forecast response has no "updated"
                # key in properties - only "updateTime" (and "generatedAt").
                # Spec section 5 originally said `properties.updated`; that
                # was corrected against the real API response.
                updated = forecast.get("updated") or forecast.get("updateTime")
                for period in forecast.get("periods", []):
                    doc = forecast_period_to_document(period, updated, ctx)
                    if doc:
                        documents.append(doc)
                        by_source_type["forecast"] += 1

        if "discussion" in SOURCE_TYPES:
            for product in fetch_discussions(point, FETCH_LIMIT):
                doc = discussion_to_document(product, ctx)
                if doc:
                    documents.append(doc)
                    by_source_type["discussion"] += 1

    except Exception as exc:  # noqa: BLE001 - one bad location must not fail the whole run
        errors.append({"location": raw_location, "error": str(exc)})
        continue

# Strip NUL bytes before anything else touches these documents - a single
# \x00 in narrative text or the raw payload would otherwise abort the whole
# batch insert below.
documents = [strip_nul_bytes(doc) for doc in documents]

# Deduplicate by id within the batch - Postgres rejects ON CONFLICT when the
# same key appears twice in one VALUES statement.
documents = list({doc["id"]: doc for doc in documents}.values())

print(f"Harvested {len(documents)} documents from {len(LOCATIONS)} location(s): {by_source_type}")
if errors:
    print(f"Errors ({len(errors)}): {errors}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upsert documents into `weather_documents`
# MAGIC
# MAGIC Same `ON CONFLICT (id) DO UPDATE` shape as `weather_client.upsert_documents`
# MAGIC - re-running this notebook updates existing rows in place instead of
# MAGIC duplicating them.

# COMMAND ----------

# DBTITLE 1,Insert/update weather documents using psycopg2
from psycopg2.extras import Json, execute_values

if documents:
    rows = [
        (
            d["id"], d["location"], d["latitude"], d["longitude"], d["state"], d["office"],
            d["source_type"], d["event"], d["headline"], d["narrative_text"], d["severity"],
            d["urgency"], d["certainty"], d["issued_at"], d["effective_at"], d["expires_at"],
            Json(d["payload"]), d["content_hash"],
        )
        for d in documents
    ]

    insert_sql = f"""
        INSERT INTO {DOCUMENTS_TABLE} (id, location, latitude, longitude, state, office,
            source_type, event, headline, narrative_text, severity, urgency, certainty,
            issued_at, effective_at, expires_at, payload, content_hash, synced_at)
        VALUES %s
        ON CONFLICT (id) DO UPDATE SET
            location = EXCLUDED.location, latitude = EXCLUDED.latitude, longitude = EXCLUDED.longitude,
            state = EXCLUDED.state, office = EXCLUDED.office, source_type = EXCLUDED.source_type,
            event = EXCLUDED.event, headline = EXCLUDED.headline, narrative_text = EXCLUDED.narrative_text,
            severity = EXCLUDED.severity, urgency = EXCLUDED.urgency, certainty = EXCLUDED.certainty,
            issued_at = EXCLUDED.issued_at, effective_at = EXCLUDED.effective_at, expires_at = EXCLUDED.expires_at,
            payload = EXCLUDED.payload, content_hash = EXCLUDED.content_hash, synced_at = now()
    """
    template = "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, now())"

    conn = psycopg2.connect(lakebase_url)
    try:
        cur = conn.cursor()
        execute_values(cur, insert_sql, rows, template=template, page_size=100)
        conn.commit()
        print(f"Upserted {len(rows)} documents into {DOCUMENTS_TABLE}")
    finally:
        cur.close()
        conn.close()
else:
    print("No documents harvested - skipping upsert.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chunk and embed pending documents
# MAGIC
# MAGIC Mirrors `ingest_weather_embeddings.run_embedding_pass`, reimplemented
# MAGIC inline since this notebook cannot import the app package:
# MAGIC 1. Purge chunks whose `content_hash` no longer matches their document -
# MAGIC    **before** the pending-document query, or a changed document keeps
# MAGIC    its stale vectors forever (the anti-join only sees "zero rows").
# MAGIC 2. Select documents with no embedding rows yet.
# MAGIC 3. Chunk + encode (not threaded - sentence-transformers already batches
# MAGIC    and the work is GIL-bound; harvesting above is where I/O concurrency
# MAGIC    would pay off, not this CPU-bound step).
# MAGIC 4. Upsert vectors with an explicit `::vector` cast.

# COMMAND ----------

# DBTITLE 1,Chunking helper (mirrors embeddings.chunk_text)
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    size = max(1, size)
    step = max(1, size - overlap)
    stripped = text.strip()
    if not stripped:
        return []

    chunks: list[str] = []
    n = len(stripped)
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            window_len = end - start
            tail_start = start + int(window_len * 0.85)
            break_at = stripped.rfind(" ", tail_start, end)
            if break_at > start:
                end = break_at
        piece = stripped[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start += step

    return chunks if chunks else [stripped]

# COMMAND ----------

# DBTITLE 1,Load the embedding model
import os

os.environ["HF_HOME"] = "/tmp/.cache/huggingface"
os.environ["HF_HUB_CACHE"] = "/tmp/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/.cache/huggingface"

from sentence_transformers import SentenceTransformer

print(f"Loading embedding model {EMBEDDING_MODEL_NAME}...")
model = SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder="/tmp/.cache/huggingface")

# COMMAND ----------

# DBTITLE 1,Purge stale chunks, select pending documents
conn = psycopg2.connect(lakebase_url)
try:
    cur = conn.cursor()
    cur.execute(f"""
        DELETE FROM {EMBEDDINGS_TABLE} e
        USING {DOCUMENTS_TABLE} d
        WHERE e.document_id = d.id AND e.content_hash <> d.content_hash
    """)
    deleted_stale = cur.rowcount
    conn.commit()

    cur.execute(f"""
        SELECT d.id, d.content_hash, d.narrative_text
        FROM {DOCUMENTS_TABLE} d
        LEFT JOIN {EMBEDDINGS_TABLE} e ON e.document_id = d.id
        WHERE e.id IS NULL AND length(btrim(d.narrative_text)) > 0
        ORDER BY d.synced_at DESC
    """)
    colnames = [desc[0] for desc in cur.description]
    pending = [dict(zip(colnames, row, strict=True)) for row in cur.fetchall()]
finally:
    cur.close()
    conn.close()

print(f"Deleted {deleted_stale} stale chunk(s). {len(pending)} document(s) pending embedding.")

# COMMAND ----------

# DBTITLE 1,Chunk, embed, and upsert vectors
embed_rows: list[tuple] = []
total_chunks = 0
skipped = 0

for doc in pending:
    chunks = chunk_text(doc["narrative_text"])
    if not chunks:
        skipped += 1
        continue
    vectors = model.encode(chunks, batch_size=EMBED_BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False)
    # strict=True: a chunk/vector length mismatch would silently drop chunks.
    for chunk_index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
        vector_literal = "[" + ",".join(str(float(x)) for x in vector) + "]"
        embed_rows.append((
            f"{doc['id']}::{chunk_index}",
            doc["id"],
            chunk_index,
            chunk,
            doc["content_hash"],
            vector_literal,
            EMBEDDING_MODEL_NAME,
        ))
    total_chunks += len(chunks)

if embed_rows:
    insert_sql = f"""
        INSERT INTO {EMBEDDINGS_TABLE}
            (id, document_id, chunk_index, chunk_text, content_hash, embedding, model_name, created_at)
        VALUES %s
        ON CONFLICT (id) DO UPDATE SET
            chunk_text = EXCLUDED.chunk_text, content_hash = EXCLUDED.content_hash,
            embedding = EXCLUDED.embedding, model_name = EXCLUDED.model_name,
            created_at = now()
    """
    template = "(%s, %s, %s, %s, %s, %s::vector, %s, now())"

    conn = psycopg2.connect(lakebase_url)
    try:
        cur = conn.cursor()
        execute_values(cur, insert_sql, embed_rows, template=template, page_size=100)
        conn.commit()
    finally:
        cur.close()
        conn.close()

print(f"Embedded {total_chunks} chunk(s) across {len(pending) - skipped} document(s) ({skipped} skipped as empty).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

# DBTITLE 1,Final summary
print("=== Weather embedding ingest summary ===")
print(f"Locations processed:     {len(LOCATIONS)}")
print(f"Documents harvested:     {len(documents)} ({by_source_type})")
print(f"Harvest errors:          {len(errors)}")
print(f"Stale chunks deleted:    {deleted_stale}")
print(f"Documents embedded:      {len(pending) - skipped}")
print(f"Chunks written:          {total_chunks}")
print(f"Documents skipped:       {skipped} (empty narrative text)")
print(f"Run completed at:        {datetime.now(UTC).isoformat()}")
