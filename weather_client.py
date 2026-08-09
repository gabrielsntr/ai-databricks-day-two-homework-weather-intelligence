"""
Client for the National Weather Service API (api.weather.gov).

NWS needs no API key, but it does require a `User-Agent` header carrying
contact info - requests without one are rejected. Auth is therefore just a
header, applied to a per-thread `requests.Session` (one per worker - `Session`
isn't documented as thread-safe, and `harvest()` shares one `NWSClient`
across `settings.nws_max_workers` threads) at construction time, unlike
`massive_client.py`'s bearer token fetched from a Databricks secret scope.

Mirrors `massive_client.py`'s shape: a thin session wrapper plus typed fetch
helpers. Three product types are harvested per location - active alerts,
the multi-day forecast, and Area Forecast Discussion (AFD) narrative
products - normalized into a common `WeatherDocument` record and upserted
into Lakebase via `execute_values`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import requests
from psycopg2.extras import execute_values

import lakebase
from settings import get_settings

logger = logging.getLogger(__name__)

_LATLON_RE = re.compile(r"^\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*$")

# ~25 bundled US cities so common queries never need the Open-Meteo geocoder.
_BUILTIN_CITIES: dict[str, tuple[float, float, str]] = {
    "chicago, il": (41.8781, -87.6298, "Chicago, IL"),
    "austin, tx": (30.2672, -97.7431, "Austin, TX"),
    "miami, fl": (25.7617, -80.1918, "Miami, FL"),
    "denver, co": (39.7392, -104.9903, "Denver, CO"),
    "new york, ny": (40.7128, -74.0060, "New York, NY"),
    "los angeles, ca": (34.0522, -118.2437, "Los Angeles, CA"),
    "seattle, wa": (47.6062, -122.3321, "Seattle, WA"),
    "boston, ma": (42.3601, -71.0589, "Boston, MA"),
    "san francisco, ca": (37.7749, -122.4194, "San Francisco, CA"),
    "houston, tx": (29.7604, -95.3698, "Houston, TX"),
    "phoenix, az": (33.4484, -112.0740, "Phoenix, AZ"),
    "philadelphia, pa": (39.9526, -75.1652, "Philadelphia, PA"),
    "san antonio, tx": (29.4241, -98.4936, "San Antonio, TX"),
    "san diego, ca": (32.7157, -117.1611, "San Diego, CA"),
    "dallas, tx": (32.7767, -96.7970, "Dallas, TX"),
    "atlanta, ga": (33.7490, -84.3880, "Atlanta, GA"),
    "minneapolis, mn": (44.9778, -93.2650, "Minneapolis, MN"),
    "detroit, mi": (42.3314, -83.0458, "Detroit, MI"),
    "portland, or": (45.5152, -122.6784, "Portland, OR"),
    "las vegas, nv": (36.1699, -115.1398, "Las Vegas, NV"),
    "new orleans, la": (29.9511, -90.0715, "New Orleans, LA"),
    "kansas city, mo": (39.0997, -94.5786, "Kansas City, MO"),
    "nashville, tn": (36.1627, -86.7816, "Nashville, TN"),
    "salt lake city, ut": (40.7608, -111.8910, "Salt Lake City, UT"),
    "washington, dc": (38.9072, -77.0369, "Washington, DC"),
}

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3


class LocationNotFound(ValueError):
    """Raised when a location string could not be resolved to lat/lon."""


@dataclass(frozen=True)
class Location:
    """A resolved geographic point with a canonical display label."""

    label: str
    latitude: float
    longitude: float


@dataclass
class GridPoint:
    """NWS grid coordinates for a resolved location, from /points/{lat,lon}."""

    office: str
    grid_x: int
    grid_y: int
    forecast_office_url: str | None
    city: str | None
    state: str | None
    latitude: float
    longitude: float
    label: str


@dataclass
class WeatherDocument:
    """A single normalized weather text record, ready to upsert."""

    id: str
    location: str
    latitude: float | None
    longitude: float | None
    state: str | None
    office: str | None
    source_type: str  # "alert" | "forecast" | "discussion"
    event: str | None
    headline: str | None
    narrative_text: str
    severity: str | None
    urgency: str | None
    certainty: str | None
    issued_at: str | None
    effective_at: str | None
    expires_at: str | None
    payload: dict
    content_hash: str


@dataclass
class HarvestResult:
    """Aggregate outcome of a `harvest()` run across multiple locations."""

    documents: list[WeatherDocument] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    by_source_type: dict[str, int] = field(default_factory=dict)


class _RateLimiter:
    """Thread-safe token-bucket limiter capped at N requests/second.

    Shared across every request `harvest()` fans out via ThreadPoolExecutor,
    so all threads serialize through the same lock before hitting the API.
    """

    def __init__(self, requests_per_second: float) -> None:
        self._min_interval = 1.0 / requests_per_second if requests_per_second > 0 else 0.0
        self._lock = threading.Lock()
        self._last_call = 0.0

    def acquire(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._last_call + self._min_interval - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._last_call = now


_LOCATION_CACHE_MAX_SIZE = 1024

# An `OrderedDict` used as an LRU: `raw` is attacker-influenced (it comes
# straight from POST /weather/sync's `locations` array), so an unbounded
# dict here would let a caller grow process memory without limit just by
# sending distinct location strings. `move_to_end` on every hit/insert plus
# evicting from the front once over the cap keeps it bounded.
_location_cache: OrderedDict[str, Location] = OrderedDict()
_location_cache_lock = threading.Lock()


def _location_cache_get(key: str) -> Location | None:
    with _location_cache_lock:
        location = _location_cache.get(key)
        if location is not None:
            _location_cache.move_to_end(key)
        return location


def _location_cache_put(key: str, location: Location) -> None:
    with _location_cache_lock:
        _location_cache[key] = location
        _location_cache.move_to_end(key)
        while len(_location_cache) > _LOCATION_CACHE_MAX_SIZE:
            _location_cache.popitem(last=False)


def _validate_latlon(lat: float, lon: float) -> None:
    if any(math.isnan(v) or math.isinf(v) for v in (lat, lon)):
        raise LocationNotFound(f"Invalid coordinates: {lat}, {lon}")
    if not (-90.0 <= lat <= 90.0):
        raise LocationNotFound(f"Latitude out of range: {lat}")
    if not (-180.0 <= lon <= 180.0):
        raise LocationNotFound(f"Longitude out of range: {lon}")


def resolve_location(
    raw: str,
    session: requests.Session | None = None,
    limiter: _RateLimiter | None = None,
) -> Location:
    """Resolve a free-form location string into a `Location`.

    Order: literal "lat,lon" -> bundled city table -> Open-Meteo geocoder.
    Open-Meteo is used purely as a geocoder (name -> coordinates), never as
    a source of weather content, so it does not count against the
    single-weather-source requirement. Resolutions are cached in-process
    (bounded, LRU-evicted).

    `limiter`, when given, is acquired right before the geocoder call only -
    the lat/lon, cache-hit, and bundled-city paths never touch the network,
    so they stay instant. Callers that fan out across many locations (e.g.
    `harvest()`) should pass the same limiter their NWS calls use, so an
    unauthenticated guest on a free geocoding service isn't hit at full
    worker concurrency.
    """
    key = raw.strip().lower()
    cached = _location_cache_get(key)
    if cached is not None:
        return cached

    if _LATLON_RE.match(raw):
        lat_str, lon_str = (part.strip() for part in raw.split(","))
        lat, lon = float(lat_str), float(lon_str)
        _validate_latlon(lat, lon)
        location = Location(label=f"{lat:.4f},{lon:.4f}", latitude=lat, longitude=lon)
        _location_cache_put(key, location)
        return location

    builtin = _BUILTIN_CITIES.get(key)
    if builtin is not None:
        lat, lon, label = builtin
        location = Location(label=label, latitude=lat, longitude=lon)
        _location_cache_put(key, location)
        return location

    settings = get_settings()
    sess = session or requests.Session()
    if limiter is not None:
        limiter.acquire()
    try:
        resp = sess.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": raw, "count": 1, "country_code": "US", "language": "en", "format": "json"},
            timeout=settings.http_timeout,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise LocationNotFound(f"Could not resolve location {raw!r}: {exc}") from exc

    results = data.get("results") or []
    if not results:
        raise LocationNotFound(f"Could not resolve location {raw!r}: no geocoding match")

    result = results[0]
    lat, lon = float(result["latitude"]), float(result["longitude"])
    _validate_latlon(lat, lon)
    state = result.get("admin1") or result.get("admin1_code") or ""
    name = result.get("name", raw)
    label = f"{name}, {state}" if state else name
    location = Location(label=label, latitude=lat, longitude=lon)
    _location_cache_put(key, location)
    return location


class NWSClient:
    """Thin wrapper around api.weather.gov with retry, rate limiting, and
    typed fetch helpers for alerts, forecasts, and AFD discussions."""

    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.nws_base_url.rstrip("/")
        self.timeout = settings.http_timeout
        self.alert_scope = settings.nws_alert_scope
        self._headers = {
            "User-Agent": settings.nws_user_agent,
            "Accept": "application/geo+json",
        }
        # One `requests.Session` per worker thread, not one shared across
        # all of them: `Session` is not documented as thread-safe, and
        # `harvest()` runs every location on its own thread against the
        # same `NWSClient` (the geocoder call in `resolve_location` reuses
        # this session too). `threading.local()` gives each thread its own
        # lazily-created instance while `_limiter` below still serializes
        # the actual request rate across all of them.
        self._thread_local = threading.local()
        self._limiter = _RateLimiter(settings.nws_requests_per_second)

    @property
    def _session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(self._headers)
            self._thread_local.session = session
        return session

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict | None:
        """GET with retry on 429/5xx, honoring Retry-After. 404 -> None, not retried."""
        url = f"{self.base_url}{path}" if path.startswith("/") else path
        last_exc: Exception | None = None

        for attempt in range(_MAX_ATTEMPTS):
            self._limiter.acquire()
            try:
                resp = self._session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == _MAX_ATTEMPTS - 1:
                    raise
                time.sleep(0.5 * 2**attempt)
                continue

            if resp.status_code == 404:
                return None

            if resp.status_code in _RETRY_STATUSES:
                last_exc = requests.HTTPError(f"{resp.status_code} from {url}")
                if attempt == _MAX_ATTEMPTS - 1:
                    resp.raise_for_status()
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = 0.5 * 2**attempt
                else:
                    delay = 0.5 * 2**attempt
                time.sleep(delay)
                continue

            resp.raise_for_status()
            return resp.json()

        if last_exc is not None:
            raise last_exc
        return None

    def get_point(self, lat: float, lon: float) -> GridPoint | None:
        """GET /points/{lat,lon}. 404 means outside NWS (US) coverage -> None."""
        data = self._get(f"/points/{lat:.4f},{lon:.4f}")
        if data is None:
            return None
        props = data.get("properties", {})
        rel = props.get("relativeLocation", {}).get("properties", {})
        return GridPoint(
            office=props.get("gridId", ""),
            grid_x=props.get("gridX", 0),
            grid_y=props.get("gridY", 0),
            forecast_office_url=props.get("forecastOffice"),
            city=rel.get("city"),
            state=rel.get("state"),
            latitude=lat,
            longitude=lon,
            label=f"{lat:.4f},{lon:.4f}",
        )

    def is_state_scoped(self, point: GridPoint) -> bool:
        """True when `fetch_alerts` will query by state rather than by point.

        Shared with `_harvest_one_location` so the normalizer can be told,
        deterministically, whether a given batch of alerts came back as a
        statewide sweep (and therefore cannot be attributed to `point`'s city).
        """
        return self.alert_scope == "state" and bool(point.state)

    def fetch_alerts(self, point: GridPoint, limit: int) -> list[dict]:
        """GET /alerts/active, scoped by state (default) or by point."""
        if self.is_state_scoped(point):
            params = {"area": point.state}
        else:
            params = {"point": f"{point.latitude},{point.longitude}"}
        data = self._get("/alerts/active", params=params)
        if data is None:
            return []
        return data.get("features", [])[:limit]

    def fetch_forecast(self, point: GridPoint) -> dict | None:
        """GET /gridpoints/{office}/{x},{y}/forecast -> raw `properties` dict."""
        data = self._get(f"/gridpoints/{point.office}/{point.grid_x},{point.grid_y}/forecast")
        if data is None:
            return None
        return data.get("properties")

    def fetch_discussions(self, point: GridPoint, limit: int) -> list[dict]:
        """List AFD products for the office, then fetch each product's text.

        Two-step fetch: /products/types/AFD/locations/{office} returns
        metadata only (id, issuanceTime, productName - no body text); the
        narrative lives behind a second GET to /products/{id}.
        """
        listing = self._get(f"/products/types/AFD/locations/{point.office}")
        if listing is None:
            return []
        entries = listing.get("@graph", [])[: min(limit, 3)]

        products: list[dict] = []
        for entry in entries:
            product_id = entry.get("id")
            if not product_id:
                continue
            product = self._get(f"/products/{product_id}")
            if product is not None:
                products.append(product)
        return products


def _strip_nul(value: Any) -> Any:
    """Postgres rejects the NUL (0x00) byte in both `text` and `jsonb`
    columns, and NWS text can contain it in the wild. Recurses over dicts
    and lists so one call also sanitizes the raw `payload` blob, not just
    flat text fields - a single embedded NUL must not abort the whole
    upsert batch the way a bad alert id used to.
    """
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {k: _strip_nul(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_nul(v) for v in value]
    return value


def _normalize_narrative(text: str) -> str:
    """Collapse 3+ blank lines to 2 and strip trailing whitespace per line.

    AFD products are fixed-width teletype text full of trailing spaces and
    long blank-line runs; left as-is they chunk badly downstream. Also
    strips NUL bytes before hashing/storing, so `content_hash` is computed
    over the same text that ends up in `narrative_text`.
    """
    text = _strip_nul(text)
    lines = [line.rstrip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _content_hash(narrative_text: str) -> str:
    return hashlib.sha256(narrative_text.encode("utf-8")).hexdigest()


def _finalize_document(doc: WeatherDocument) -> WeatherDocument:
    """Strip NUL bytes from every remaining free-text field and the raw
    payload before a normalized document leaves this module - `narrative_text`
    is already NUL-free via `_normalize_narrative`, but `location`, `headline`,
    `event`, and the rest still carry text straight from the NWS response.
    """
    doc.id = _strip_nul(doc.id)
    doc.location = _strip_nul(doc.location)
    doc.state = _strip_nul(doc.state)
    doc.office = _strip_nul(doc.office)
    doc.event = _strip_nul(doc.event)
    doc.headline = _strip_nul(doc.headline)
    doc.severity = _strip_nul(doc.severity)
    doc.urgency = _strip_nul(doc.urgency)
    doc.certainty = _strip_nul(doc.certainty)
    doc.issued_at = _strip_nul(doc.issued_at)
    doc.effective_at = _strip_nul(doc.effective_at)
    doc.expires_at = _strip_nul(doc.expires_at)
    doc.payload = _strip_nul(doc.payload)
    return doc


def _document_from_alert(
    feature: dict,
    location: Location,
    point: GridPoint,
    *,
    state_scoped: bool = False,
    skipped: list[dict] | None = None,
) -> WeatherDocument | None:
    """Normalize one alert feature. Returns None for an empty narrative or a
    missing/invalid id - the latter is also recorded in `skipped` (when
    given) so the caller can surface it in `HarvestResult.errors` instead of
    letting a single unusable row take down the whole upsert batch.
    """
    props = feature.get("properties", {})
    description = (props.get("description") or "").strip()
    instruction = (props.get("instruction") or "").strip()
    narrative = description
    if instruction:
        narrative = f"{narrative}\n\n{instruction}" if narrative else instruction
    narrative = _normalize_narrative(narrative)
    if not narrative:
        return None

    alert_id = props.get("id") or feature.get("id")
    if isinstance(alert_id, str):
        alert_id = _strip_nul(alert_id)
    if not isinstance(alert_id, str) or not alert_id:
        if skipped is not None:
            skipped.append(
                {
                    "location": location.label,
                    "error": f"skipped alert with missing/invalid id (event={props.get('event')!r})",
                }
            )
        return None

    headline = props.get("headline")
    area_desc = props.get("areaDesc")

    # A state-scoped query (/alerts/active?area={state}) returns every
    # statewide alert for that state, not just ones near the requesting
    # city, so stamping `location`/`latitude`/`longitude`/`office` with the
    # requesting point misrepresents where the alert actually applies. It
    # also makes the stored row nondeterministic, since several cities in
    # the same state fetch the identical alert id and whichever city's
    # fetch completes last would otherwise win. Label the point-derived
    # fields with the state - the real scope of the query - instead, which
    # is identical no matter which in-state city triggered the fetch, and
    # fold the NWS `areaDesc` (the authoritative area description) into the
    # headline so the true area still reaches search results and RAG context.
    if state_scoped:
        doc_location = f"{point.state} (statewide)" if point.state else location.label
        doc_latitude = None
        doc_longitude = None
        doc_office = None
        if area_desc:
            headline = f"{headline} (areas: {area_desc})" if headline else f"Areas: {area_desc}"
    else:
        doc_location = location.label
        doc_latitude = location.latitude
        doc_longitude = location.longitude
        doc_office = point.office

    return _finalize_document(
        WeatherDocument(
            id=alert_id,
            location=doc_location,
            latitude=doc_latitude,
            longitude=doc_longitude,
            state=point.state,
            office=doc_office,
            source_type="alert",
            event=props.get("event"),
            headline=headline,
            narrative_text=narrative,
            severity=props.get("severity"),
            urgency=props.get("urgency"),
            certainty=props.get("certainty"),
            issued_at=props.get("sent"),
            effective_at=props.get("effective"),
            expires_at=props.get("expires"),
            payload=feature,
            content_hash=_content_hash(narrative),
        )
    )


def _document_from_forecast_period(
    period: dict,
    forecast_props: dict,
    location: Location,
    point: GridPoint,
    *,
    skipped: list[dict] | None = None,
) -> WeatherDocument | None:
    """Normalize one forecast period. Returns None for an empty narrative or
    a missing `number`/`startTime` - both participate in `doc_id`, and
    unlike office/grid (which default to a real, if empty/zero, value from
    `GridPoint`), a missing `number` has no safe default: `f"...:{None}:..."`
    would embed the literal string "None" and, worse, several periods
    missing both fields would all collide onto the same id. Recorded in
    `skipped` (when given) rather than dropped silently - see
    `_document_from_alert` for the same policy on alerts.
    """
    narrative = _normalize_narrative(period.get("detailedForecast") or "")
    if not narrative:
        return None

    number = period.get("number")
    start_time = period.get("startTime")
    if number is None or not isinstance(start_time, str) or not start_time:
        if skipped is not None:
            skipped.append(
                {
                    "location": location.label,
                    "error": f"skipped forecast period with missing number/startTime (name={period.get('name')!r})",
                }
            )
        return None

    period_hash = hashlib.sha1(start_time.encode("utf-8")).hexdigest()[:12]
    doc_id = f"forecast:{point.office}:{point.grid_x},{point.grid_y}:{number}:{period_hash}"

    # The live schema uses `updateTime`, not `updated` as originally
    # documented - fall back across both so the field is populated either way.
    issued_at = forecast_props.get("updated") or forecast_props.get("updateTime")

    name = period.get("name")
    short_forecast = period.get("shortForecast")
    if name and short_forecast:
        headline = f"{name}: {short_forecast}"
    elif name:
        headline = name
    elif short_forecast:
        headline = short_forecast
    else:
        headline = "Forecast period (details unavailable)"

    return _finalize_document(
        WeatherDocument(
            id=doc_id,
            location=location.label,
            latitude=location.latitude,
            longitude=location.longitude,
            state=point.state,
            office=point.office,
            source_type="forecast",
            event="Forecast",
            headline=headline,
            narrative_text=narrative,
            severity=None,
            urgency=None,
            certainty=None,
            issued_at=issued_at,
            effective_at=period.get("startTime"),
            expires_at=period.get("endTime"),
            payload=period,
            content_hash=_content_hash(narrative),
        )
    )


def _document_from_discussion(
    product: dict,
    location: Location,
    point: GridPoint,
    *,
    skipped: list[dict] | None = None,
) -> WeatherDocument | None:
    """Normalize one AFD product. Returns None for an empty narrative or a
    missing/invalid product id.

    Unlike a missing alert id, a missing product id here would NOT violate a
    DB constraint - `f"discussion:{None}"` is a perfectly valid, non-null
    string - which is exactly why it's dangerous: several malformed products
    in one sync would all collapse onto the literal id "discussion:None",
    the batch dedupe keeps only the last one, and the rest are lost with no
    error anywhere. A document we can't stably identify can't be
    deduplicated correctly across syncs either, so it's dropped and recorded
    in `skipped` (when given) rather than given a synthetic id.
    """
    narrative = _normalize_narrative(product.get("productText") or "")
    if not narrative:
        return None

    product_id = product.get("id")
    if not isinstance(product_id, str) or not product_id:
        if skipped is not None:
            skipped.append(
                {
                    "location": location.label,
                    "error": (
                        "skipped discussion with missing/invalid id "
                        f"(productName={product.get('productName')!r}, "
                        f"issuanceTime={product.get('issuanceTime')!r}, office={point.office!r})"
                    ),
                }
            )
        return None

    return _finalize_document(
        WeatherDocument(
            id=f"discussion:{product_id}",
            location=location.label,
            latitude=location.latitude,
            longitude=location.longitude,
            state=point.state,
            office=point.office,
            source_type="discussion",
            event="Area Forecast Discussion",
            headline=product.get("productName"),
            narrative_text=narrative,
            severity=None,
            urgency=None,
            certainty=None,
            issued_at=product.get("issuanceTime"),
            effective_at=None,
            expires_at=None,
            payload=product,
            content_hash=_content_hash(narrative),
        )
    )


def _harvest_one_location(
    client: NWSClient, raw_location: str, limit: int, source_types: Sequence[str]
) -> tuple[list[WeatherDocument], list[dict]]:
    """Returns `(documents, skipped)` - `skipped` carries per-document
    issues (e.g. an alert with no id) that don't fail the whole location,
    unlike the `ValueError` this function raises for a location that's
    entirely outside NWS coverage."""
    location = resolve_location(raw_location, session=client._session, limiter=client._limiter)
    point = client.get_point(location.latitude, location.longitude)
    if point is None:
        raise ValueError(f"{location.label} is outside NWS coverage")

    docs: list[WeatherDocument] = []
    skipped: list[dict] = []

    if "alert" in source_types:
        state_scoped = client.is_state_scoped(point)
        for feature in client.fetch_alerts(point, limit):
            doc = _document_from_alert(feature, location, point, state_scoped=state_scoped, skipped=skipped)
            if doc is not None:
                docs.append(doc)

    if "forecast" in source_types:
        forecast_props = client.fetch_forecast(point)
        if forecast_props is not None:
            for period in forecast_props.get("periods", [])[:limit]:
                doc = _document_from_forecast_period(period, forecast_props, location, point, skipped=skipped)
                if doc is not None:
                    docs.append(doc)

    if "discussion" in source_types:
        for product in client.fetch_discussions(point, limit):
            doc = _document_from_discussion(product, location, point, skipped=skipped)
            if doc is not None:
                docs.append(doc)

    return docs, skipped


_ALL_SOURCE_TYPES = ("alert", "forecast", "discussion")


def harvest(
    locations: Sequence[str],
    limit: int = 50,
    source_types: Sequence[str] | None = None,
) -> HarvestResult:
    """Fan out across `locations`, fetching each requested source type.

    Every location runs on its own worker in a shared ThreadPoolExecutor
    (`settings.nws_max_workers`), but all HTTP calls funnel through one
    NWSClient / rate limiter so the aggregate request rate stays capped
    regardless of worker count. A failure for one location is recorded in
    `.errors` and never aborts the run - and so is a per-document issue
    (e.g. an alert with no id) that would otherwise have reached
    `upsert_documents` and failed the whole batch.
    """
    settings = get_settings()
    types = tuple(source_types) if source_types else _ALL_SOURCE_TYPES
    client = NWSClient()
    result = HarvestResult()

    with ThreadPoolExecutor(max_workers=settings.nws_max_workers) as pool:
        futures = {
            pool.submit(_harvest_one_location, client, loc, limit, types): loc for loc in locations
        }
        for future in as_completed(futures):
            loc = futures[future]
            try:
                docs, skipped = future.result()
            except Exception as exc:  # one bad location must not fail the run
                # A one-line summary at WARNING, not a full traceback: an
                # unbounded `locations` array (fixed at the schema level
                # elsewhere) can mean thousands of failures in one request,
                # and exc_info=True per failure would turn that into
                # megabytes of stack traces against our own logs. The
                # traceback is still available at DEBUG for local digging.
                logger.warning("harvest failed for location %r: %s", loc, exc)
                logger.debug("harvest failure detail for location %r", loc, exc_info=True)
                result.errors.append({"location": loc, "error": str(exc)})
                continue
            result.documents.extend(docs)
            result.errors.extend(skipped)

    for doc in result.documents:
        result.by_source_type[doc.source_type] = result.by_source_type.get(doc.source_type, 0) + 1

    return result


def upsert_documents(docs: Sequence[WeatherDocument]) -> int:
    """Upsert documents into `weather_documents` via a single execute_values statement.

    Deduplicates by `id` within the batch first (last write wins) - Postgres
    rejects ON CONFLICT ... DO UPDATE when the same key appears twice in one
    statement.
    """
    if not docs:
        return 0

    settings = get_settings()
    table = lakebase._validate_identifier(settings.documents_table)

    deduped: dict[str, WeatherDocument] = {}
    for doc in docs:
        deduped[doc.id] = doc
    unique_docs = list(deduped.values())

    rows = [
        (
            doc.id,
            doc.location,
            doc.latitude,
            doc.longitude,
            doc.state,
            doc.office,
            doc.source_type,
            doc.event,
            doc.headline,
            doc.narrative_text,
            doc.severity,
            doc.urgency,
            doc.certainty,
            doc.issued_at,
            doc.effective_at,
            doc.expires_at,
            json.dumps(doc.payload),
            doc.content_hash,
        )
        for doc in unique_docs
    ]

    sql = f"""
        INSERT INTO {table} (id, location, latitude, longitude, state, office,
            source_type, event, headline, narrative_text, severity, urgency, certainty,
            issued_at, effective_at, expires_at, payload, content_hash, synced_at)
        VALUES %s
        ON CONFLICT (id) DO UPDATE SET
            location = EXCLUDED.location,
            latitude = EXCLUDED.latitude,
            longitude = EXCLUDED.longitude,
            state = EXCLUDED.state,
            office = EXCLUDED.office,
            source_type = EXCLUDED.source_type,
            event = EXCLUDED.event,
            headline = EXCLUDED.headline,
            narrative_text = EXCLUDED.narrative_text,
            severity = EXCLUDED.severity,
            urgency = EXCLUDED.urgency,
            certainty = EXCLUDED.certainty,
            issued_at = EXCLUDED.issued_at,
            effective_at = EXCLUDED.effective_at,
            expires_at = EXCLUDED.expires_at,
            payload = EXCLUDED.payload,
            content_hash = EXCLUDED.content_hash,
            synced_at = now()
    """
    template = "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, now())"

    with lakebase.get_connection() as conn, conn.cursor() as cur:
        execute_values(cur, sql, rows, template=template, page_size=100)
        conn.commit()

    return len(unique_docs)
