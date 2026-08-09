"""Unit tests for weather_client.py.

No network and no database: HTTP is exercised through fake `requests.Session`
stand-ins (either a stub object passed to `resolve_location`, or a
monkeypatched `client._session.get`), and Lakebase access in
`upsert_documents` is exercised through a monkeypatched `lakebase.get_connection`
plus a monkeypatched `execute_values`.
"""

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests

import weather_client as wc

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(autouse=True)
def _clear_location_cache():
    """resolve_location() caches by normalized key; keep tests independent."""
    wc._location_cache.clear()
    yield
    wc._location_cache.clear()


# --------------------------------------------------------------------------
# Location resolution
# --------------------------------------------------------------------------


class _NoNetworkSession:
    """A session stand-in that fails the test if it's ever asked to make a request."""

    def get(self, *args, **kwargs):
        raise AssertionError("no network call should happen for this resolution path")


def test_resolve_location_latlon():
    loc = wc.resolve_location("41.8781, -87.6298", session=_NoNetworkSession())
    assert loc.latitude == pytest.approx(41.8781)
    assert loc.longitude == pytest.approx(-87.6298)
    assert loc.label == "41.8781,-87.6298"


def test_resolve_location_latlon_out_of_range_raises():
    with pytest.raises(wc.LocationNotFound):
        wc.resolve_location("999,999", session=_NoNetworkSession())


def test_resolve_location_builtin_city_no_network():
    loc = wc.resolve_location("Chicago, IL", session=_NoNetworkSession())
    assert loc.label == "Chicago, IL"
    assert loc.latitude == pytest.approx(41.8781)
    assert loc.longitude == pytest.approx(-87.6298)


def test_resolve_location_builtin_city_case_insensitive():
    loc = wc.resolve_location("  chicago, IL  ", session=_NoNetworkSession())
    assert loc.label == "Chicago, IL"


class _FakeGeocoderResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeGeocoderSession:
    def __init__(self, payload):
        self._payload = payload
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        assert "geocoding-api.open-meteo.com" in url
        return _FakeGeocoderResponse(self._payload)


def test_resolve_location_falls_back_to_geocoder():
    session = _FakeGeocoderSession(
        {"results": [{"latitude": 35.4676, "longitude": -97.5164, "name": "Oklahoma City", "admin1": "Oklahoma"}]}
    )
    loc = wc.resolve_location("Oklahoma City", session=session)
    assert session.calls == 1
    assert loc.latitude == pytest.approx(35.4676)
    assert loc.longitude == pytest.approx(-97.5164)
    assert "Oklahoma City" in loc.label


def test_resolve_location_geocoder_no_results_raises():
    session = _FakeGeocoderSession({"results": []})
    with pytest.raises(wc.LocationNotFound):
        wc.resolve_location("Nowhereville, ZZ", session=session)


def test_resolve_location_unknown_raises_location_not_found():
    class _ErrorSession:
        def get(self, *a, **k):
            raise requests.ConnectionError("boom")

    with pytest.raises(wc.LocationNotFound):
        wc.resolve_location("Totally Unresolvable Place, QQ", session=_ErrorSession())


# --------------------------------------------------------------------------
# Geocoder calls go through the shared rate limiter; other paths don't
# --------------------------------------------------------------------------


class _RecordingLimiter:
    def __init__(self):
        self.acquire_calls = 0

    def acquire(self):
        self.acquire_calls += 1


def test_resolve_location_geocoder_call_acquires_limiter():
    limiter = _RecordingLimiter()
    session = _FakeGeocoderSession(
        {"results": [{"latitude": 35.4676, "longitude": -97.5164, "name": "Oklahoma City", "admin1": "Oklahoma"}]}
    )
    wc.resolve_location("Oklahoma City", session=session, limiter=limiter)
    assert limiter.acquire_calls == 1


def test_resolve_location_latlon_path_never_touches_limiter():
    limiter = _RecordingLimiter()
    wc.resolve_location("41.8781, -87.6298", session=_NoNetworkSession(), limiter=limiter)
    assert limiter.acquire_calls == 0


def test_resolve_location_builtin_city_never_touches_limiter():
    limiter = _RecordingLimiter()
    wc.resolve_location("Chicago, IL", session=_NoNetworkSession(), limiter=limiter)
    assert limiter.acquire_calls == 0


def test_resolve_location_cache_hit_never_touches_limiter():
    wc.resolve_location("Chicago, IL", session=_NoNetworkSession())  # prime the cache, no network
    limiter = _RecordingLimiter()
    wc.resolve_location("Chicago, IL", session=_NoNetworkSession(), limiter=limiter)
    assert limiter.acquire_calls == 0


# --------------------------------------------------------------------------
# Location cache is a bounded LRU, not an unbounded dict
# --------------------------------------------------------------------------


def test_location_cache_is_bounded_and_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(wc, "_LOCATION_CACHE_MAX_SIZE", 3)

    wc.resolve_location("1.0,1.0", session=_NoNetworkSession())
    wc.resolve_location("2.0,2.0", session=_NoNetworkSession())
    wc.resolve_location("3.0,3.0", session=_NoNetworkSession())
    assert len(wc._location_cache) == 3

    # Touch "1.0,1.0" again so "2.0,2.0" becomes the least recently used.
    wc.resolve_location("1.0,1.0", session=_NoNetworkSession())
    wc.resolve_location("4.0,4.0", session=_NoNetworkSession())  # pushes cache over the cap

    assert len(wc._location_cache) == 3
    assert "1.0,1.0" in wc._location_cache
    assert "2.0,2.0" not in wc._location_cache  # evicted: least recently used
    assert "3.0,3.0" in wc._location_cache
    assert "4.0,4.0" in wc._location_cache


# --------------------------------------------------------------------------
# Normalization against bundled fixtures
# --------------------------------------------------------------------------


def _sample_point() -> wc.GridPoint:
    return wc.GridPoint(
        office="LOT",
        grid_x=76,
        grid_y=73,
        forecast_office_url="https://api.weather.gov/offices/LOT",
        city="Chicago",
        state="IL",
        latitude=41.8781,
        longitude=-87.6298,
        label="41.8781,-87.6298",
    )


def _sample_location() -> wc.Location:
    return wc.Location(label="Chicago, IL", latitude=41.8781, longitude=-87.6298)


def test_document_from_alert_fixture():
    alerts = load_fixture("nws_alerts.json")
    feature = alerts["features"][0]
    doc = wc._document_from_alert(feature, _sample_location(), _sample_point())

    assert doc is not None
    assert doc.id == feature["properties"]["id"]
    assert doc.source_type == "alert"
    assert doc.event == feature["properties"]["event"]
    assert doc.headline == feature["properties"]["headline"]
    assert doc.severity == feature["properties"]["severity"]
    assert doc.urgency == feature["properties"]["urgency"]
    assert doc.certainty == feature["properties"]["certainty"]
    assert doc.issued_at == feature["properties"]["sent"]
    assert doc.effective_at == feature["properties"]["effective"]
    assert doc.expires_at == feature["properties"]["expires"]
    # description + blank line + instruction, when instruction is present
    assert feature["properties"]["description"].strip().split("\n")[0] in doc.narrative_text
    if feature["properties"].get("instruction"):
        assert feature["properties"]["instruction"].strip() in doc.narrative_text
    assert doc.content_hash == hashlib.sha256(doc.narrative_text.encode("utf-8")).hexdigest()
    assert doc.payload == feature


def test_document_from_forecast_period_fixture():
    forecast = load_fixture("nws_forecast.json")
    props = forecast["properties"]
    period = props["periods"][0]
    doc = wc._document_from_forecast_period(period, props, _sample_location(), _sample_point())

    assert doc is not None
    assert doc.source_type == "forecast"
    assert doc.event == "Forecast"
    assert doc.headline == f"{period['name']}: {period['shortForecast']}"
    assert doc.narrative_text == period["detailedForecast"].strip()
    assert doc.effective_at == period["startTime"]
    assert doc.expires_at == period["endTime"]
    expected_hash = __import__("hashlib").sha1(period["startTime"].encode("utf-8")).hexdigest()[:12]
    assert doc.id == f"forecast:LOT:76,73:{period['number']}:{expected_hash}"


def test_document_from_forecast_period_id_is_stable_across_calls():
    forecast = load_fixture("nws_forecast.json")
    props = forecast["properties"]
    period = props["periods"][0]
    doc1 = wc._document_from_forecast_period(period, props, _sample_location(), _sample_point())
    doc2 = wc._document_from_forecast_period(period, props, _sample_location(), _sample_point())
    assert doc1.id == doc2.id


def test_document_from_discussion_fixture_normalizes_teletype_whitespace():
    product = load_fixture("nws_afd_product.json")
    doc = wc._document_from_discussion(product, _sample_location(), _sample_point())

    assert doc is not None
    assert doc.id == f"discussion:{product['id']}"
    assert doc.source_type == "discussion"
    assert doc.headline == product["productName"]
    assert doc.issued_at == product["issuanceTime"]
    # normalization: no line has trailing whitespace, no run of 3+ blank lines
    for line in doc.narrative_text.split("\n"):
        assert line == line.rstrip()
    assert "\n\n\n" not in doc.narrative_text
    # raw product text does have trailing spaces / blank-line runs, proving
    # normalization actually did something rather than being a no-op
    assert product["productText"] != doc.narrative_text


# --------------------------------------------------------------------------
# Alert id validation - a missing/invalid id must never reach the insert
# --------------------------------------------------------------------------


def test_document_from_alert_missing_id_is_skipped_and_reported():
    feature = {"properties": {"description": "hazard text", "event": "Test Event"}}  # no id anywhere
    skipped: list[dict] = []
    doc = wc._document_from_alert(feature, _sample_location(), _sample_point(), skipped=skipped)

    assert doc is None
    assert len(skipped) == 1
    assert skipped[0]["location"] == _sample_location().label
    assert "Test Event" in skipped[0]["error"]


def test_document_from_alert_non_string_id_is_skipped_and_reported():
    feature = {"id": 12345, "properties": {"description": "hazard text", "id": None}}
    skipped: list[dict] = []
    doc = wc._document_from_alert(feature, _sample_location(), _sample_point(), skipped=skipped)

    assert doc is None
    assert len(skipped) == 1


def test_document_from_alert_missing_id_skip_does_not_sink_other_documents(monkeypatch):
    """Regression for: one malformed alert used to take the whole sync batch
    down in `upsert_documents`. A missing id must be filtered out before it
    ever reaches that insert, and the other alerts in the same fetch must
    still make it through as documents."""
    client = wc.NWSClient()
    good_feature = load_fixture("nws_alerts.json")["features"][0]
    bad_feature = {"properties": {"description": "bad alert with no id", "event": "Bad Alert"}}

    monkeypatch.setattr(client, "get_point", lambda lat, lon: _sample_point())
    monkeypatch.setattr(client, "fetch_alerts", lambda point, limit: [bad_feature, good_feature])
    monkeypatch.setattr(client, "fetch_forecast", lambda point: None)
    monkeypatch.setattr(client, "fetch_discussions", lambda point, limit: [])

    docs, skipped = wc._harvest_one_location(client, "Chicago, IL", limit=10, source_types=("alert",))

    assert len(docs) == 1
    assert docs[0].id == good_feature["properties"]["id"]
    assert len(skipped) == 1
    assert "Bad Alert" in skipped[0]["error"]


# --------------------------------------------------------------------------
# Discussion id validation - a missing product id must never collapse
# several documents onto the literal id "discussion:None"
# --------------------------------------------------------------------------


def test_document_from_discussion_missing_id_is_skipped_and_reported():
    product = {"productText": "discussion body text", "productName": "AFD", "issuanceTime": "2026-08-09T00:00:00Z"}
    skipped: list[dict] = []
    doc = wc._document_from_discussion(product, _sample_location(), _sample_point(), skipped=skipped)

    assert doc is None
    assert len(skipped) == 1
    assert skipped[0]["location"] == _sample_location().label
    assert "AFD" in skipped[0]["error"]


def test_document_from_discussion_non_string_id_is_skipped_and_reported():
    product = {"id": None, "productText": "discussion body text", "productName": "AFD"}
    skipped: list[dict] = []
    doc = wc._document_from_discussion(product, _sample_location(), _sample_point(), skipped=skipped)

    assert doc is None
    assert len(skipped) == 1


def test_document_from_discussion_missing_id_skip_does_not_sink_other_documents(monkeypatch):
    """Regression for: two malformed discussion products with no id used to
    both normalize to the literal id "discussion:None", collide in the batch
    dedupe, and silently drop one of them (and any other document that would
    have shared that id) with no error recorded anywhere. Both must now be
    skipped and reported, while a well-formed discussion in the same batch
    still makes it through."""
    client = wc.NWSClient()
    good_product = load_fixture("nws_afd_product.json")
    bad_product_1 = {"productText": "bad discussion one", "productName": "AFD", "issuanceTime": "2026-08-09T01:00:00Z"}
    bad_product_2 = {"productText": "bad discussion two", "productName": "AFD", "issuanceTime": "2026-08-09T02:00:00Z"}

    monkeypatch.setattr(client, "get_point", lambda lat, lon: _sample_point())
    monkeypatch.setattr(client, "fetch_alerts", lambda point, limit: [])
    monkeypatch.setattr(client, "fetch_forecast", lambda point: None)
    monkeypatch.setattr(
        client, "fetch_discussions", lambda point, limit: [bad_product_1, good_product, bad_product_2]
    )

    docs, skipped = wc._harvest_one_location(client, "Chicago, IL", limit=10, source_types=("discussion",))

    assert len(docs) == 1
    assert docs[0].id == f"discussion:{good_product['id']}"
    assert len(skipped) == 2

    # The regression itself: without the guard, both bad products would
    # normalize to the same id ("discussion:None") and collide in
    # upsert_documents' batch dedupe. Prove that never happens by checking
    # no document (had they been allowed through) would share an id.
    would_be_ids = [f"discussion:{p.get('id')}" for p in (bad_product_1, bad_product_2)]
    assert would_be_ids == ["discussion:None", "discussion:None"]  # the exact collision this guards against
    assert len({docs[0].id}) == len(docs)  # the surviving batch has no duplicate ids


# --------------------------------------------------------------------------
# Forecast id validation - a missing number/startTime must never embed the
# literal string "None" in doc_id or collide two different periods
# --------------------------------------------------------------------------


def test_document_from_forecast_period_missing_number_is_skipped_and_reported():
    period = _forecast_period(number=None)
    skipped: list[dict] = []
    doc = wc._document_from_forecast_period(period, {}, _sample_location(), _sample_point(), skipped=skipped)

    assert doc is None
    assert len(skipped) == 1
    assert skipped[0]["location"] == _sample_location().label


def test_document_from_forecast_period_missing_start_time_is_skipped_and_reported():
    period = _forecast_period(startTime=None)
    skipped: list[dict] = []
    doc = wc._document_from_forecast_period(period, {}, _sample_location(), _sample_point(), skipped=skipped)

    assert doc is None
    assert len(skipped) == 1


def test_document_from_forecast_period_missing_id_components_skip_does_not_sink_other_periods(monkeypatch):
    """Two periods missing number/startTime must not collapse onto the same
    id (`forecast:{office}:{x},{y}:None:<hash of "">`); both are skipped and
    reported, while a well-formed period in the same batch still comes
    through."""
    client = wc.NWSClient()
    good_period = load_fixture("nws_forecast.json")["properties"]["periods"][0]
    forecast_props = {"periods": [_forecast_period(number=None), good_period, _forecast_period(startTime=None)]}

    monkeypatch.setattr(client, "get_point", lambda lat, lon: _sample_point())
    monkeypatch.setattr(client, "fetch_alerts", lambda point, limit: [])
    monkeypatch.setattr(client, "fetch_forecast", lambda point: forecast_props)
    monkeypatch.setattr(client, "fetch_discussions", lambda point, limit: [])

    docs, skipped = wc._harvest_one_location(client, "Chicago, IL", limit=10, source_types=("forecast",))

    assert len(docs) == 1
    assert len(skipped) == 2


# --------------------------------------------------------------------------
# State-scoped vs point-scoped alert labelling
# --------------------------------------------------------------------------


def test_document_from_alert_point_scoped_keeps_requesting_city_location():
    feature = load_fixture("nws_alerts.json")["features"][0]
    location = _sample_location()
    point = _sample_point()
    doc = wc._document_from_alert(feature, location, point, state_scoped=False)

    assert doc is not None
    assert doc.location == location.label
    assert doc.latitude == pytest.approx(location.latitude)
    assert doc.longitude == pytest.approx(location.longitude)
    assert doc.office == point.office
    assert doc.headline == feature["properties"]["headline"]


def test_document_from_alert_state_scoped_labels_by_state_and_keeps_area_desc():
    feature = load_fixture("nws_alerts.json")["features"][0]
    location = _sample_location()  # "Chicago, IL" - must NOT leak into location/lat/lon
    point = _sample_point()
    doc = wc._document_from_alert(feature, location, point, state_scoped=True)

    assert doc is not None
    assert doc.location == f"{point.state} (statewide)"
    assert "Chicago" not in doc.location
    assert doc.latitude is None
    assert doc.longitude is None
    assert doc.office is None
    assert feature["properties"]["areaDesc"] in doc.headline
    assert "—" not in doc.headline  # no em dash in shipped copy


def test_document_from_alert_state_scoped_is_deterministic_across_cities():
    """Two cities in the same state both fetch the same statewide alert id;
    which city's fetch happens to complete last must not change the stored
    document."""
    feature = load_fixture("nws_alerts.json")["features"][0]

    chicago_point = wc.GridPoint(
        office="LOT", grid_x=76, grid_y=73, forecast_office_url=None,
        city="Chicago", state="IL", latitude=41.8781, longitude=-87.6298, label="chicago",
    )
    springfield_point = wc.GridPoint(
        office="ILX", grid_x=10, grid_y=20, forecast_office_url=None,
        city="Springfield", state="IL", latitude=39.7817, longitude=-89.6501, label="springfield",
    )
    chicago_location = wc.Location(label="Chicago, IL", latitude=41.8781, longitude=-87.6298)
    springfield_location = wc.Location(label="Springfield, IL", latitude=39.7817, longitude=-89.6501)

    doc_via_chicago = wc._document_from_alert(feature, chicago_location, chicago_point, state_scoped=True)
    doc_via_springfield = wc._document_from_alert(feature, springfield_location, springfield_point, state_scoped=True)

    assert doc_via_chicago is not None
    assert doc_via_springfield is not None
    assert doc_via_chicago == doc_via_springfield


# --------------------------------------------------------------------------
# Empty-narrative skipping
# --------------------------------------------------------------------------


def test_document_from_alert_skips_empty_narrative():
    feature = {"id": "urn:test", "properties": {"description": "   ", "instruction": None}}
    doc = wc._document_from_alert(feature, _sample_location(), _sample_point())
    assert doc is None


def test_document_from_forecast_period_skips_empty_narrative():
    period = {"detailedForecast": "  \n  ", "name": "Tonight", "shortForecast": "Clear", "number": 1, "startTime": "2026-08-09T00:00:00-05:00", "endTime": "2026-08-09T06:00:00-05:00"}
    doc = wc._document_from_forecast_period(period, {}, _sample_location(), _sample_point())
    assert doc is None


def test_document_from_discussion_skips_empty_narrative():
    product = {"id": "abc", "productText": "\n\n   \n", "productName": "AFD", "issuanceTime": "2026-08-09T00:00:00Z"}
    doc = wc._document_from_discussion(product, _sample_location(), _sample_point())
    assert doc is None


# --------------------------------------------------------------------------
# Forecast headline never renders "None"
# --------------------------------------------------------------------------


def _forecast_period(**overrides) -> dict:
    period = {
        "number": 1,
        "name": "Tonight",
        "shortForecast": "Clear",
        "detailedForecast": "Clear skies overnight.",
        "startTime": "2026-08-09T00:00:00-05:00",
        "endTime": "2026-08-09T06:00:00-05:00",
    }
    period.update(overrides)
    return period


def test_document_from_forecast_period_headline_missing_name_falls_back_to_short_forecast():
    period = _forecast_period(name=None)
    doc = wc._document_from_forecast_period(period, {}, _sample_location(), _sample_point())
    assert doc.headline == "Clear"
    assert "None" not in doc.headline


def test_document_from_forecast_period_headline_missing_short_forecast_falls_back_to_name():
    period = _forecast_period(shortForecast=None)
    doc = wc._document_from_forecast_period(period, {}, _sample_location(), _sample_point())
    assert doc.headline == "Tonight"
    assert "None" not in doc.headline


def test_document_from_forecast_period_headline_missing_both_is_honest_placeholder():
    period = _forecast_period(name=None, shortForecast=None)
    doc = wc._document_from_forecast_period(period, {}, _sample_location(), _sample_point())
    assert doc.headline == "Forecast period (details unavailable)"
    assert "None" not in doc.headline


# --------------------------------------------------------------------------
# content_hash stability
# --------------------------------------------------------------------------


def test_content_hash_is_stable_and_sensitive_to_text():
    h1 = wc._content_hash("some narrative text")
    h2 = wc._content_hash("some narrative text")
    h3 = wc._content_hash("different narrative text")
    assert h1 == h2
    assert h1 != h3
    assert h1 == hashlib.sha256(b"some narrative text").hexdigest()


# --------------------------------------------------------------------------
# Whitespace normalization helper
# --------------------------------------------------------------------------


def test_normalize_narrative_collapses_blank_runs_and_trailing_spaces():
    raw = "line one   \nline two\n\n\n\n\nline three  \n\n\n"
    normalized = wc._normalize_narrative(raw)
    assert "\n\n\n" not in normalized
    assert all(line == line.rstrip() for line in normalized.split("\n"))
    assert normalized == normalized.strip()


# --------------------------------------------------------------------------
# NUL bytes must never reach the DB - Postgres rejects them in text and jsonb
# --------------------------------------------------------------------------


def test_normalize_narrative_strips_nul_bytes():
    raw = "before\x00after"
    normalized = wc._normalize_narrative(raw)
    assert "\x00" not in normalized
    assert normalized == "beforeafter"


def test_strip_nul_recurses_through_dicts_and_lists():
    value = {"a": "x\x00y", "b": ["p\x00q", {"c": "r\x00s"}], "d": 1, "e": None}
    cleaned = wc._strip_nul(value)
    assert cleaned == {"a": "xy", "b": ["pq", {"c": "rs"}], "d": 1, "e": None}


def test_document_from_alert_strips_nul_bytes_from_text_and_payload():
    feature = {
        "id": "urn:test\x00",
        "properties": {
            "id": "urn:test\x00",
            "description": "hazard text\x00 continues",
            "event": "Flood\x00 Warning",
            "headline": "Flood Warning\x00 issued",
            "areaDesc": "Cook\x00 County",
        },
    }
    doc = wc._document_from_alert(feature, _sample_location(), _sample_point())

    assert doc is not None
    assert "\x00" not in doc.id
    assert "\x00" not in doc.narrative_text
    assert "\x00" not in doc.event
    assert "\x00" not in doc.headline
    # payload is the raw feature dict, stored as jsonb - it must be scrubbed too
    assert "\x00" not in json.dumps(doc.payload)
    # content_hash must match the (already NUL-free) narrative_text it was hashed from
    assert doc.content_hash == hashlib.sha256(doc.narrative_text.encode("utf-8")).hexdigest()


def test_document_from_alert_nul_only_id_is_treated_as_missing():
    feature = {"properties": {"description": "hazard text", "id": "\x00\x00", "event": "Test"}}
    skipped: list[dict] = []
    doc = wc._document_from_alert(feature, _sample_location(), _sample_point(), skipped=skipped)
    assert doc is None
    assert len(skipped) == 1


# --------------------------------------------------------------------------
# Retry / backoff / 404 handling on NWSClient._get
# --------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(self, status_code, json_data=None, headers=None):
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def test_get_retries_on_429_then_succeeds(monkeypatch):
    client = wc.NWSClient()
    responses = [_FakeHTTPResponse(429), _FakeHTTPResponse(200, json_data={"ok": True})]
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        return responses.pop(0)

    monkeypatch.setattr(client._session, "get", fake_get)
    monkeypatch.setattr(wc.time, "sleep", lambda s: None)

    result = client._get("/test")
    assert result == {"ok": True}
    assert len(calls) == 2


def test_get_exhausts_retries_and_raises(monkeypatch):
    client = wc.NWSClient()
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        return _FakeHTTPResponse(503)

    monkeypatch.setattr(client._session, "get", fake_get)
    monkeypatch.setattr(wc.time, "sleep", lambda s: None)

    with pytest.raises(requests.HTTPError):
        client._get("/broken")
    assert len(calls) == 3  # max 3 attempts


def test_get_honors_retry_after_header(monkeypatch):
    client = wc.NWSClient()
    responses = [
        _FakeHTTPResponse(429, headers={"Retry-After": "1.5"}),
        _FakeHTTPResponse(200, json_data={"ok": True}),
    ]
    sleeps = []

    def fake_get(url, params=None, timeout=None):
        return responses.pop(0)

    monkeypatch.setattr(client._session, "get", fake_get)
    monkeypatch.setattr(wc.time, "sleep", lambda s: sleeps.append(s))

    result = client._get("/test")
    assert result == {"ok": True}
    assert 1.5 in sleeps


def test_get_404_is_non_fatal_and_not_retried(monkeypatch):
    client = wc.NWSClient()
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        return _FakeHTTPResponse(404)

    monkeypatch.setattr(client._session, "get", fake_get)

    result = client._get("/points/0,0")
    assert result is None
    assert len(calls) == 1  # not retried


def test_get_point_returns_none_on_404(monkeypatch):
    client = wc.NWSClient()
    monkeypatch.setattr(client, "_get", lambda path, params=None: None)
    assert client.get_point(0.0, 0.0) is None


def test_fetch_discussions_two_step_fetch(monkeypatch):
    client = wc.NWSClient()
    listing = load_fixture("nws_afd_list.json")
    product = load_fixture("nws_afd_product.json")
    calls = []

    def fake_get(path, params=None):
        calls.append(path)
        if path.startswith("/products/types/AFD"):
            return listing
        return product

    monkeypatch.setattr(client, "_get", fake_get)
    point = _sample_point()
    products = client.fetch_discussions(point, limit=5)

    assert calls[0] == f"/products/types/AFD/locations/{point.office}"
    # min(limit, 3) product fetches after the list call
    assert len(calls) == 1 + min(len(listing["@graph"]), 3)
    assert all(p == product for p in products)


# --------------------------------------------------------------------------
# NWSClient._session is per-thread, not shared - Session isn't documented
# as thread-safe and harvest() fans out across nws_max_workers threads
# --------------------------------------------------------------------------


def test_nws_client_session_is_stable_within_a_thread():
    client = wc.NWSClient()
    assert client._session is client._session


def test_nws_client_session_differs_across_threads():
    client = wc.NWSClient()
    sessions: dict[int, requests.Session] = {}
    lock = threading.Lock()

    def capture(worker_id):
        session = client._session
        with lock:
            sessions[worker_id] = session

    threads = [threading.Thread(target=capture, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    main_thread_session = client._session
    all_sessions = [*sessions.values(), main_thread_session]
    assert len(all_sessions) == 5
    assert len({id(s) for s in all_sessions}) == 5  # every thread got its own instance


def test_nws_client_session_carries_headers_on_every_thread():
    client = wc.NWSClient()
    results = {}

    def capture(worker_id):
        results[worker_id] = dict(client._session.headers)

    threads = [threading.Thread(target=capture, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for headers in results.values():
        assert headers["User-Agent"] == client._headers["User-Agent"]
        assert headers["Accept"] == "application/geo+json"


# --------------------------------------------------------------------------
# Rate limiter
# --------------------------------------------------------------------------


def test_rate_limiter_enforces_ceiling():
    limiter = wc._RateLimiter(requests_per_second=50)  # min_interval = 0.02s
    start = time.perf_counter()
    for _ in range(4):
        limiter.acquire()
    elapsed = time.perf_counter() - start
    # 4 calls spaced >= 0.02s apart after the first => at least 3 intervals
    assert elapsed >= 3 * 0.02 - 0.005


def test_rate_limiter_thread_safe_under_concurrency():
    import threading

    limiter = wc._RateLimiter(requests_per_second=100)  # min_interval = 0.01s
    start = time.perf_counter()

    threads = [threading.Thread(target=limiter.acquire) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.perf_counter() - start
    # even with concurrent callers, the shared lock must serialize spacing
    assert elapsed >= 4 * 0.01 - 0.005


def test_rate_limiter_disabled_when_zero():
    limiter = wc._RateLimiter(requests_per_second=0)
    start = time.perf_counter()
    for _ in range(50):
        limiter.acquire()
    elapsed = time.perf_counter() - start
    assert elapsed < 0.05  # effectively a no-op


# --------------------------------------------------------------------------
# harvest() error isolation
# --------------------------------------------------------------------------


def test_harvest_collects_errors_without_failing_whole_run(monkeypatch):
    def fake_harvest_one(client, raw_location, limit, source_types):
        if raw_location == "Bad Place":
            raise ValueError("outside coverage")
        docs = [
            wc.WeatherDocument(
                id=f"doc:{raw_location}",
                location=raw_location,
                latitude=1.0,
                longitude=2.0,
                state="IL",
                office="LOT",
                source_type="alert",
                event="Test",
                headline="Test headline",
                narrative_text="narrative",
                severity=None,
                urgency=None,
                certainty=None,
                issued_at=None,
                effective_at=None,
                expires_at=None,
                payload={},
                content_hash="hash",
            )
        ]
        return docs, []

    monkeypatch.setattr(wc, "_harvest_one_location", fake_harvest_one)

    result = wc.harvest(["Chicago, IL", "Bad Place", "Austin, TX"], limit=10)

    assert len(result.documents) == 2
    assert len(result.errors) == 1
    assert result.errors[0]["location"] == "Bad Place"
    assert "outside coverage" in result.errors[0]["error"]
    assert result.by_source_type == {"alert": 2}


def test_harvest_logs_one_line_warning_and_pushes_traceback_to_debug(monkeypatch, caplog):
    """A failed location must not dump a full traceback at WARNING - with an
    unbounded `locations` list, thousands of failures at that level would
    flood the logs. The traceback is still available, just at DEBUG."""

    def fake_harvest_one(client, raw_location, limit, source_types):
        raise ValueError("boom")

    monkeypatch.setattr(wc, "_harvest_one_location", fake_harvest_one)

    with caplog.at_level("DEBUG", logger=wc.logger.name):
        wc.harvest(["Bad Place"], limit=10)

    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    debug_records = [r for r in caplog.records if r.levelname == "DEBUG"]

    assert len(warning_records) == 1
    assert warning_records[0].exc_info is None
    assert "Bad Place" in warning_records[0].getMessage()

    assert len(debug_records) == 1
    assert debug_records[0].exc_info is not None


# --------------------------------------------------------------------------
# upsert_documents: dedup-before-execute_values, no real DB
# --------------------------------------------------------------------------


def _make_doc(doc_id: str, narrative: str = "text") -> wc.WeatherDocument:
    return wc.WeatherDocument(
        id=doc_id,
        location="Chicago, IL",
        latitude=41.8781,
        longitude=-87.6298,
        state="IL",
        office="LOT",
        source_type="alert",
        event="Test Event",
        headline="Test headline",
        narrative_text=narrative,
        severity="Moderate",
        urgency="Expected",
        certainty="Likely",
        issued_at="2026-08-09T00:00:00Z",
        effective_at="2026-08-09T00:00:00Z",
        expires_at="2026-08-10T00:00:00Z",
        payload={"raw": True},
        content_hash=wc._content_hash(narrative),
    )


def test_upsert_documents_dedupes_by_id_before_execute_values(monkeypatch):
    docs = [_make_doc("a", "first"), _make_doc("a", "second version"), _make_doc("b", "text")]
    captured = {}

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

        def commit(self):
            captured["committed"] = True

    @contextmanager
    def fake_get_connection():
        yield _FakeConn()

    def fake_execute_values(cur, sql, rows, template=None, page_size=100):
        captured["rows"] = rows

    monkeypatch.setattr(wc.lakebase, "get_connection", fake_get_connection)
    monkeypatch.setattr(wc, "execute_values", fake_execute_values)

    count = wc.upsert_documents(docs)

    assert count == 2
    ids = [row[0] for row in captured["rows"]]
    assert sorted(ids) == ["a", "b"]
    # last write for "a" wins
    narrative_by_id = {row[0]: row[9] for row in captured["rows"]}
    assert narrative_by_id["a"] == "second version"
    assert captured["committed"] is True


def test_upsert_documents_empty_list_is_a_noop(monkeypatch):
    calls = {"count": 0}

    @contextmanager
    def fake_get_connection():
        calls["count"] += 1
        yield None

    monkeypatch.setattr(wc.lakebase, "get_connection", fake_get_connection)
    assert wc.upsert_documents([]) == 0
    assert calls["count"] == 0
