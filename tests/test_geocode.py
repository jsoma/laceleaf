import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import laceleaf_tools

geo = importlib.import_module("laceleaf_tools.geo.geocode")


def test_geocodio_batches(b, monkeypatch):
    monkeypatch.setenv("GEOCODIO_API_KEY", "test")
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            addresses = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(addresses)
            results = []
            for address in addresses:
                if address == "50" and len(calls) == 1:
                    results.append({"error": "temporary"})
                else:
                    location = {"lat": 40, "lng": -int(address) / 2}
                    results.append({"query": address, "response": {"results": [{"location": location}]}})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"results": results}).encode())

    items = b.add_table("items", [{"address": str(i)} for i in range(203)], key="address")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setitem(geo._URLS, "geocodio", f"http://127.0.0.1:{server.server_port}")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tool = laceleaf_tools.geocode()
            out = items.order("address::int").run(tool, batch=100, into="locations")
            assert list(map(len, calls)) == [100, 100, 3]
            assert out.summary.failed == 1
            assert out.filter("address='51'").project("point.lon").fetchone() == (-25.5,)
            assert out.bindings == {"geo": {"kind": "geo", "column": "point"}}
            again = items.run(tool, batch=100, into="locations")
            assert calls[3:] == [["50"]]
            assert again.count() == 203 and again.summary.reused == 202
        finally:
            server.shutdown()
            thread.join()


def test_mapbox_storage_and_miss(b, monkeypatch):
    import io

    monkeypatch.setenv("MAPBOX_API_KEY", "fake")
    seen = []

    def post(request, timeout):
        seen.append(request)
        return io.BytesIO(b'{"batch":[{"features":[]},{"features":[{"geometry":{"coordinates":[-70,40]}}]}]}')

    monkeypatch.setattr(geo, "urlopen", post)
    items = b.add_table("items", [{"address":"a"}, {"address":"b"}], key="address")
    out = items.order("address").run(laceleaf_tools.geocode(provider="mapbox"), into="locations", strict=True)
    assert len(seen) == 1 and "permanent=true" in seen[0].full_url
    assert [item["q"] for item in json.loads(seen[0].data)] == ["a", "b"]
    assert out.order("address").project("point.lat,point.lon,geocode_status").fetchall() == [
        (None, None, "not_found"), (40., -70., "ok")]
    assert out.bindings == {"geo": {"kind": "geo", "column": "point"}}


def test_config():
    public = laceleaf_tools.geocode(provider="nominatim")
    assert public.rate_limit == 1 and public.parallel == 1
    assert laceleaf_tools.geocode(provider="photon", base_url="http://localhost:1234").parallel == 8
    with pytest.raises(ValueError):
        laceleaf_tools.geocode(provider="google", base_url="http://localhost")


def test_blank_addresses_are_local(b, monkeypatch):
    calls = []

    def post(provider, addresses, key, options):
        calls.append(addresses)
        return [{"response": {"results": [{"location": {"lat": 1, "lng": 2}}]}}]

    monkeypatch.setattr(geo, "_post", post)
    monkeypatch.setenv("GEOCODIO_API_KEY", "test")
    items = b.add_table("items", [{"i": i, "address": x} for i, x in enumerate([None, "  Main ", "  "])], key="i")
    out = items.run(laceleaf_tools.geocode(), into="locations", strict=True)
    assert calls == [["Main"]]
    assert out.order("i").project("point.lat").fetchall() == [(None,), (1.,), (None,)]
    assert laceleaf_tools.geocode(provider="opencage").rate_limit == 1
    empty = items.filter("i=0").run(laceleaf_tools.geocode(provider="google"), into="blank", strict=True)
    assert empty.project("geocode_status").fetchone() == ("not_found",)


@pytest.mark.parametrize("failure", ["timeout", 503, 401])
def test_batch_request_retry(b, monkeypatch, failure):
    monkeypatch.setattr("laceleaf.pipeline.engine._wait_for_retry", lambda *args: False)
    import io
    from urllib.error import HTTPError

    monkeypatch.setenv("GEOCODIO_API_KEY", "fake")
    calls = []

    def post(request, timeout):
        calls.append(json.loads(request.data))
        if len(calls) < 3:
            if failure == "timeout":
                raise TimeoutError
            raise HTTPError(request.full_url, failure, "error", None, None)
        return io.BytesIO(json.dumps({"results": [{"response": {"results": []}}] * 2}).encode())

    monkeypatch.setattr(geo, "urlopen", post)
    items = b.add_table("items", [{"address": "a"}, {"address": "b"}], key="address")
    out = items.order("address").run(laceleaf_tools.geocode(), into="locations")
    if failure == 401:
        assert calls == [["a", "b"]] and out.summary.notices
    else:
        assert calls == [["a", "b"]] * 3 and out.count() == 2


@pytest.mark.parametrize("code", [429, 422, 500])
def test_exhaustion_and_bad_input(b, monkeypatch, code):
    import io
    from urllib.error import HTTPError

    monkeypatch.setenv("GEOCODIO_API_KEY", "fake")
    calls, waits = [], []
    monkeypatch.setattr("laceleaf.pipeline.engine._wait_for_retry", lambda closed, exc, n: waits.append(exc.retry_after))

    def post(request, timeout):
        addresses = json.loads(request.data)
        calls.append(addresses)
        if "bad" in addresses:
            raise HTTPError(request.full_url, code, "error", {"Retry-After": "5"}, None)
        return io.BytesIO(b'{"results":[{"response":{"results":[]}}]}')

    monkeypatch.setattr(geo, "urlopen", post)
    items = b.add_table("items", [{"address": "bad"}, {"address": "good"}], key="address")
    out = items.order("address").run(laceleaf_tools.geocode(), into="locations")
    if code == 422:
        assert calls == [["bad", "good"], ["bad"], ["good"]] and not waits
        assert out.summary.failed == 1 and out.count() == 1
    else:
        assert calls == [["bad", "good"]] * 3 and waits == [5, 5]
        assert out.summary.failed == 2


def test_retry_uses_shared_gate(b, monkeypatch):
    from laceleaf.pipeline.engine import _RateGate

    starts = []
    monkeypatch.setattr(_RateGate, "acquire", lambda gate, closed: starts.append(gate) or True)
    monkeypatch.setenv("MAPBOX_API_KEY", "fake")

    def post(*args):
        if len(starts) == 1:
            raise ConnectionError("offline")
        return [{"features": []}]

    monkeypatch.setattr(geo, "_post", post)
    items = b.add_table("items", [{"address": "Main"}], key="address")
    items.run(laceleaf_tools.geocode(provider="mapbox"), into="locations", strict=True)
    assert len(starts) == 2 and starts[0] is starts[1]


def test_local_geocoder_offline(tmp_path, monkeypatch):
    import laceleaf

    def single(provider, address, *args):
        assert address == "Main"
        return 1, 2

    monkeypatch.setattr(geo, "_single", single)
    with laceleaf.open(tmp_path / "local", create=True, offline=True) as b:
        items = b.add_table("items", [{"address": " Main "}])
        tool = laceleaf_tools.geocode(provider="photon", base_url="http://127.0.0.1:1234")
        row = items.run(tool, strict=True)[0]
        pt = row["point"]
        assert (pt["lat"], pt["lon"]) == (1.0, 2.0) if isinstance(pt, dict) else pt == laceleaf.Point(1.0, 2.0)
        with pytest.raises(ValueError):
            laceleaf_tools.geocode(provider="photon", base_url="http://:secret@localhost")


def test_retry_after_seconds_and_dates(monkeypatch):
    monkeypatch.setattr(geo.time, "time", lambda: 0)
    for delay in (2.75, "2.75"):
        assert geo._transient("busy", delay).retry_after == 2.75
    for date in ("Thu Jan  1 00:00:05 1970", "Thu, 01 Jan 1970 01:00:05 +0100"):
        assert geo._transient("busy", date).retry_after == 5
    for bad in ("unknown", "inf", "-inf", "nan", float("inf"), float("nan"), True):
        assert not hasattr(geo._transient("busy", bad), "retry_after")
