"""Tests for `laceleaf.ui` MVT vector point tiles, `#16971` grid-edge/rounding/fallback fixes, and `<laceleaf-map>`."""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pytest

import laceleaf
from laceleaf import ui
from laceleaf.ui.map_tiles import map_meta, map_points, map_tile
from laceleaf.ui.mvt import encode_point_layer

NODE = os.environ.get("NODE_BIN", "/usr/bin/node")
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path(
    os.environ.get(
        "PW_CHROMIUM_BIN",
        str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"),
    )
)
needs_browser = pytest.mark.skipif(
    not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()),
    reason="node, playwright-core, or chromium not available",
)


def _decode_mvt_point_counts(payload: bytes) -> list[dict[str, object]]:
    """Minimal MVT 2.1 decoder for tests to inspect encoded feature properties."""
    def read_varint(buf: bytes, i: int) -> tuple[int, int]:
        val = 0
        shift = 0
        while True:
            b = buf[i]
            i += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, i
            shift += 7

    def unzigzag(u: int) -> int:
        return (u >> 1) ^ -(u & 1)

    def parse_msg(buf: bytes) -> list[tuple[int, int, bytes | int]]:
        fields: list[tuple[int, int, bytes | int]] = []
        i = 0
        while i < len(buf):
            tag, i = read_varint(buf, i)
            fnum, wtype = tag >> 3, tag & 7
            if wtype == 0:
                v, i = read_varint(buf, i)
                fields.append((fnum, wtype, v))
            elif wtype == 1:
                fields.append((fnum, wtype, buf[i : i + 8]))
                i += 8
            elif wtype == 2:
                n, i = read_varint(buf, i)
                fields.append((fnum, wtype, buf[i : i + n]))
                i += n
            else:
                raise AssertionError(f"unexpected wire type {wtype}")
        return fields

    import struct

    out: list[dict[str, object]] = []
    for fnum, _, raw_layer in parse_msg(payload):
        if fnum != 3:
            continue
        assert isinstance(raw_layer, bytes)
        keys: list[str] = []
        values: list[object] = []
        raw_feats: list[bytes] = []
        for lf, _, lv in parse_msg(raw_layer):
            if lf == 2 and isinstance(lv, bytes):
                raw_feats.append(lv)
            elif lf == 3 and isinstance(lv, bytes):
                keys.append(lv.decode("utf-8"))
            elif lf == 4 and isinstance(lv, bytes):
                val_fields = parse_msg(lv)
                vf, _, vv = val_fields[0]
                if vf == 1 and isinstance(vv, bytes):
                    values.append(vv.decode("utf-8"))
                elif vf == 3 and isinstance(vv, bytes):
                    values.append(struct.unpack("<d", vv)[0])
                elif vf == 6 and isinstance(vv, int):
                    values.append(unzigzag(vv))
                elif vf == 7 and isinstance(vv, int):
                    values.append(bool(vv))
        for rf in raw_feats:
            props: dict[str, object] = {}
            for ff, _, fv in parse_msg(rf):
                if ff == 2 and isinstance(fv, bytes):
                    idx = 0
                    tags: list[int] = []
                    while idx < len(fv):
                        t, idx = read_varint(fv, idx)
                        tags.append(t)
                    for k_i, v_i in zip(tags[0::2], tags[1::2], strict=True):
                        props[keys[k_i]] = values[v_i]
            out.append(props)
    return out


def test_mvt_64bit_int_guard() -> None:
    assert encode_point_layer("points", []) == b""
    big = 1 << 70
    neg_big = -(1 << 70)
    payload = encode_point_layer("points", [(100, 200, {"big": big, "neg": neg_big, "ok": -42, "flag": True})])
    feats = _decode_mvt_point_counts(payload)
    assert len(feats) == 1
    assert feats[0]["big"] == str(big)
    assert feats[0]["neg"] == str(neg_big)
    assert feats[0]["ok"] == -42
    assert feats[0]["flag"] is True


def test_grid_edge_clamp_no_dropped_group_and_duckdb_rounding(tmp_path: Path) -> None:
    # Codex #16971 repro 1: 32x32 grid + (20, 180) = 1,025 mapped rows -> total point_count in z0/0/0 MUST be 1,025.
    lats = [(j - 15.5) * 5.3 for j in range(32) for _ in range(32)] + [20.0]
    lons = [(i - 15.5) * 11.25 for _ in range(32) for i in range(32)] + [180.0]
    ids = [f"p_{k}" for k in range(len(lats))]

    with laceleaf.open(tmp_path / "edge.bucket", create=True) as b:
        b.add_table("edge_tbl", pa.table({"id": ids, "lat": lats, "lon": lons}), key="id")
        meta = map_meta(b, "edge_tbl")
        payload, immutable = map_tile(b, "edge_tbl", 0, 0, 0, requested_version=meta["tile_version"])
        feats = _decode_mvt_point_counts(payload)
        assert immutable is True
        assert sum(int(f["point_count"]) for f in feats) == 1025
        assert len(feats) <= 1024

        # Codex #16971 repro 2: DuckDB round(41.0078125, 6) == 41.007813 vs Python round == 41.007812
        b.add_table(
            "round_tbl",
            pa.table({"id": ["r1"], "lat": [41.0078125], "lon": [-87.623177], "name": ["Halfway"]}),
            key="id",
        )
        r_meta = map_meta(b, "round_tbl")
        r_payload, _ = map_tile(b, "round_tbl", 2, 1, 1, requested_version=r_meta["tile_version"])
        r_feats = _decode_mvt_point_counts(r_payload)
        assert len(r_feats) == 1
        assert r_feats[0]["is_bin"] is False
        tile_lat = float(r_feats[0]["lat"])
        tile_lon = float(r_feats[0]["lon"])
        assert tile_lat == 41.007813
        pts = map_points(b, "round_tbl", tile_lat, tile_lon)
        assert pts["total_rows"] == 1
        assert pts["rows"][0]["name"] == "Halfway"

        # Codex #17023 repro: composite key ["city", "id"] at one location must paginate deterministically with 1,000/1,000 distinct IDs.
        b.add_table(
            "comp_tbl",
            pa.table({
                "city": ["NY"] * 1000,
                "id": list(range(1000)),
                "lat": [40.0] * 1000,
                "lon": [-73.0] * 1000,
            }),
            key=["city", "id"],
        )
        seen_ids: list[int] = []
        for off in (0, 250, 500, 750):
            page = map_points(b, "comp_tbl", 40.0, -73.0, offset=off, limit=250)
            assert page["total_rows"] == 1000
            assert page["key_col"] == "city"
            seen_ids.extend(int(r["id"]) for r in page["rows"])
        assert len(seen_ids) == 1000
        assert seen_ids == list(range(1000))


def test_text_lat_lon_columns_skip_rows_that_are_not_numbers(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b1.bucket", create=True) as b:
        b.add_table(
            "csv_geo",
            pa.table({"id": ["1", "2", "3"], "lat": ["41.881832", "N/A", ""], "lon": ["-87.623177", "", "bad"]}),
            key="id",
        )
        cm = map_meta(b, "csv_geo")
        assert cm["mapped_rows"] == 1 and cm["unique_locations"] == 1 and cm["total_rows"] == 3
        cp = map_points(b, "csv_geo", 41.881832, -87.623177)
        assert cp["total_rows"] == 1 and cp["rows"][0]["id"] == "1"


@pytest.mark.slow
def test_a_million_points_tile_quickly_and_small(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b1.bucket", create=True) as b:
        rel = b.sql(
            """SELECT i AS id,
                      30.0 + (i // 1000) * 0.015 AS lat,
                      -120.0 + (i % 1000) * 0.04 AS lon
               FROM range(1000000) t(i)"""
        )
        b.add_table("million_geo", rel)
        t0 = time.monotonic()
        meta = map_meta(b, "million_geo")
        cold, imm = map_tile(b, "million_geo", 3, 1, 3, requested_version=meta["tile_version"])
        cold_s = time.monotonic() - t0
        t1 = time.monotonic()
        warm, imm2 = map_tile(b, "million_geo", 3, 1, 3, requested_version=meta["tile_version"])
        warm_s = time.monotonic() - t1
        assert meta["unique_locations"] == 1_000_000
        assert 0 < len(cold) < 100_000
        assert cold == warm and imm is True and imm2 is True
        assert cold_s < 5.0 and warm_s < 0.05


def test_another_project_on_the_same_port_never_gets_the_first_ones_cached_tile(tmp_path: Path) -> None:
    def _serve(bucket: laceleaf.Bucket, port: int = 0):
        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if not ui.handle_http(self, bucket):
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, t

    with laceleaf.open(tmp_path / "pa.bucket", create=True) as ba:
        ba.add_table("parcels", pa.table({"id": ["a1"], "lat": [41.88], "lon": [-87.62]}), key="id")
        sa, ta = _serve(ba, 0)
        port = sa.server_address[1]
        try:
            ma = json.loads(urlopen(f"http://127.0.0.1:{port}{ui.map_meta_url('parcels')}").read())
            with urlopen(f"http://127.0.0.1:{port}{ui.map_tile_url('parcels', 0, 0, 0, version=ma['tile_version'])}") as ra:
                ba_bytes, cc_a = ra.read(), ra.headers.get("Cache-Control", "")
        finally:
            sa.shutdown()
            sa.server_close()
            ta.join()

    with laceleaf.open(tmp_path / "pb.bucket", create=True) as bb:
        bb.add_table("parcels", pa.table({"id": ["b1"], "lat": [25.76], "lon": [-80.19]}), key="id")
        sb, tb = _serve(bb, port)
        try:
            mb = json.loads(urlopen(f"http://127.0.0.1:{port}{ui.map_meta_url('parcels')}").read())
            with urlopen(f"http://127.0.0.1:{port}{ui.map_tile_url('parcels', 0, 0, 0, version=ma['tile_version'])}") as rst:
                stale_bytes, cc_stale = rst.read(), rst.headers.get("Cache-Control", "")
            with urlopen(f"http://127.0.0.1:{port}{ui.map_tile_url('parcels', 0, 0, 0, version=mb['tile_version'])}") as rb:
                bb_bytes, cc_b = rb.read(), rb.headers.get("Cache-Control", "")
        finally:
            sb.shutdown()
            sb.server_close()
            tb.join()

    assert ma["tile_version"] != mb["tile_version"]
    assert "immutable" in cc_a and "immutable" in cc_b
    assert "no-cache" in cc_stale and "immutable" not in cc_stale
    assert ba_bytes != bb_bytes and stale_bytes == bb_bytes


_POINT_MAP_BROWSER_JS = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1000, height: 800 } });
    const errors = [];
    let mvtOk = 0;
    let mvtImmutable = 0;
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("response", (res) => {
      if (res.url().includes(".mvt")) {
        if ((res.headers()["cache-control"] || "").includes("immutable")) mvtImmutable += 1;
        if (res.status() === 200) mvtOk += 1;
      }
    });
    await page.addInitScript(() => {
      window.__webglCreated = 0;
      window.__webglLost = 0;
      const orig = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function(type, ...rest) {
        const ctx = orig.call(this, type, ...rest);
        if (ctx && (type === "webgl" || type === "webgl2")) {
          window.__webglCreated += 1;
          const wrap = (ext) => {
            if (ext && !ext.__w) {
              const o = ext.loseContext.bind(ext);
              ext.loseContext = () => { window.__webglLost += 1; return o(); };
              ext.__w = true;
            }
            return ext;
          };
          wrap(ctx.getExtension && ctx.getExtension("WEBGL_lose_context"));
          const og = ctx.getExtension.bind(ctx);
          ctx.getExtension = (n) => (n === "WEBGL_lose_context" ? wrap(og(n)) : og(n));
        }
        return ctx;
      };
    });

    await page.goto(process.env.URL);
    await page.waitForFunction(() => {
      const m = document.querySelector("#pt-map");
      return m && m.meta && (m.fallback || m.queryRenderedFeatures().length > 0);
    }, null, { timeout: 25000 });

    const zoomedOut = await page.evaluate(() => {
      const m = document.querySelector("#pt-map");
      const feats = m.queryRenderedFeatures();
      return {
        unique: m.meta.unique_locations,
        fallback: m.fallback,
        hasBins: feats.some((f) => f.is_bin === true || f.is_bin === "true"),
      };
    });
    assert.equal(zoomedOut.unique, 5000);
    assert.equal(zoomedOut.fallback, false);
    assert.equal(zoomedOut.hasBins, true);
    assert.ok(mvtOk >= 1 && mvtImmutable >= 1);

    // Zoom into z=14 centered on exact grid point (-119.84, 30.10) -> exact points
    await page.evaluate(() => document.querySelector("#pt-map").zoomTo(-119.84, 30.1, 14));
    await page.waitForFunction(() => {
      const feats = document.querySelector("#pt-map").queryRenderedFeatures();
      return feats.length > 0 && feats.some((f) => f.is_bin === false);
    }, null, { timeout: 20000 });

    // Remove & re-add <laceleaf-map> 3 times -> disconnectedCallback must release WebGL contexts
    await page.evaluate(async () => {
      for (let i = 0; i < 3; i++) {
        const old = document.querySelector("#pt-map");
        old.remove();
        const fresh = document.createElement("laceleaf-map");
        fresh.id = "pt-map";
        fresh.setAttribute("table", "big_pts");
        fresh.setAttribute("prefix", "/laceleaf");
        document.body.appendChild(fresh);
        await new Promise((r) => setTimeout(r, 400));
      }
    });
    const webgl = await page.evaluate(() => ({ c: window.__webglCreated, l: window.__webglLost }));
    assert.ok(webgl.c >= 4 && webgl.c - webgl.l <= 1, `WebGL leak: ${JSON.stringify(webgl)}`);

    // WebGL-unavailable fallback preview label (#16971): 50 unique locations -> "preview showing 20 of 50 locations"
    const fallbackBanner = await page.evaluate(async () => {
      const origMap = window.maplibregl.Map;
      window.maplibregl.Map = function() { throw new Error("no webgl"); };
      try {
        const fb = document.createElement("laceleaf-map");
        fb.id = "fb-map";
        fb.setAttribute("table", "fifty_pts");
        fb.setAttribute("prefix", "/laceleaf");
        document.body.appendChild(fb);
        await new Promise((r) => fb.addEventListener("map-meta", () => setTimeout(r, 150), { once: true }));
        const b = fb.querySelector(".tm-fallback-banner");
        return { hidden: b.hidden, text: b.textContent, fallback: fb.fallback };
      } finally {
        window.maplibregl.Map = origMap;
      }
    });
    assert.equal(fallbackBanner.fallback, true);
    assert.equal(fallbackBanner.hidden, false);
    assert.match(fallbackBanner.text, /WebGL unavailable.*preview showing 20 of 50 locations/i);

    assert.deepEqual(errors, [], `pageerrors: ${errors.join("; ")}`);
    console.log("ok");
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


@needs_browser
def test_laceleaf_map_point_tiles_webgl_cleanup_and_fallback_banner(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "pts.bucket", create=True) as b:
        n = 5_000
        b.add_table(
            "big_pts",
            pa.table({
                "id": list(range(n)),
                "lat": [30.0 + (i // 100) * 0.05 for i in range(n)],
                "lon": [-120.0 + (i % 100) * 0.08 for i in range(n)],
            }),
            key="id",
        )
        b.add_table(
            "fifty_pts",
            pa.table({
                "id": list(range(50)),
                "lat": [40.0 + i * 0.02 for i in range(50)],
                "lon": [-88.0 + i * 0.02 for i in range(50)],
            }),
            key="id",
        )
        html = (
            '<!doctype html><html><head><meta charset="utf-8">'
            '<link rel="stylesheet" href="/laceleaf/ui/laceleaf-map.css">'
            '<style>laceleaf-map { width: 640px; --laceleaf-map-height: 360px; }</style>'
            '</head><body><laceleaf-map id="pt-map" table="big_pts" prefix="/laceleaf"></laceleaf-map>'
            '<script type="module" src="/laceleaf/ui/index.js"></script></body></html>'
        ).encode("utf-8")

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if not ui.handle_http(self, b):
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            script_path = tmp_path / "run_pts.cjs"
            script_path.write_text(_POINT_MAP_BROWSER_JS, encoding="utf-8")
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(Path.home()),
                "PLAYWRIGHT": str(PLAYWRIGHT),
                "CHROME": str(CHROME),
                "URL": f"http://127.0.0.1:{srv.server_address[1]}/",
            }
            proc = subprocess.run([NODE, str(script_path)], capture_output=True, text=True, timeout=60, env=env, check=False)
            assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            assert proc.stdout.strip() == "ok"
        finally:
            srv.shutdown()
            srv.server_close()
            t.join()


_POINT_PA = pa.struct([("lat", pa.float64()), ("lon", pa.float64())])


def test_single_point_column_autodetect_and_routes(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "single_pt.bucket", create=True) as b:
        b.add_table(
            "places",
            pa.table({
                "id": ["p1", "p2"],
                "name": ["Chicago", "NullLoc"],
                "loc": pa.array(
                    [{"lat": 41.881832, "lon": -87.623177}, None],
                    type=_POINT_PA,
                ),
            }),
            key="id",
        )
        # View synthesizing an out-of-range Point struct verifies map_meta's SQL coordinate filter too.
        b.save_view(
            "places_with_bad",
            "SELECT id, name, loc FROM places "
            "UNION ALL SELECT 'p3' AS id, 'BadLoc' AS name, {'lat': 95.0::DOUBLE, 'lon': 0.0::DOUBLE} AS loc",
        )
        # Auto-pick label skips Point-typed columns even when no preferred label name exists.
        b.add_table(
            "id_only_pt",
            pa.table({
                "loc": pa.array([{"lat": 41.881832, "lon": -87.623177}], type=_POINT_PA),
                "code": ["C1"],
            }),
            key="code",
        )
        b.add_table("legacy_geo", pa.table({"id": ["l1"], "lat": [40.0], "lon": [-73.0]}), key="id")
        b.add_table("no_geo", pa.table({"id": ["n1"], "name": ["Plain"]}), key="id")

        meta = map_meta(b, "places")
        assert meta["point_col"] == "loc"
        assert meta["label_col"] == "name"
        assert meta["total_rows"] == 2
        assert meta["mapped_rows"] == 1
        assert meta["unique_locations"] == 1
        bad_view_meta = map_meta(b, "places_with_bad")
        assert bad_view_meta["total_rows"] == 3
        assert bad_view_meta["mapped_rows"] == 1
        assert meta["bounds"] == {
            "min_lat": 41.881832,
            "max_lat": 41.881832,
            "min_lon": -87.623177,
            "max_lon": -87.623177,
        }

        payload, immutable = map_tile(b, "places", 0, 0, 0, requested_version=meta["tile_version"])
        assert immutable is True
        feats = _decode_mvt_point_counts(payload)
        assert len(feats) == 1
        assert feats[0]["lat"] == 41.881832
        assert feats[0]["lon"] == -87.623177
        assert feats[0]["point_count"] == 1
        assert feats[0]["label"] == "Chicago"

        pts = map_points(b, "places", 41.881832, -87.623177)
        assert pts["total_rows"] == 1
        assert pts["rows"][0]["id"] == "p1"
        assert pts["rows"][0]["name"] == "Chicago"

        assert map_meta(b, "id_only_pt")["label_col"] == "code"
        assert map_meta(b, "legacy_geo")["point_col"] is None

        # URL builders and HTTP dispatch forward ?point=
        meta_u = ui.map_meta_url("places", point="loc")
        tile_u = ui.map_tile_url("places", 0, 0, 0, label="name", point="loc", version=meta["tile_version"])
        pts_u = ui.map_points_url("places", 41.881832, -87.623177, point="loc")
        assert "point=loc" in meta_u and "point=loc" in tile_u and "point=loc" in pts_u

        resp_meta = ui.dispatch(b, "GET", meta_u)
        assert resp_meta is not None and resp_meta.status == 200
        assert json.loads(resp_meta.to_bytes())["point_col"] == "loc"

        resp_tile = ui.dispatch(b, "GET", tile_u)
        assert resp_tile is not None and resp_tile.status == 200
        assert _decode_mvt_point_counts(resp_tile.to_bytes())[0]["lat"] == 41.881832

        resp_pts = ui.dispatch(b, "GET", pts_u)
        assert resp_pts is not None and resp_pts.status == 200
        assert json.loads(resp_pts.to_bytes())["total_rows"] == 1

        # Invalid point_col and non-geo tables fail with invalid_argument (HTTP 400)
        for bad_col in ("missing_col", "name"):
            with pytest.raises(laceleaf.LaceleafError) as exc_info:
                map_meta(b, "places", point_col=bad_col)
            assert exc_info.value.code == "invalid_argument"
            bad_resp = ui.dispatch(b, "GET", ui.map_meta_url("places", point=bad_col))
            assert bad_resp is not None and bad_resp.status == 400

        with pytest.raises(laceleaf.LaceleafError) as exc_info:
            map_meta(b, "no_geo")
        assert exc_info.value.code == "invalid_argument"


def test_multiple_point_columns_cache_isolation_and_bindings(tmp_path: Path) -> None:
    # Codex #18308 regression: two Point columns on the same row(s) with the same label must
    # never collide in the tile LRU cache at the same revision and tile coordinate (0/0/0).
    home_lat, home_lon = 41.881832, -87.623177
    off1_lat, off1_lon = 34.052235, -118.243683
    off2_lat, off2_lon = 40.712776, -74.005974

    with laceleaf.open(tmp_path / "multi_pt.bucket", create=True) as b:
        b.add_table(
            "commuters",
            pa.table({
                "id": ["r1", "r2"],
                "name": ["SameLabel", "SameLabel"],
                "home": pa.array(
                    [{"lat": home_lat, "lon": home_lon}, {"lat": home_lat, "lon": home_lon}],
                    type=_POINT_PA,
                ),
                "office": pa.array(
                    [{"lat": off1_lat, "lon": off1_lon}, {"lat": off2_lat, "lon": off2_lon}],
                    type=_POINT_PA,
                ),
            }),
            key="id",
        )

        # 1. Omitting point= without bindings raises invalid_argument listing both columns.
        for fn in (
            lambda: map_meta(b, "commuters"),
            lambda: map_tile(b, "commuters", 0, 0, 0),
            lambda: map_points(b, "commuters", home_lat, home_lon),
        ):
            with pytest.raises(laceleaf.LaceleafError) as exc_info:
                fn()
            assert exc_info.value.code == "invalid_argument"
            assert "home" in exc_info.value.message and "office" in exc_info.value.message

        resp_ambig = ui.dispatch(b, "GET", ui.map_meta_url("commuters"))
        assert resp_ambig is not None and resp_ambig.status == 400

        # 2. Request point="home" then point="office" at zoom 0 (tile 0/0/0) without editing the table.
        meta_home = map_meta(b, "commuters", point_col="home")
        meta_office = map_meta(b, "commuters", point_col="office")
        assert meta_home["point_col"] == "home"
        assert meta_office["point_col"] == "office"
        assert meta_home["label_col"] == "name" and meta_office["label_col"] == "name"
        assert meta_home["tile_version"] == meta_office["tile_version"]
        assert meta_home["unique_locations"] == 1
        assert meta_office["unique_locations"] == 2
        assert meta_home["bounds"] == {
            "min_lat": home_lat,
            "max_lat": home_lat,
            "min_lon": home_lon,
            "max_lon": home_lon,
        }
        assert meta_office["bounds"] == {
            "min_lat": off1_lat,
            "max_lat": off2_lat,
            "min_lon": off1_lon,
            "max_lon": off2_lon,
        }

        tile_home, imm_home = map_tile(
            b, "commuters", 0, 0, 0, point_col="home", requested_version=meta_home["tile_version"]
        )
        tile_office, imm_office = map_tile(
            b, "commuters", 0, 0, 0, point_col="office", requested_version=meta_office["tile_version"]
        )
        assert imm_home is True and imm_office is True
        assert tile_home != tile_office

        feats_home = _decode_mvt_point_counts(tile_home)
        feats_office = _decode_mvt_point_counts(tile_office)
        assert len(feats_home) == 1
        assert feats_home[0]["lat"] == home_lat and feats_home[0]["lon"] == home_lon
        assert feats_home[0]["point_count"] == 2

        office_coords = {(round(float(f["lat"]), 6), round(float(f["lon"]), 6)) for f in feats_office}
        assert office_coords == {(off1_lat, off1_lon), (off2_lat, off2_lon)}
        assert sum(int(f["point_count"]) for f in feats_office) == 2

        pts_home = map_points(b, "commuters", home_lat, home_lon, point_col="home")
        assert pts_home["total_rows"] == 2
        assert [r["id"] for r in pts_home["rows"]] == ["r1", "r2"]
        assert map_points(b, "commuters", off1_lat, off1_lon, point_col="home")["total_rows"] == 0

        pts_office = map_points(b, "commuters", off1_lat, off1_lon, point_col="office")
        assert pts_office["total_rows"] == 1
        assert [r["id"] for r in pts_office["rows"]] == ["r1"]
        assert map_points(b, "commuters", home_lat, home_lon, point_col="office")["total_rows"] == 0

        # HTTP dispatch must also keep home and office tiles/points isolated.
        http_home = ui.dispatch(
            b, "GET", ui.map_tile_url("commuters", 0, 0, 0, point="home", version=meta_home["tile_version"])
        )
        http_office = ui.dispatch(
            b, "GET", ui.map_tile_url("commuters", 0, 0, 0, point="office", version=meta_office["tile_version"])
        )
        assert http_home is not None and http_home.status == 200
        assert http_office is not None and http_office.status == 200
        assert http_home.to_bytes() == tile_home
        assert http_office.to_bytes() == tile_office

        # 3. Setting geo binding defaults to "office" while explicit point_col still overrides.
        b.set_bindings("commuters", {"geo": {"kind": "geo", "column": "office"}})
        default_meta = map_meta(b, "commuters")
        assert default_meta["point_col"] == "office"
        default_tile, _ = map_tile(b, "commuters", 0, 0, 0, requested_version=default_meta["tile_version"])
        assert default_tile == tile_office
        default_pts = map_points(b, "commuters", off1_lat, off1_lon)
        assert default_pts["total_rows"] == 1 and default_pts["rows"][0]["id"] == "r1"
        assert map_meta(b, "commuters", point_col="home")["point_col"] == "home"

        # Direct "point" and "label" binding keys are also honored.
        b.set_bindings("commuters", {"point": "home", "label": "id"})
        bound_meta = map_meta(b, "commuters")
        assert bound_meta["point_col"] == "home"
        assert bound_meta["label_col"] == "id"

        # Dict-shaped bindings["point"] and kind="point" under another key both resolve cleanly.
        b.set_bindings("commuters", {"point": {"kind": "point", "column": "office"}})
        dict_pt_meta = map_meta(b, "commuters")
        assert dict_pt_meta["point_col"] == "office"

        b.set_bindings("commuters", {"location": {"kind": "point", "column": "home"}})
        kind_pt_meta = map_meta(b, "commuters")
        assert kind_pt_meta["point_col"] == "home"


def test_point_column_same_name_as_table_does_not_shadow_lat_lon_columns(tmp_path: Path) -> None:
    """Table named 'loc' with Point column 'loc' plus scalar columns 'lat'/'lon' must read struct fields."""
    with laceleaf.open(tmp_path / "shadow.bucket", create=True) as b:
        b.add_table(
            "loc",
            [{"id": 1, "name": "NYC", "loc": laceleaf.Point(40.7, -74.0), "lat": 10.0, "lon": 20.0}],
            key="id",
        )
        meta = map_meta(b, "loc")
        assert meta["point_col"] == "loc"
        assert meta["bounds"] == {
            "min_lat": 40.7,
            "max_lat": 40.7,
            "min_lon": -74.0,
            "max_lon": -74.0,
        }
        payload, _ = map_tile(b, "loc", 0, 0, 0, requested_version=meta["tile_version"])
        feats = _decode_mvt_point_counts(payload)
        assert len(feats) == 1
        assert feats[0]["lat"] == 40.7 and feats[0]["lon"] == -74.0
        pts = map_points(b, "loc", 40.7, -74.0)
        assert pts["total_rows"] == 1
        assert pts["rows"][0]["name"] == "NYC"


def test_filtered_map_meta_tile_cache_isolation_and_points(tmp_path: Path) -> None:
    import math

    shared_lat, shared_lon = 41.881832, -87.623177
    other_lat, other_lon = 34.052235, -118.243683

    def _tile_xy(lat: float, lon: float, z: int) -> tuple[int, int]:
        n = 1 << z
        tx = int((lon + 180.0) / 360.0 * n)
        lat_rad = math.radians(lat)
        ty = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
        return tx, ty

    with laceleaf.open(tmp_path / "filtered.bucket", create=True) as b:
        b.add_table(
            "places",
            pa.table({
                "id": ["p1", "p2", "p3", "p4"],
                "cat": ["alpha", "beta", "alpha", "alpha"],
                "name": ["AlphaShared", "BetaShared", "AlphaWest", "AlphaUnmapped"],
                "lat": [shared_lat, shared_lat, other_lat, None],
                "lon": [shared_lon, shared_lon, other_lon, None],
            }),
            key="id",
        )

        # Invalid empty / whitespace / semicolon-only source_sql fails cleanly.
        for bad_sql in ("", "   ", ";", "  ;  "):
            with pytest.raises(laceleaf.LaceleafError) as exc_info:
                map_meta(b, "places", source_sql=bad_sql)
            assert exc_info.value.code == "invalid_argument"
            with pytest.raises(laceleaf.LaceleafError) as exc_info:
                map_tile(b, "places", 0, 0, 0, source_sql=bad_sql)
            assert exc_info.value.code == "invalid_argument"
            with pytest.raises(laceleaf.LaceleafError) as exc_info:
                map_points(b, "places", shared_lat, shared_lon, source_sql=bad_sql)
            assert exc_info.value.code == "invalid_argument"

        meta_all = map_meta(b, "places")
        assert meta_all["filtered"] is False
        assert meta_all["total_rows"] == 4
        assert meta_all["mapped_rows"] == 3
        assert meta_all["unfiltered_total_rows"] == 4
        assert meta_all["unfiltered_mapped_rows"] == 3
        assert meta_all["unique_locations"] == 2
        assert meta_all["bounds"] == {
            "min_lat": other_lat,
            "max_lat": shared_lat,
            "min_lon": other_lon,
            "max_lon": shared_lon,
        }

        # Filter using WHERE + list parameter (and trailing semicolon/whitespace stripped).
        sql_in = '  SELECT * FROM "places" WHERE list_contains(?, "cat");  '
        sql_eq = 'SELECT * FROM "places" WHERE "cat" = ?'

        meta_alpha = map_meta(b, "places", source_sql=sql_in, source_params=[["alpha"]])
        meta_beta = map_meta(b, "places", source_sql=sql_eq, source_params=["beta"])
        meta_empty = map_meta(b, "places", source_sql=sql_eq, source_params=["gamma"])

        assert meta_alpha["filtered"] is True
        assert meta_alpha["total_rows"] == 3
        assert meta_alpha["mapped_rows"] == 2
        assert meta_alpha["unfiltered_total_rows"] == 4
        assert meta_alpha["unfiltered_mapped_rows"] == 3
        assert meta_alpha["unique_locations"] == 2
        assert meta_alpha["bounds"] == {
            "min_lat": other_lat,
            "max_lat": shared_lat,
            "min_lon": other_lon,
            "max_lon": shared_lon,
        }

        assert meta_beta["filtered"] is True
        assert meta_beta["total_rows"] == 1
        assert meta_beta["mapped_rows"] == 1
        assert meta_beta["unfiltered_total_rows"] == 4
        assert meta_beta["unfiltered_mapped_rows"] == 3
        assert meta_beta["unique_locations"] == 1
        assert meta_beta["bounds"] == {
            "min_lat": shared_lat,
            "max_lat": shared_lat,
            "min_lon": shared_lon,
            "max_lon": shared_lon,
        }

        assert meta_empty["filtered"] is True
        assert meta_empty["total_rows"] == 0
        assert meta_empty["mapped_rows"] == 0
        assert meta_empty["unfiltered_total_rows"] == 4
        assert meta_empty["unfiltered_mapped_rows"] == 3
        assert meta_empty["unique_locations"] == 0
        assert meta_empty["bounds"] is None
        assert meta_empty["top_locations"] == []

        # Distinct tile_version for unfiltered / alpha / beta / empty on the SAME bucket revision
        # even when filter_key is omitted.
        versions = {
            meta_all["tile_version"],
            meta_alpha["tile_version"],
            meta_beta["tile_version"],
            meta_empty["tile_version"],
        }
        assert len(versions) == 4
        assert meta_alpha["tile_version"].startswith(f"{meta_all['tile_version']}-")
        assert meta_beta["tile_version"].startswith(f"{meta_all['tile_version']}-")

        # Same SQL with different params or filter_key must never collide.
        meta_alpha_eq = map_meta(b, "places", source_sql=sql_eq, source_params=["alpha"])
        meta_alpha_keyed = map_meta(b, "places", source_sql=sql_eq, source_params=["alpha"], filter_key="k1")
        assert meta_alpha_eq["tile_version"] != meta_beta["tile_version"]
        assert meta_alpha_eq["tile_version"] != meta_alpha_keyed["tile_version"]

        # Grid zoom (z=0/0/0): LRU cache must isolate unfiltered / alpha / beta / empty on same revision.
        t_all, imm_all = map_tile(b, "places", 0, 0, 0, requested_version=meta_all["tile_version"])
        t_alpha, imm_alpha = map_tile(
            b, "places", 0, 0, 0,
            requested_version=meta_alpha["tile_version"],
            source_sql=sql_in,
            source_params=[["alpha"]],
        )
        t_beta, imm_beta = map_tile(
            b, "places", 0, 0, 0,
            requested_version=meta_beta["tile_version"],
            source_sql=sql_eq,
            source_params=["beta"],
        )
        t_empty, imm_empty = map_tile(
            b, "places", 0, 0, 0,
            requested_version=meta_empty["tile_version"],
            source_sql=sql_eq,
            source_params=["gamma"],
        )

        assert imm_all is True and imm_alpha is True and imm_beta is True and imm_empty is True
        assert t_empty == b""
        assert len({t_all, t_alpha, t_beta, t_empty}) == 4

        feats_all = _decode_mvt_point_counts(t_all)
        feats_alpha = _decode_mvt_point_counts(t_alpha)
        feats_beta = _decode_mvt_point_counts(t_beta)
        assert sum(int(f["point_count"]) for f in feats_all) == 3
        assert sum(int(f["point_count"]) for f in feats_alpha) == 2
        assert sum(int(f["point_count"]) for f in feats_beta) == 1
        assert len(feats_beta) == 1 and feats_beta[0]["label"] == "BetaShared"

        # Mismatched requested_version must NOT be marked immutable (both cache hit and miss).
        t_beta_wrong_v, imm_beta_wrong_v = map_tile(
            b, "places", 0, 0, 0,
            requested_version=meta_all["tile_version"],
            source_sql=sql_eq,
            source_params=["beta"],
        )
        assert t_beta_wrong_v == t_beta
        assert imm_beta_wrong_v is False

        t_alpha_wrong_v, imm_alpha_wrong_v = map_tile(
            b, "places", 0, 0, 0,
            requested_version=meta_beta["tile_version"],
            source_sql=sql_eq,
            source_params=["alpha"],
        )
        assert imm_alpha_wrong_v is False
        assert sum(int(f["point_count"]) for f in _decode_mvt_point_counts(t_alpha_wrong_v)) == 2

        # Exact zoom (z=14) at the shared coordinate: verifies base_params ordering in exact query too.
        tx, ty = _tile_xy(shared_lat, shared_lon, 14)
        z14_all, imm14_all = map_tile(b, "places", 14, tx, ty, requested_version=meta_all["tile_version"])
        z14_alpha, imm14_alpha = map_tile(
            b, "places", 14, tx, ty,
            requested_version=meta_alpha["tile_version"],
            source_sql=sql_in,
            source_params=[["alpha"]],
        )
        z14_beta, imm14_beta = map_tile(
            b, "places", 14, tx, ty,
            requested_version=meta_beta["tile_version"],
            source_sql=sql_eq,
            source_params=["beta"],
        )
        assert imm14_all is True and imm14_alpha is True and imm14_beta is True
        f14_all = _decode_mvt_point_counts(z14_all)
        f14_alpha = _decode_mvt_point_counts(z14_alpha)
        f14_beta = _decode_mvt_point_counts(z14_beta)
        assert len(f14_all) == 1 and f14_all[0]["point_count"] == 2
        assert len(f14_alpha) == 1 and f14_alpha[0]["point_count"] == 1 and f14_alpha[0]["label"] == "AlphaShared"
        assert len(f14_beta) == 1 and f14_beta[0]["point_count"] == 1 and f14_beta[0]["label"] == "BetaShared"

        # map_points at the shared coordinate returns only matching category rows.
        pts_all = map_points(b, "places", shared_lat, shared_lon)
        assert pts_all["total_rows"] == 2
        assert [r["id"] for r in pts_all["rows"]] == ["p1", "p2"]

        pts_alpha = map_points(b, "places", shared_lat, shared_lon, source_sql=sql_in, source_params=[["alpha"]])
        assert pts_alpha["total_rows"] == 1
        assert [r["id"] for r in pts_alpha["rows"]] == ["p1"]

        pts_beta = map_points(b, "places", shared_lat, shared_lon, source_sql=sql_eq, source_params=["beta"])
        assert pts_beta["total_rows"] == 1
        assert [r["id"] for r in pts_beta["rows"]] == ["p2"]

        pts_empty = map_points(b, "places", shared_lat, shared_lon, source_sql=sql_eq, source_params=["gamma"])
        assert pts_empty["total_rows"] == 0
        assert pts_empty["rows"] == []

        # Trailing '--' SQL comment must not comment out the closing ')' of the wrapped subquery.
        sql_comment = 'SELECT * FROM "places" WHERE "cat" = ? -- trailing comment'
        meta_cmt = map_meta(b, "places", source_sql=sql_comment, source_params=["beta"])
        assert meta_cmt["mapped_rows"] == 1
        assert meta_cmt["unique_locations"] == 1
        tile_cmt, imm_cmt = map_tile(
            b, "places", 0, 0, 0,
            requested_version=meta_cmt["tile_version"],
            source_sql=sql_comment,
            source_params=["beta"],
        )
        assert imm_cmt is True
        assert sum(int(f["point_count"]) for f in _decode_mvt_point_counts(tile_cmt)) == 1
        pts_cmt = map_points(b, "places", shared_lat, shared_lon, source_sql=sql_comment, source_params=["beta"])
        assert pts_cmt["total_rows"] == 1 and [r["id"] for r in pts_cmt["rows"]] == ["p2"]

        # Generator source_params must be materialized once (not exhausted before SQL execution on cache miss).
        meta_gen = map_meta(b, "places", source_sql=sql_eq, source_params=(x for x in ["beta"]), filter_key="gen")
        assert meta_gen["mapped_rows"] == 1
        tile_gen_z0, imm_gen_z0 = map_tile(
            b, "places", 0, 0, 0,
            requested_version=meta_gen["tile_version"],
            source_sql=sql_eq,
            source_params=(x for x in ["beta"]),
            filter_key="gen",
        )
        assert imm_gen_z0 is True
        assert sum(int(f["point_count"]) for f in _decode_mvt_point_counts(tile_gen_z0)) == 1
        tile_gen, imm_gen = map_tile(
            b, "places", 14, tx, ty,
            requested_version=meta_gen["tile_version"],
            source_sql=sql_eq,
            source_params=(x for x in ["beta"]),
            filter_key="gen",
        )
        assert imm_gen is True
        f14_gen = _decode_mvt_point_counts(tile_gen)
        assert len(f14_gen) == 1 and f14_gen[0]["label"] == "BetaShared"
        pts_gen = map_points(b, "places", shared_lat, shared_lon, source_sql=sql_eq, source_params=(x for x in ["beta"]))
        assert pts_gen["total_rows"] == 1 and [r["id"] for r in pts_gen["rows"]] == ["p2"]

        # Non-JSON params (e.g. datetime.date) must not collide with their repr string in cache tags.
        from datetime import date

        from laceleaf.ui.map_tiles import _filter_cache_tag

        d = date(2024, 1, 1)
        assert _filter_cache_tag(sql_eq, [d], None) != _filter_cache_tag(sql_eq, [repr(d)], None)


_FILTERED_MAP_BROWSER_JS = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1000, height: 800 } });
    const errors = [];
    const reqUrls = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("request", (req) => {
      if (req.url().includes("/tiles/")) reqUrls.push(req.url());
    });

    await page.goto(process.env.URL);
    await page.waitForFunction(() => {
      const m = document.querySelector("#flt-map");
      return m && m.meta && !m.fallback && m.queryRenderedFeatures().length > 0;
    }, null, { timeout: 25000 });

    const initial = await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      const feats = m.queryRenderedFeatures();
      return {
        mapKey: m._mapKey,
        metaText: m.querySelector(".tm-meta").textContent,
        mapped: m.meta.mapped_rows,
        unfiltered: m.meta.unfiltered_mapped_rows,
        filtered: m.meta.filtered,
        tileVersion: m.meta.tile_version,
        totalCount: feats.reduce((acc, f) => acc + Number(f.point_count || 0), 0),
        zoom: m._map.getZoom(),
      };
    });
    assert.equal(initial.mapped, 3);
    assert.equal(initial.unfiltered, 3);
    assert.equal(initial.filtered, false);
    assert.equal(initial.metaText, "3 mapped · 2 unique");
    assert.equal(initial.totalCount, 3);

    // 1. Set query with leading '?' and reserved keys (v, label, point) that must be stripped.
    reqUrls.length = 0;
    await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      window.__metaDone = new Promise((r) => m.addEventListener("map-meta", () => r(true), { once: true }));
      m.query = "?cat=alpha&v=hijack&label=hijack&point=hijack";
    });
    await page.evaluate(() => window.__metaDone);
    await page.waitForFunction(() => {
      const m = document.querySelector("#flt-map");
      const feats = m.queryRenderedFeatures();
      return m.meta && m.meta.mapped_rows === 2 && feats.length > 0 &&
        feats.reduce((acc, f) => acc + Number(f.point_count || 0), 0) === 2;
    }, null, { timeout: 20000 });

    const alphaState = await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      const feats = m.queryRenderedFeatures();
      return {
        queryProp: m.query,
        queryAttr: m.getAttribute("query"),
        mapKey: m._mapKey,
        metaText: m.querySelector(".tm-meta").textContent,
        tileVersion: m.meta.tile_version,
        totalCount: feats.reduce((acc, f) => acc + Number(f.point_count || 0), 0),
      };
    });
    assert.equal(alphaState.queryProp, "cat=alpha&v=hijack&label=hijack&point=hijack");
    assert.equal(alphaState.queryAttr, "cat=alpha&v=hijack&label=hijack&point=hijack");
    assert.notEqual(alphaState.mapKey, initial.mapKey);
    assert.notEqual(alphaState.tileVersion, initial.tileVersion);
    assert.equal(alphaState.metaText, "2 of 3 mapped · 2 unique");
    assert.equal(alphaState.totalCount, 2);

    const alphaMetaReq = reqUrls.find((u) => u.includes("/tiles/meta"));
    const alphaTileReq = reqUrls.find((u) => u.includes(".mvt"));
    assert.ok(alphaMetaReq && alphaMetaReq.includes("cat=alpha"), `alpha meta url: ${alphaMetaReq}`);
    assert.ok(!alphaMetaReq.includes("hijack"), `reserved keys leaked in meta url: ${alphaMetaReq}`);
    assert.ok(alphaTileReq && alphaTileReq.includes("cat=alpha"), `alpha tile url: ${alphaTileReq}`);
    assert.ok(!alphaTileReq.includes("hijack"), `reserved keys leaked in tile url: ${alphaTileReq}`);

    // 2. Switch to single-point category 'beta' without any bucket revision change -> bounds/zoom/tiles update.
    reqUrls.length = 0;
    await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      window.__metaDone = new Promise((r) => m.addEventListener("map-meta", () => r(true), { once: true }));
      m.setAttribute("query", "cat=beta");
    });
    await page.evaluate(() => window.__metaDone);
    await page.waitForFunction(() => {
      const m = document.querySelector("#flt-map");
      const feats = m.queryRenderedFeatures();
      return m.meta && m.meta.mapped_rows === 1 && feats.length === 1 && feats[0].label === "BetaShared";
    }, null, { timeout: 20000 });

    const betaState = await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      const c = m._map.getCenter();
      return {
        mapKey: m._mapKey,
        metaText: m.querySelector(".tm-meta").textContent,
        zoom: m._map.getZoom(),
        centerLat: c.lat,
        centerLon: c.lng,
      };
    });
    assert.notEqual(betaState.mapKey, alphaState.mapKey);
    assert.equal(betaState.metaText, "1 of 3 mapped · 1 unique");
    assert.ok(Math.abs(betaState.centerLat - 41.881832) < 0.05, `centerLat=${betaState.centerLat}`);
    assert.ok(Math.abs(betaState.centerLon - (-87.623177)) < 0.05, `centerLon=${betaState.centerLon}`);
    assert.ok(betaState.zoom >= 10, `expected single-point zoom >= 10, got ${betaState.zoom}`);
    assert.ok(reqUrls.some((u) => u.includes(".mvt") && u.includes("cat=beta")));

    // 2b. Panning away on a single-point filtered map and calling fitBounds() must jump back to the single point.
    const refitSingle = await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      m.zoomTo(0, 0, 2);
      const panned = m._map.getCenter();
      const pannedZoom = m._map.getZoom();
      m.fitBounds();
      const after = m._map.getCenter();
      return {
        pannedLat: panned.lat,
        pannedLon: panned.lng,
        pannedZoom,
        afterLat: after.lat,
        afterLon: after.lng,
        afterZoom: m._map.getZoom(),
      };
    });
    assert.ok(Math.abs(refitSingle.pannedLat) < 1 && Math.abs(refitSingle.pannedLon) < 1);
    assert.ok(refitSingle.pannedZoom < 3);
    assert.ok(Math.abs(refitSingle.afterLat - 41.881832) < 0.05, `afterLat=${refitSingle.afterLat}`);
    assert.ok(Math.abs(refitSingle.afterLon - (-87.623177)) < 0.05, `afterLon=${refitSingle.afterLon}`);
    assert.equal(Math.round(refitSingle.afterZoom), 11);

    // 3. Custom server keeping tile_version CONSTANT across query changes must STILL rebuild mapKey & tiles.
    reqUrls.length = 0;
    await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      window.__metaDone = new Promise((r) => m.addEventListener("map-meta", () => r(true), { once: true }));
      m.query = "cat=alpha&const_v=1";
    });
    await page.evaluate(() => window.__metaDone);
    await page.waitForFunction(() => {
      const m = document.querySelector("#flt-map");
      const feats = m.queryRenderedFeatures();
      return m.meta && m.meta.tile_version === "fixed-v1" &&
        feats.reduce((acc, f) => acc + Number(f.point_count || 0), 0) === 2;
    }, null, { timeout: 20000 });
    const constAlpha = await page.evaluate(() => ({
      mapKey: document.querySelector("#flt-map")._mapKey,
      tileVersion: document.querySelector("#flt-map").meta.tile_version,
    }));

    reqUrls.length = 0;
    await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      window.__metaDone = new Promise((r) => m.addEventListener("map-meta", () => r(true), { once: true }));
      m.query = "cat=beta&const_v=1";
    });
    await page.evaluate(() => window.__metaDone);
    await page.waitForFunction(() => {
      const m = document.querySelector("#flt-map");
      const feats = m.queryRenderedFeatures();
      return m.meta && m.meta.tile_version === "fixed-v1" && feats.length === 1 && feats[0].label === "BetaShared";
    }, null, { timeout: 20000 });
    const constBeta = await page.evaluate(() => ({
      mapKey: document.querySelector("#flt-map")._mapKey,
      tileVersion: document.querySelector("#flt-map").meta.tile_version,
      metaText: document.querySelector("#flt-map").querySelector(".tm-meta").textContent,
    }));
    assert.equal(constAlpha.tileVersion, "fixed-v1");
    assert.equal(constBeta.tileVersion, "fixed-v1");
    assert.notEqual(constAlpha.mapKey, constBeta.mapKey);
    assert.equal(constBeta.metaText, "1 of 3 mapped · 1 unique");
    assert.ok(reqUrls.some((u) => u.includes(".mvt") && u.includes("cat=beta") && u.includes("const_v=1")));

    // 4. Empty filtered result (mapped_rows=0, bounds=null): updates cleanly without throwing.
    await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      window.__metaDone = new Promise((r) => m.addEventListener("map-meta", () => r(true), { once: true }));
      m.query = "cat=none";
    });
    await page.evaluate(() => window.__metaDone);
    await page.waitForTimeout(250);
    const emptyState = await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      m.fitBounds();
      return {
        mapped: m.meta.mapped_rows,
        bounds: m.meta.bounds,
        metaText: m.querySelector(".tm-meta").textContent,
        rendered: m.queryRenderedFeatures().length,
      };
    });
    assert.equal(emptyState.mapped, 0);
    assert.equal(emptyState.bounds, null);
    assert.equal(emptyState.metaText, "0 of 3 mapped · 0 unique");
    assert.equal(emptyState.rendered, 0);

    // 5. Fallback mode empty filtered redraw works cleanly without throwing.
    const emptyFallback = await page.evaluate(async () => {
      const origMap = window.maplibregl.Map;
      window.maplibregl.Map = function() { throw new Error("no webgl"); };
      try {
        const fb = document.createElement("laceleaf-map");
        fb.id = "flt-fb";
        fb.setAttribute("table", "places");
        fb.setAttribute("prefix", "/laceleaf");
        fb.setAttribute("query", "cat=none");
        document.body.appendChild(fb);
        await new Promise((r) => fb.addEventListener("map-meta", () => setTimeout(r, 150), { once: true }));
        return {
          fallback: fb.fallback,
          bannerText: fb.querySelector(".tm-fallback-banner").textContent,
          metaText: fb.querySelector(".tm-meta").textContent,
          hasCanvas: Boolean(fb.querySelector("canvas.tm-fallback-canvas")),
        };
      } finally {
        window.maplibregl.Map = origMap;
      }
    });
    assert.equal(emptyFallback.fallback, true);
    assert.equal(emptyFallback.hasCanvas, true);
    assert.match(emptyFallback.bannerText, /0 locations/i);
    assert.equal(emptyFallback.metaText, "0 of 3 mapped · 0 unique");

    // 6. Clearing query removes attribute and restores unfiltered meta bar.
    await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      window.__metaDone = new Promise((r) => m.addEventListener("map-meta", () => r(true), { once: true }));
      m.query = "";
    });
    await page.evaluate(() => window.__metaDone);
    await page.waitForFunction(() => {
      const m = document.querySelector("#flt-map");
      const feats = m.queryRenderedFeatures();
      return m.meta && m.meta.mapped_rows === 3 &&
        feats.reduce((acc, f) => acc + Number(f.point_count || 0), 0) === 3;
    }, null, { timeout: 20000 });
    const cleared = await page.evaluate(() => {
      const m = document.querySelector("#flt-map");
      return {
        hasAttr: m.hasAttribute("query"),
        queryProp: m.query,
        metaText: m.querySelector(".tm-meta").textContent,
      };
    });
    assert.equal(cleared.hasAttr, false);
    assert.equal(cleared.queryProp, "");
    assert.equal(cleared.metaText, "3 mapped · 2 unique");

    assert.deepEqual(errors, [], `pageerrors: ${errors.join("; ")}`);
    console.log("ok");
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


@needs_browser
def test_laceleaf_map_query_attribute_rebuilds_without_revision_bump(tmp_path: Path) -> None:
    from urllib.parse import parse_qs, urlsplit

    shared_lat, shared_lon = 41.881832, -87.623177
    other_lat, other_lon = 34.052235, -118.243683

    with laceleaf.open(tmp_path / "flt_browser.bucket", create=True) as b:
        b.add_table(
            "places",
            pa.table({
                "id": ["p1", "p2", "p3"],
                "cat": ["alpha", "beta", "alpha"],
                "name": ["AlphaShared", "BetaShared", "AlphaWest"],
                "lat": [shared_lat, shared_lat, other_lat],
                "lon": [shared_lon, shared_lon, other_lon],
            }),
            key="id",
        )
        html = (
            '<!doctype html><html><head><meta charset="utf-8">'
            '<link rel="stylesheet" href="/laceleaf/ui/laceleaf-map.css">'
            '<style>laceleaf-map { width: 640px; --laceleaf-map-height: 360px; }</style>'
            '</head><body><laceleaf-map id="flt-map" table="places" prefix="/laceleaf"></laceleaf-map>'
            '<script type="module" src="/laceleaf/ui/index.js"></script></body></html>'
        ).encode("utf-8")

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                parts = urlsplit(self.path)
                if parts.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                qs = parse_qs(parts.query)
                cat = qs.get("cat", [None])[0]
                const_v = qs.get("const_v", [None])[0]
                src_sql = 'SELECT * FROM "places" WHERE "cat" = ?' if cat is not None else None
                src_params = [cat] if cat is not None else ()

                if parts.path == "/laceleaf/tables/places/tiles/meta":
                    meta = map_meta(
                        b,
                        "places",
                        label_col=qs.get("label", [None])[0],
                        point_col=qs.get("point", [None])[0],
                        source_sql=src_sql,
                        source_params=src_params,
                    )
                    if const_v:
                        meta["tile_version"] = "fixed-v1"
                    body = json.dumps(meta).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if parts.path.startswith("/laceleaf/tables/places/tiles/") and parts.path.endswith(".mvt"):
                    segs = parts.path.removeprefix("/laceleaf/tables/places/tiles/").removesuffix(".mvt").split("/")
                    z, x, y = int(segs[0]), int(segs[1]), int(segs[2])
                    payload, immutable = map_tile(
                        b,
                        "places",
                        z,
                        x,
                        y,
                        label_col=qs.get("label", [None])[0],
                        point_col=qs.get("point", [None])[0],
                        requested_version=qs.get("v", [None])[0],
                        source_sql=src_sql,
                        source_params=src_params,
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/vnd.mapbox-vector-tile")
                    self.send_header(
                        "Cache-Control",
                        "public, max-age=31536000, immutable" if immutable and not const_v else "no-cache",
                    )
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if not ui.handle_http(self, b):
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            script_path = tmp_path / "run_flt.cjs"
            script_path.write_text(_FILTERED_MAP_BROWSER_JS, encoding="utf-8")
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(Path.home()),
                "PLAYWRIGHT": str(PLAYWRIGHT),
                "CHROME": str(CHROME),
                "URL": f"http://127.0.0.1:{srv.server_address[1]}/",
            }
            proc = subprocess.run([NODE, str(script_path)], capture_output=True, text=True, timeout=60, env=env, check=False)
            assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            assert proc.stdout.strip() == "ok"
        finally:
            srv.shutdown()
            srv.server_close()
            t.join()
