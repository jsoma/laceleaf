"""Tests for the unified `<laceleaf-map>` component in `laceleaf.ui` (GeoBox/GeoJSON shapes + planar UTM + MapLibre GL)."""
from __future__ import annotations

import functools
import http.server
import json
import os
import struct
import subprocess
import threading
import zlib
from pathlib import Path

import pytest

from laceleaf import ui

ASSETS = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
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


def _tiny_png(r: int, g: int, b: int) -> bytes:
    width, height = 8, 8
    raw = b"".join(b"\x00" + bytes([r, g, b]) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@pytest.mark.skipif(not Path(NODE).exists(), reason="node not available")
def test_laceleaf_map_node_esm_import_without_dom() -> None:
    js_path = ASSETS / "laceleaf-map.js"
    script = (
        f"import {{ normalizeShape, checkCrsCompatibility, chooseProjection }} from {json.dumps(js_path.as_uri())};\n"
        "const s1 = normalizeShape({ west: -74.0, south: 40.7, east: -73.9, north: 40.8, epsg: 4326, key: 'nyc' }, 0);\n"
        "if (!s1 || s1.key !== 'nyc') throw new Error('bad geobox');\n"
        "if (chooseProjection([s1]) !== 'mercator') throw new Error('expected mercator');\n"
        "const s2 = normalizeShape({ west: 1000, south: 2000, east: 1600, north: 2200, epsg: 32618 }, 0);\n"
        "if (chooseProjection([s2]) !== 'planar') throw new Error('expected planar');\n"
        "const gjson = normalizeShape({ type: 'Polygon', coordinates: [[[-74,40.7],[-73.9,40.7],[-73.9,40.8],[-74,40.8],[-74,40.7]]] }, 1);\n"
        "if (gjson.epsg !== 4326) throw new Error('GeoJSON should imply EPSG:4326');\n"
        "if (!checkCrsCompatibility([s2, gjson])) throw new Error('expected mixed CRS error');\n"
        "if (chooseProjection([s2, gjson]) !== 'mixed') throw new Error('expected mixed projection');\n"
        "console.log('ok');\n"
    )
    proc = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "ok"


BROWSER_SCRIPT = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 960, height: 820 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true);
    await page.waitForFunction(() => {
      const g = document.querySelector("#map-geo");
      const t = document.querySelector("#map-tiles");
      return (g.fallback || g.queryRenderedFeatures().length >= 1) && (t.fallback || t.queryRenderedFeatures().length >= 1);
    }, null, { timeout: 20000 });

    // 1. Geographic map (no tile-url): GeoBox citations + GeoJSON Polygon render via MapLibre in mercator
    const geoNoTiles = await page.evaluate(() => {
      const m = document.querySelector("#map-geo");
      const feats = m.queryRenderedFeatures();
      const zoomBefore = m._map ? m._map.getZoom() : 0;
      m.querySelector('button[aria-label="Zoom in"]').click();
      const zoomAfter = m._map ? m._map.getZoom() : 0;
      m.querySelector('button[aria-label="Fit shapes"]').click();
      const zoomFit = m._map ? m._map.getZoom() : 0;

      // Cancelable shape-select
      const seen = [];
      m.addEventListener("shape-select", (e) => seen.push(e.detail.key));
      m._emitShapeSelect(m._normalized[1]);
      const sel1 = m.selected;
      m.addEventListener("shape-select", (e) => e.preventDefault(), { once: true });
      m._emitShapeSelect(m._normalized[0]);
      const selAfterCancel = m.selected;

      return {
        projection: m.projection,
        hasTiles: m.hasAttribute("data-has-tiles"),
        fallback: m.fallback,
        hasCanvas: Boolean(m.querySelector("canvas")),
        renderedCount: feats.length,
        meta: m.querySelector(".tm-meta").textContent,
        zoomBefore,
        zoomAfter,
        zoomFit,
        sel1,
        selAfterCancel,
        seen,
        btnRadius: getComputedStyle(m.querySelector(".tm-btn")).borderRadius,
      };
    });

    assert.equal(geoNoTiles.projection, "mercator");
    assert.equal(geoNoTiles.hasTiles, false);
    assert.equal(geoNoTiles.fallback, false);
    assert.equal(geoNoTiles.hasCanvas, true);
    assert.ok(geoNoTiles.renderedCount >= 1);
    assert.match(geoNoTiles.meta, /EPSG:4326/);
    assert.ok(geoNoTiles.zoomAfter > geoNoTiles.zoomBefore);
    assert.equal(geoNoTiles.sel1, geoNoTiles.selAfterCancel);
    assert.equal(geoNoTiles.seen.length, 2);
    assert.equal(geoNoTiles.btnRadius, "0px");

    // 2. Geographic map with app-supplied tile-url: fetches local XYZ tiles via MapLibre
    const geoTiles = await page.evaluate(() => {
      const m = document.querySelector("#map-tiles");
      return {
        hasTiles: m.hasAttribute("data-has-tiles"),
        meta: m.querySelector(".tm-meta").textContent,
        renderedCount: m.queryRenderedFeatures().length,
      };
    });
    assert.equal(geoTiles.hasTiles, true);
    assert.match(geoTiles.meta, /Local test tiles/);
    assert.ok(geoTiles.renderedCount >= 1);

    // 3. Projected/planar bounds (EPSG:32618 meters): renders in planar SVG mode without fetching tiles
    const planar = await page.evaluate(() => {
      const m = document.querySelector("#map-planar");
      const paths = [...m.querySelectorAll(".tm-shape")];
      const seen = [];
      m.addEventListener("shape-select", (e) => seen.push(e.detail.key));
      paths[0].dispatchEvent(new MouseEvent("click", { bubbles: true }));
      return {
        projection: m.projection,
        hasTiles: m.hasAttribute("data-has-tiles"),
        shapeCount: paths.length,
        dLen: paths[0]?.getAttribute("d")?.length || 0,
        meta: m.querySelector(".tm-meta").textContent,
        selected: m.selected,
        seen,
      };
    });
    assert.equal(planar.projection, "planar");
    assert.equal(planar.hasTiles, false);
    assert.equal(planar.shapeCount, 1);
    assert.ok(planar.dLen > 10);
    assert.match(planar.meta, /EPSG:32618/);
    assert.equal(planar.seen.length, 1);

    // 4. Mixed CRS (EPSG:32618 + implicit lon/lat GeoJSON polygon): refuses to plot, shows error, recovers on single CRS
    const mixed = await page.evaluate(async () => {
      const m = document.querySelector("#map-mixed");
      const before = {
        projection: m.projection,
        state: m.dataset.state,
        errCode: m.dataset.error,
        msgHidden: m.querySelector(".tm-message").hidden,
        msgText: m.querySelector(".tm-message").textContent,
      };
      m.shapes = [m.shapes[1]];
      await new Promise((r) => setTimeout(r, 400));
      const after = {
        projection: m.projection,
        state: m.dataset.state || null,
        msgHidden: m.querySelector(".tm-message").hidden,
        hasCanvas: Boolean(m.querySelector("canvas")),
      };
      return { before, after };
    });
    assert.equal(mixed.before.projection, "mixed");
    assert.equal(mixed.before.state, "error");
    assert.equal(mixed.before.errCode, "mixed-crs");
    assert.equal(mixed.before.msgHidden, false);
    assert.match(mixed.before.msgText, /EPSG:4326/);
    assert.match(mixed.before.msgText, /EPSG:32618/);
    assert.equal(mixed.after.projection, "mercator");
    assert.equal(mixed.after.state, null);
    assert.equal(mixed.after.msgHidden, true);
    assert.equal(mixed.after.hasCanvas, true);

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


PAGE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <link rel="stylesheet" href="laceleaf-map.css">
  <style>
    laceleaf-map { width: 420px; --laceleaf-map-height: 240px; margin-bottom: 12px; }
  </style>
</head>
<body>
  <laceleaf-map id="map-geo"></laceleaf-map>
  <laceleaf-map id="map-tiles" tile-url="tiles/{z}/{x}/{y}.png" attribution="Local test tiles"></laceleaf-map>
  <laceleaf-map id="map-planar" tile-url="tiles/{z}/{x}/{y}.png"></laceleaf-map>
  <laceleaf-map id="map-mixed" tile-url="tiles/{z}/{x}/{y}.png"></laceleaf-map>
<script>const DATA = __DATA__;</script>
<script type="module">
import "./laceleaf-map.js";

const parcel = {
  type: "Feature",
  id: "parcel-7",
  properties: { label: "Parcel 7" },
  geometry: {
    type: "Polygon",
    coordinates: [[
      [-73.988, 40.712],
      [-73.972, 40.712],
      [-73.972, 40.725],
      [-73.988, 40.725],
      [-73.988, 40.712],
    ]],
  },
};

document.querySelector("#map-geo").shapes = [...DATA.geoTileCites, parcel];
document.querySelector("#map-tiles").shapes = [DATA.geoMetaCite, parcel];
document.querySelector("#map-planar").shapes = [DATA.planarMetaCite];
document.querySelector("#map-mixed").shapes = [DATA.planarMetaCite, parcel];

window.__ready = true;
</script>
</body>
</html>
"""


def _geo_cite(file: str, **location: float) -> dict[str, object]:
    """`Citation.to_dict()` for a plugin location with map bounds."""
    unit = f"files:{file}"
    ref = f"{unit}#k:geo_box:{location['west']}"
    return {"ref": ref, "unit_ref": unit, "found_in": file, "file": file, "kind": "geo_box", "location": location}


@needs_browser
def test_laceleaf_map_renders_geobox_citations_polygons_and_optional_tiles(tmp_path: Path) -> None:
    site = tmp_path / "site"
    ui.copy_assets(site)
    data = {
        "geoTileCites": [
            _geo_cite("nyc.tif", west=-73.99, east=-73.9644, south=40.71, north=40.73, epsg=4326),
            _geo_cite("nyc.tif", west=-73.9644, east=-73.96, south=40.71, north=40.73, epsg=4326),
        ],
        "geoMetaCite": _geo_cite("nyc.tif", west=-73.99, east=-73.96, south=40.71, north=40.73, epsg=4326),
        "planarMetaCite": _geo_cite("utm.tif", west=583000.0, east=584000.0, south=4507000.0, north=4508000.0, epsg=32618),
    }
    (site / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")

    tile_png = _tiny_png(210, 225, 240)
    seen_paths: list[str] = []

    class _TrackingHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            if self.path.startswith("/tiles/") and self.path.endswith(".png"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(tile_png)))
                self.end_headers()
                self.wfile.write(tile_png)
                return
            super().do_GET()

        def log_message(self, *args: object) -> None:
            pass

    handler = functools.partial(_TrackingHandler, directory=str(site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        script_path = tmp_path / "run.cjs"
        script_path.write_text(BROWSER_SCRIPT, encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(Path.home()),
            "PLAYWRIGHT": str(PLAYWRIGHT),
            "CHROME": str(CHROME),
            "URL": f"http://127.0.0.1:{server.server_address[1]}/index.html",
        }
        proc = subprocess.run([NODE, str(script_path)], capture_output=True, text=True, timeout=60, env=env, check=False)
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert proc.stdout.strip() == "ok"
    finally:
        server.shutdown()
        server.server_close()

    assert [p for p in seen_paths if p.startswith("/laceleaf/")] == []
    assert any(p.startswith("/tiles/") for p in seen_paths)
