"""Standalone (no laceleaf server) runtime checks for <laceleaf-page-viewer> and <laceleaf-player>."""
from __future__ import annotations

import base64
import functools
import http.server
import json
import math
import os
import shutil
import struct
import subprocess
import threading
import wave
from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf

NODE = "/usr/bin/node"
STATIC = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"

needs_browser = pytest.mark.skipif(
    not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()),
    reason="node, playwright-core, or chromium not available",
)


def _write_wav(path: Path, seconds: float = 2.0, rate: int = 8000) -> None:
    n = int(seconds * rate)
    samples = [int(16000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack(f"<{n}h", *samples))


BROWSER_SCRIPT = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);
const DATA = JSON.parse(require("node:fs").readFileSync(process.env.DATA, "utf8"));

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const page = await browser.newPage({ viewport: { width: 900, height: 700 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true);

    // 1. <laceleaf-page-viewer> with plain src + .citation (zero /laceleaf/* fetches)
    await page.waitForSelector('#img1[data-state="loaded"]');
    const img1 = await page.evaluate(() => {
      const el = document.querySelector("#img1");
      const img = el.querySelector(".laceleaf-page-image").getBoundingClientRect();
      const box = el.querySelector(".laceleaf-page-box").getBoundingClientRect();
      return {
        src: el.querySelector(".laceleaf-page-image").getAttribute("src"),
        caption: el.querySelector(".laceleaf-page-caption").textContent,
        img: { x: img.x, y: img.y, w: img.width, h: img.height },
        box: { x: box.x, y: box.y, w: box.width, h: box.height },
      };
    });
    const h = DATA.citation.highlights[0];
    assert.equal(img1.src, "page.png");
    assert.match(img1.caption, /Clark Dietz/);
    assert.ok(Math.abs(img1.box.x - (img1.img.x + h.x0 * img1.img.w)) < 2.0, JSON.stringify(img1));
    assert.ok(Math.abs(img1.box.y - (img1.img.y + h.y0 * img1.img.h)) < 2.0, JSON.stringify(img1));
    assert.ok(Math.abs(img1.box.w - (h.x1 - h.x0) * img1.img.w) < 2.0, JSON.stringify(img1));
    assert.ok(Math.abs(img1.box.h - (h.y1 - h.y0) * img1.img.h) < 2.0, JSON.stringify(img1));

    // 2. <laceleaf-page-viewer> with data: URI + .highlights
    await page.waitForSelector('#img2[data-state="loaded"]');
    const img2 = await page.evaluate(() => ({
      src: document.querySelector("#img2 .laceleaf-page-image").getAttribute("src").slice(0, 22),
      boxes: document.querySelectorAll("#img2 .laceleaf-page-box").length,
    }));
    assert.equal(img2.src, "data:image/png;base64,");
    assert.equal(img2.boxes, 1);

    // 3. <laceleaf-player> with plain clip.wav URL + inline .peaks array + .rows + playRange()
    await page.waitForFunction(() => document.querySelector("#p1").duration > 1.5);
    const p1 = await page.evaluate(() => {
      const p = document.querySelector("#p1");
      const seenEvents = [];
      p.addEventListener("range-change", (e) => seenEvents.push(e.detail.id));
      p.seek(1.2);
      const currentAfterSeek = p.current;
      p.playRange(0.2, 0.8);
      const currentAfterPlayRange = p.current;
      p.pause();
      const canvas = p.querySelector(".tp-wave");
      const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
      let nonZero = 0;
      for (let i = 3; i < pixels.length; i += 4) if (pixels[i] > 0) nonZero++;
      return {
        mediaSrc: p.media.getAttribute("src"),
        peaksState: p.dataset.peaks,
        current: currentAfterSeek,
        currentAfterPlayRange,
        pausedAfterPause: p.paused,
        seenEvents,
        bands: p.querySelectorAll(".tp-band").length,
        wavePixels: nonZero,
      };
    });
    assert.equal(p1.mediaSrc, "clip.wav");
    assert.equal(p1.peaksState, "ready");
    assert.equal(p1.current, "s2");
    assert.equal(p1.currentAfterPlayRange, "s1");
    assert.equal(p1.pausedAfterPause, true);
    assert.ok(p1.seenEvents.includes("s2") && p1.seenEvents.includes("s1"), JSON.stringify(p1.seenEvents));
    assert.equal(p1.bands, 2);
    assert.ok(p1.wavePixels > 0, `expected waveform pixels, got ${p1.wavePixels}`);

    // 4. <laceleaf-player> with peaks-src="peaks.json" and plain URL (no /laceleaf/peaks fetch)
    await page.waitForSelector('#p2[data-peaks="ready"]');
    const p2 = await page.evaluate(() => ({
      mediaSrc: document.querySelector("#p2").media.getAttribute("src"),
      peaksLen: document.querySelector("#p2").peaks.peaks.length,
    }));
    assert.equal(p2.mediaSrc, "clip.wav");
    assert.equal(p2.peaksLen, 8);

    // 5. <laceleaf-player> with plain URL and NO peaks stays cleanly in data-peaks="none"
    const p3 = await page.evaluate(() => document.querySelector("#p3").dataset.peaks);
    assert.equal(p3, "none");

    assert.deepEqual(errors, []);
    console.log("ok");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
"""

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><link rel="stylesheet" href="/laceleaf-ui.css"></head>
<body>
<laceleaf-page-viewer id="img1" style="width:420px"></laceleaf-page-viewer>
<laceleaf-page-viewer id="img2" style="width:200px"></laceleaf-page-viewer>
<laceleaf-player id="p1" audio src="clip.wav"></laceleaf-player>
<laceleaf-player id="p2" audio src="clip.wav" peaks-src="peaks.json"></laceleaf-player>
<laceleaf-player id="p3" audio src="clip.wav"></laceleaf-player>
<script>window.DATA = __DATA__;</script>
<script type="module">
import "./laceleaf-page-viewer.js";
import "./laceleaf-player.js";

const img1 = document.querySelector("#img1");
img1.src = "page.png";
img1.citation = DATA.citation;

const img2 = document.querySelector("#img2");
img2.src = DATA.dataUri;
img2.highlights = [{ x0: 0.1, y0: 0.2, x1: 0.5, y1: 0.3, label: "manual" }];

const p1 = document.querySelector("#p1");
p1.peaks = [0.2, 0.9, 0.4, 0.8, 0.3, 0.7, 0.5, 0.6];
p1.rows = [
  { id: "s1", t0: 0.0, t1: 1.0, label: "Opening" },
  { id: "s2", t0: 1.0, t1: 2.0, label: "Second" },
];

window.__ready = true;
</script>
</body></html>
"""


@needs_browser
def test_page_viewer_and_player_work_standalone_without_laceleaf_server(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pdf = make_pdf(src / "agenda.pdf", ["Page 1 cover", "Page 2 vendor Clark Dietz approved"])
    with laceleaf.open(tmp_path / "b.bucket", create=True) as b:
        b.add_files("files", [pdf], root=src)
        (f_ref,) = [r["unit_ref"] for r in b["files"].rows()]
        citation = b.cite(f_ref, "Clark Dietz", page=2, label="Vendor").to_dict()
        page_png = b.render_page(f_ref, page=2, dpi=96)
        png_bytes = page_png.read_bytes()

    site = tmp_path / "site"
    site.mkdir()
    for name in ("laceleaf-ui.css", "laceleaf-page-viewer.js", "laceleaf-player.js"):
        shutil.copyfile(STATIC / name, site / name)
    (site / "page.png").write_bytes(png_bytes)
    _write_wav(site / "clip.wav", seconds=2.0)
    (site / "peaks.json").write_text(json.dumps({"peaks": [0.1, 0.5, 0.9, 0.4, 0.6, 0.8, 0.3, 0.2], "duration": 2.0}))

    data = {
        "citation": citation,
        "dataUri": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
    }
    (site / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")

    seen_paths: list[str] = []

    class _TrackingHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            # Minimal byte-range support for /clip.wav (as S3, nginx, Flask, or FastAPI provide).
            if self.path == "/clip.wav":
                raw = (site / "clip.wav").read_bytes()
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, _, end_s = rng[6:].partition("-")
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else len(raw) - 1
                    chunk = raw[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(raw)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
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
        data_path = tmp_path / "data.json"
        data_path.write_text(json.dumps(data), encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(Path.home()),
            "PLAYWRIGHT": str(PLAYWRIGHT),
            "CHROME": str(CHROME),
            "URL": f"http://127.0.0.1:{server.server_address[1]}/index.html",
            "DATA": str(data_path),
        }
        proc = subprocess.run([NODE, str(script_path)], capture_output=True, text=True, timeout=60, env=env, check=False)
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert proc.stdout.strip() == "ok"
    finally:
        server.shutdown()
        server.server_close()

    # Zero requests to any /laceleaf/* server routes.
    laceleaf_hits = [p for p in seen_paths if p.startswith("/laceleaf/")]
    assert laceleaf_hits == [], f"standalone elements must not hit /laceleaf/* routes: {laceleaf_hits}"
    assert "/page.png" in seen_paths
    assert "/clip.wav" in seen_paths
    assert "/peaks.json" in seen_paths
