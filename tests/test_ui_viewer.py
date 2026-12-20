"""`<laceleaf-page-viewer>`: plain-Node import and a headless Chromium run on real
`Citation.to_dict()` output."""
from __future__ import annotations

import functools
import http.server
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf

NODE = "/usr/bin/node"
ASSETS = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"

needs_node = pytest.mark.skipif(not Path(NODE).exists(), reason="node not installed")


@needs_node
def test_node_esm_import_without_a_dom() -> None:
    viewer = (ASSETS / "laceleaf-page-viewer.js").as_uri()
    script = f"""
import assert from "node:assert/strict";
const v = await import({json.dumps(viewer)});
assert.equal(typeof v.LaceleafPageViewer, "function");
assert.deepEqual(v.boxStyle({{x0: 0.75, y0: 0.25, x1: 0.25, y1: 1.5}}),
  {{left: "25%", top: "25%", width: "50%", height: "75%"}});
assert.equal(v.boxStyle({{x0: "a"}}), null);
const viewerEl = new v.LaceleafPageViewer();
viewerEl.highlights = [{{x0: 0, y0: 0, x1: 1, y1: 1}}];
viewerEl.active = 0;
assert.equal(viewerEl.scrollToHighlight(0), false);
console.log("ok");
"""
    proc = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def _samples(tmp_path: Path, b: laceleaf.Bucket) -> dict:
    src = tmp_path / "src"
    src.mkdir()
    pdf = make_pdf(src / "agenda.pdf", ["Page 1 cover", "Page 2 vendor Clark Dietz approved"])
    b.add_files("files", [pdf], root=src)
    (f_ref,) = [r["unit_ref"] for r in b["files"].rows()]
    located = b.cite(f_ref, "Clark Dietz", page=2, label="Vendor")
    page_png = b.render_page(f_ref, page=2, dpi=72)
    shutil.copyfile(page_png, tmp_path / "site" / "page.png")

    loc = located.to_dict()
    assert loc["highlights"]
    return {"located": loc}


BROWSER_SCRIPT = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);
const S = JSON.parse(require("node:fs").readFileSync(process.env.SAMPLES, "utf8"));

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const page = await browser.newPage({ viewport: { width: 900, height: 700 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    const warnings = [];
    page.on("console", (m) => { if (m.type() === "warning") warnings.push(m.text()); });
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true);

    // viewer: boxes line up with normalized coords at two widths
    await page.waitForSelector("laceleaf-page-viewer[data-state=loaded]");
    for (const width of [600, 320]) {
      const m = await page.evaluate((w) => {
        const v = document.querySelector("#viewer");
        v.style.width = w + "px";
        const img = v.querySelector("img").getBoundingClientRect();
        const box = v.querySelector(".laceleaf-page-box").getBoundingClientRect();
        return { img: { x: img.x, y: img.y, w: img.width, h: img.height }, box: { x: box.x, y: box.y, w: box.width, h: box.height } };
      }, width);
      const h = S.located.highlights[0];
      assert.ok(Math.abs(m.img.w - width) < 1, `image width ${m.img.w} at ${width}`);
      assert.ok(Math.abs(m.box.x - (m.img.x + h.x0 * m.img.w)) < 1.5, `x at ${width}`);
      assert.ok(Math.abs(m.box.y - (m.img.y + h.y0 * m.img.h)) < 1.5, `y at ${width}`);
      assert.ok(Math.abs(m.box.w - (h.x1 - h.x0) * m.img.w) < 1.5, `w at ${width}`);
      assert.ok(Math.abs(m.box.h - (h.y1 - h.y0) * m.img.h) < 1.5, `h at ${width}`);
    }

    // click and keyboard select
    await page.click("#viewer .laceleaf-page-box[data-index='1']");
    let ev = await page.evaluate(() => window.__events.splice(0));
    assert.deepEqual(ev, [{ type: "laceleaf-highlight-select", index: 1, box: { x0: 0.5, y0: 0.5, x1: 0.7, y1: 0.6, label: "second" } }]);
    assert.ok(await page.$("#viewer .laceleaf-page-box[data-index='1'][data-active]"));
    await page.focus("#viewer .laceleaf-page-box[data-index='0']");
    await page.keyboard.press("Enter");
    ev = await page.evaluate(() => window.__events.splice(0));
    assert.deepEqual(ev.map((e) => [e.type, e.index]), [["laceleaf-highlight-select", 0]]);
    assert.equal(await page.$eval("#viewer .laceleaf-page-box[data-index='0']", (el) => el.getAttribute("aria-pressed")), "true");
    assert.equal(await page.evaluate(() => document.querySelector("#viewer").scrollToHighlight(0)), true);

    // highlights: a non-array warns once and clears; null clears quietly
    await page.evaluate(() => {
      const v = document.querySelector("#bare");
      v.highlights = undefined;
      v.highlights = { x0: 0 };
      v.highlights = null;
    });
    assert.equal(warnings.filter((w) => w.includes("highlights must be an array")).length, 1, JSON.stringify(warnings));
    assert.deepEqual(await page.$eval("#bare", (el) => el.highlights), []);

    // a new src clears the old page's boxes and active box before the new image loads
    const cleared = await page.evaluate(() => {
      const v = document.querySelector("#viewer");
      const before = v.querySelectorAll(".laceleaf-page-box").length;
      v.src = "page.png?next";
      return { before, after: v.querySelectorAll(".laceleaf-page-box").length, highlights: v.highlights, active: v.active };
    });
    assert.deepEqual(cleared, { before: 2, after: 0, highlights: [], active: null });
    await page.waitForSelector("#viewer[data-state=loaded]");

    // a scroll asked for before the image loads lands on the box once it has
    const scroll = await page.evaluate(async () => {
      const v = document.querySelector("#scrolled");
      v.src = "page.png?scroll";
      v.highlights = [{ x0: 0.1, y0: 0.9, x1: 0.5, y1: 0.95 }];
      const asked = v.scrollToHighlight(0, { behavior: "instant" });
      const state = v.dataset.state;
      await new Promise((r) => v.querySelector("img").complete && v.dataset.state === "loaded"
        ? r() : v.querySelector("img").addEventListener("load", r, { once: true }));
      for (let i = 0; i < 3; i++) await new Promise((r) => requestAnimationFrame(r));
      const port = document.querySelector("#scroller").getBoundingClientRect();
      const box = v.querySelector(".laceleaf-page-box").getBoundingClientRect();
      return { asked, state, inView: box.top >= port.top && box.bottom <= port.bottom, top: box.top, port: [port.top, port.bottom] };
    });
    assert.equal(scroll.state, "loading");
    assert.equal(scroll.asked, true);
    assert.ok(scroll.inView, JSON.stringify(scroll));

    // no-highlight and failed-image states
    assert.equal(await page.$eval("#bare", (el) => el.hasAttribute("data-no-highlights")), true);
    await page.waitForSelector("#broken[data-state=error]");
    assert.ok(await page.evaluate(() => window.__pageErrors.some((s) => s.endsWith("missing.png"))));
    assert.match(await page.$eval("#broken .laceleaf-page-message", (el) => el.textContent), /could not be loaded/);

    // retry: the same src loads once the image exists, by reload() and by setting src again
    require("node:fs").copyFileSync(process.env.SITE + "/page.png", process.env.SITE + "/missing.png");
    await page.evaluate(() => document.querySelector("#broken").reload());
    await page.waitForSelector("#broken[data-state=loaded]");
    assert.equal(await page.$eval("#broken", (el) => el.querySelectorAll(".laceleaf-page-box").length), 2);
    await page.waitForSelector("#broken2[data-state=error]");
    require("node:fs").copyFileSync(process.env.SITE + "/page.png", process.env.SITE + "/missing2.png");
    await page.evaluate(() => { const v = document.querySelector("#broken2"); v.src = v.src; });
    await page.waitForSelector("#broken2[data-state=loaded]");

    // properties set before the element was defined are picked up on upgrade
    await page.waitForSelector("#early-viewer[data-state=loaded]");
    const early = await page.evaluate(() => ({
      src: document.querySelector("#early-viewer").getAttribute("src"),
      boxes: document.querySelectorAll("#early-viewer .laceleaf-page-box").length,
      active: document.querySelector("#early-viewer .laceleaf-page-box[data-active]")?.dataset.index,
    }));
    assert.deepEqual(early, { src: "page.png", boxes: 1, active: "0" });

    assert.deepEqual(errors, []);
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT, fullPage: true });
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
<html><head><meta charset="utf-8"><link rel="stylesheet" href="laceleaf-ui.css"></head>
<body>
<laceleaf-page-viewer id="viewer" src="page.png"></laceleaf-page-viewer>
<laceleaf-page-viewer id="bare" src="page.png" style="width:200px"></laceleaf-page-viewer>
<laceleaf-page-viewer id="broken" src="missing.png" style="width:200px"></laceleaf-page-viewer>
<laceleaf-page-viewer id="broken2" src="missing2.png" style="width:200px"></laceleaf-page-viewer>
<div id="scroller" style="width:620px;height:300px;overflow:auto"><laceleaf-page-viewer id="scrolled" style="width:600px"></laceleaf-page-viewer></div>
<laceleaf-page-viewer id="early-viewer" style="width:200px"></laceleaf-page-viewer>
<script>
window.SAMPLES = __SAMPLES__;
window.__events = [];
window.__pageErrors = [];
document.addEventListener("laceleaf-highlight-select", (e) =>
  window.__events.push({ type: e.type, index: e.detail.index, box: e.detail.box }));
document.addEventListener("laceleaf-page-error", (e) => window.__pageErrors.push(e.detail.src));
// set before the element is defined: the module script below has not run yet
const early = document.querySelector("#early-viewer");
early.src = "page.png";
early.highlights = [SAMPLES.located.highlights[0]];
early.active = 0;
</script>
<script type="module">
import "./laceleaf-page-viewer.js";
const viewer = document.querySelector("#viewer");
SAMPLES.extraBoxes = [SAMPLES.located.highlights[0], { x0: 0.5, y0: 0.5, x1: 0.7, y1: 0.6, label: "second" }];
viewer.highlights = SAMPLES.extraBoxes;
document.querySelector("#broken").highlights = SAMPLES.extraBoxes;
window.__ready = true;
</script>
</body></html>
"""


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def site(tmp_path: Path, b: laceleaf.Bucket):
    root = tmp_path / "site"
    root.mkdir()
    for name in ("laceleaf-page-viewer.js", "laceleaf-ui.css"):
        shutil.copyfile(ASSETS / name, root / name)
    samples = _samples(tmp_path, b)
    (root / "index.html").write_text(PAGE.replace("__SAMPLES__", json.dumps(samples).replace("</", "<\\/")), encoding="utf-8")
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/index.html", samples
    server.shutdown()
    server.server_close()


@needs_node
@pytest.mark.skipif(not (PLAYWRIGHT.exists() and CHROME.exists()), reason="playwright-core or chromium not available")
def test_components_in_headless_chromium(site, tmp_path: Path) -> None:
    url, samples = site
    script_path = tmp_path / "run.cjs"
    script_path.write_text(BROWSER_SCRIPT, encoding="utf-8")
    samples_path = tmp_path / "samples.json"
    samples_path.write_text(json.dumps(samples), encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "PLAYWRIGHT": str(PLAYWRIGHT), "CHROME": str(CHROME),
        "URL": url, "SAMPLES": str(samples_path), "SITE": str(tmp_path / "site"), "SHOT": os.environ.get("LACELEAF_UI_SHOT", ""),
    }
    proc = subprocess.run([NODE, str(script_path)], capture_output=True, text=True, timeout=60, env=env, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "ok"
