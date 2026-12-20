"""`viewer.show(thing)`: one call from a citation, a ref, or a search hit to the page image with its boxes, in headless
Chromium against laceleaf's own routes."""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import threading
from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf
import laceleaf_tools
from laceleaf import ui

NODE = "/usr/bin/node"
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"

PAGE = """<!doctype html><html><body>
<laceleaf-page-viewer id="viewer" style="width:400px"></laceleaf-page-viewer>
<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script></body></html>"""

SCRIPT = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);
const S = JSON.parse(process.env.SAMPLES);
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const page = await browser.newPage();
    const errors = [], warnings = [], images = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "warning") warnings.push(m.text()); });
    const citations = [];
    page.on("request", (r) => { if (r.url().includes("/laceleaf/page/")) images.push(r.url()); });
    page.on("request", (r) => { if (r.url().includes("/laceleaf/citation")) citations.push(r.url()); });
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true);
    // every time the viewer starts loading an image, whether or not the browser goes to the network for it
    await page.evaluate(() => {
      window.__loads = 0;
      new MutationObserver(() => {
        if (document.querySelector("#viewer").dataset.state === "loading") window.__loads += 1;
      }).observe(document.querySelector("#viewer"), { attributes: true, attributeFilter: ["data-state"], attributeOldValue: true });
    });
    const loads = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => r(window.__loads))));
    const show = (thing) => page.evaluate(async (t) => {
      const v = document.querySelector("#viewer");
      const ok = await v.show(t);
      return { ok, src: v.src, boxes: v.highlights, active: v.active };
    }, thing);
    const loaded = () => page.waitForSelector("#viewer[data-state=loaded]");

    // a citation as a component event hands it over: only its ref
    let r = await show({ ref: S.vendor.ref });
    await loaded();
    assert.equal(r.ok, true);
    assert.match(r.src, /^\/laceleaf\/page\/.+\?page=2&dpi=150$/);
    assert.deepEqual(r.boxes, S.vendor.highlights);
    assert.equal(r.active, 0);
    assert.equal(images.length, 1);
    const img = await page.$eval("#viewer img", (el) => el.src);

    // another citation on the same page: the boxes change, the image is not fetched again
    r = await show(S.approved.ref);
    assert.deepEqual(r.boxes, S.approved.highlights);
    assert.notDeepEqual(S.approved.highlights, S.vendor.highlights);
    assert.equal(await page.$eval("#viewer img", (el) => el.src), img);
    assert.equal(await page.$eval("#viewer", (el) => el.dataset.state), "loaded");
    assert.equal(images.length, 1, JSON.stringify(images));
    assert.equal(await loads(), 1);

    // a citation's full JSON needs no request at all; a search hit keeps its own boxes
    r = await show(S.vendor);
    assert.deepEqual(r.boxes, S.vendor.highlights);
    r = await show(S.hit);
    assert.deepEqual(r.boxes, S.hit.highlights);
    assert.equal(images.length, 1, JSON.stringify(images));
    assert.equal(await loads(), 1);

    // a citation on another page loads that page
    r = await show({ ref: S.cover.ref });
    await loaded();
    assert.match(r.src, /\?page=1&dpi=150$/);
    assert.equal(images.length, 2);
    assert.equal(await loads(), 2);

    // a hit as to_records() hands it over: `cite` is a list of citations, not refs
    const before = citations.length;
    r = await show(S.record);
    await loaded();
    assert.equal(r.ok, true);
    assert.match(r.src, /\?page=2&dpi=150$/);
    assert.deepEqual(r.boxes, S.record.highlights);
    assert.equal(citations.length, before, "a hit that carries its citation asks for nothing");

    // a citation without boxes (to_dict() and to_records() leave them out unless asked) gets them from the route
    for (const thing of [S.plain, { citation: S.plain }, S.plain_record]) {
      await show(S.cover); await loaded();
      const n = citations.length;
      r = await show(thing);
      await loaded();
      assert.deepEqual([r.ok, r.boxes], [true, S.vendor.highlights], JSON.stringify(thing).slice(0, 80));
      assert.equal(citations.length, n + 1);
    }
    // a wrapped citation that carries its boxes uses them and asks for nothing
    await show(S.cover); await loaded();
    const kept = citations.length;
    r = await show({ citation: S.vendor });
    assert.deepEqual([r.ok, r.boxes, citations.length], [true, S.vendor.highlights, kept]);

    // a trimmed search hit without cite/surface still resolves via unit_ref + page with no citation fetch
    await show(S.cover); await loaded();
    const trimmedBefore = citations.length;
    r = await show(S.trimmed_hit);
    await loaded();
    assert.equal(r.ok, true);
    assert.match(r.src, /\?page=2&dpi=150$/);
    assert.deepEqual(r.boxes, S.trimmed_hit.highlights);
    assert.equal(citations.length, trimmedBefore);

    await page.$eval("#viewer", (v) => { v.zoom = 2; });
    await loaded();
    assert.match(await page.$eval("#viewer img", (img) => img.src), /dpi=300/);
    assert.equal(await page.$eval("#viewer .laceleaf-page-frame", (el) => el.style.width), "200%");
    await page.$eval("#viewer", (v) => { v.zoom = 1; });
    await loaded();
    assert.match(await page.$eval("#viewer img", (img) => img.src), /dpi=150/);

    // what cannot be shown clears the viewer instead of leaving the last citation's page up
    const back = async () => { assert.equal((await show(S.vendor)).ok, true); await loaded(); };
    for (const [thing, warning] of [
      [{ nope: 1 }, "pass a citation"], [null, "pass a citation"], [123, "pass a citation"],
      ["cite:not-a-real-ref", "no page image"], [S.gone, "no page image"],
    ]) {
      await back();
      const n = warnings.length, asked = citations.length;
      r = await show(thing);
      assert.deepEqual([r.ok, r.src, r.boxes], [false, null, []], JSON.stringify(thing));
      assert.equal(await page.$eval("#viewer", (el) => el.querySelectorAll(".laceleaf-page-box").length), 0);
      assert.ok(warnings.slice(n).some((w) => w.includes(warning)), JSON.stringify(warnings.slice(n)));
      if (thing === S.gone) assert.equal(citations.length, asked, "a citation that says it has no page asks for nothing");
    }

    // `silent: true` clears the same way without a warning, for a caller that expects an empty list
    for (const thing of [[], [S.gone], { nope: 1 }, S.gone]) {
      await back();
      const n = warnings.length;
      const quiet = await page.evaluate(async (t) => {
        const v = document.querySelector("#viewer");
        return { ok: await v.show(t, { silent: true }), src: v.src };
      }, thing);
      assert.deepEqual(quiet, { ok: false, src: null }, JSON.stringify(thing));
      assert.deepEqual(warnings.slice(n), [], JSON.stringify(thing));
    }
    await back();
    const n0 = warnings.length;
    assert.equal(await page.evaluate(() => document.querySelector("#viewer").show([])), false);
    assert.ok(warnings.slice(n0).some((w) => w.includes("pass a citation")), "an empty list still warns by default");

    // the page setting src itself beats a show() still waiting on its request
    await back();
    await page.route("**/laceleaf/citation?*", async (route) => { await new Promise((res) => setTimeout(res, 300)); route.continue(); });
    const raced = await page.evaluate(async (ref) => {
      const v = document.querySelector("#viewer");
      const pending = v.show(ref);
      v.src = "/manual.png";
      const first = { ok: await pending, src: v.src };
      v.src = null;
      const second = v.show(ref);
      v.src = null;                       // no attribute change, still the page's choice
      return [first, { ok: await second, src: v.src }];
    }, S.cover.ref);
    assert.deepEqual(raced, [{ ok: false, src: "/manual.png" }, { ok: false, src: null }]);
    await page.unroute("**/laceleaf/citation?*");

    // arrays of citations/refs (such as a SQL row's `cite` column):
    // 1. same-page refs merge highlights into one group and keep the sources bar hidden
    r = await show([S.vendor.ref, S.approved.ref, S.vendor.ref]);
    await loaded();
    assert.equal(r.ok, true);
    assert.match(r.src, /\?page=2&dpi=150$/);
    assert.equal(r.boxes.length, S.vendor.highlights.length + S.approved.highlights.length);
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources", (el) => el.hidden), true);

    // 2. multi-page refs group by (unit_ref, page) in input order with prev/next "1 of 2 sources"
    r = await show([S.cover.ref, S.vendor.ref, S.approved.ref]);
    await loaded();
    assert.equal(r.ok, true);
    assert.match(r.src, /\?page=1&dpi=150$/);
    assert.deepEqual(r.boxes, S.cover.highlights);
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources", (el) => el.hidden), false);
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources-label", (el) => el.textContent), "1 of 2 sources");
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources-prev", (el) => el.disabled), true);
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources-next", (el) => el.disabled), false);
    await page.click("#viewer .laceleaf-page-sources-next");
    await loaded();
    assert.match(await page.$eval("#viewer", (v) => v.src), /\?page=2&dpi=150$/);
    assert.equal(await page.$eval("#viewer", (v) => v.highlights.length), S.vendor.highlights.length + S.approved.highlights.length);
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources-label", (el) => el.textContent), "2 of 2 sources");
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources-prev", (el) => el.disabled), false);
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources-next", (el) => el.disabled), true);
    await page.click("#viewer .laceleaf-page-sources-prev");
    await loaded();
    assert.match(await page.$eval("#viewer", (v) => v.src), /\?page=1&dpi=150$/);

    // 3. empty array clears viewer and hides the sources bar
    r = await show([]);
    assert.deepEqual([r.ok, r.src, r.boxes], [false, null, []]);
    assert.equal(await page.$eval("#viewer .laceleaf-page-sources", (el) => el.hidden), true);

    // 4. slow first array click raced by a faster second row click: the second row wins
    let slowCount = 0;
    await page.route("**/laceleaf/citation?*", async (route) => {
      if (route.request().url().includes(encodeURIComponent(S.cover.ref)) && slowCount++ === 0) {
        await new Promise((res) => setTimeout(res, 350));
      }
      route.continue();
    });
    const arrayRace = await page.evaluate(async ([slowArr, fastArr]) => {
      const v = document.querySelector("#viewer");
      const firstP = v.show(slowArr);
      const secondP = v.show(fastArr);
      const secondOk = await secondP;
      const firstOk = await firstP;
      return {
        firstOk,
        secondOk,
        src: v.src,
        boxes: v.highlights.length,
        sourcesHidden: v.querySelector(".laceleaf-page-sources").hidden,
      };
    }, [[S.cover.ref, S.vendor.ref], [S.approved.ref]]);
    await page.unroute("**/laceleaf/citation?*");
    assert.equal(arrayRace.firstOk, false);
    assert.equal(arrayRace.secondOk, true);
    assert.match(arrayRace.src, /\?page=2&dpi=150$/);
    assert.equal(arrayRace.boxes, S.approved.highlights.length);
    assert.equal(arrayRace.sourcesHidden, true);

    // a page that failed to load is tried again by the next show() of the same page
    await page.route("**/laceleaf/page/**", (route) => route.abort());
    await show({ ref: S.cover.ref });
    await page.waitForSelector("#viewer[data-state=error]");
    await page.unroute("**/laceleaf/page/**");
    assert.equal((await show({ ref: S.cover.ref })).ok, true);
    await loaded();

    // a custom route prefix is used for both the citation and the page
    await page.evaluate(() => document.querySelector("#viewer").setAttribute("prefix", "/custom/"));
    const asked = [];
    await page.route("**/custom/**", (route) => { asked.push(new URL(route.request().url()).pathname); route.abort(); });
    await show({ ref: S.vendor.ref });
    await show(S.vendor);
    await page.waitForSelector("#viewer[data-state=error]");
    assert.deepEqual(asked.map((a) => a.split("/").slice(0, 3).join("/")), ["/custom/citation", "/custom/page"]);
    assert.deepEqual(errors, []);
    console.log("ok");
  } finally {
    await browser.close();
  }
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.skipif(not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()), reason="needs node + chromium")
def test_show_goes_from_citation_ref_or_hit_to_page_and_boxes(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    make_pdf(src / "agenda.pdf", ["Page 1 cover", "Page 2 vendor Clark Dietz approved"])
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    b.sync_folder("files", src)
    laceleaf_tools.read_pages(b, "files")
    (hit,) = b["page_text"].search("Clark", highlights=True).rows()
    (cover_hit,) = b["page_text"].search("cover", highlights=True).rows()
    samples = {
        "vendor": b.cite(hit["unit_ref"], quote="Clark Dietz").to_dict(),
        "approved": b.cite(hit["unit_ref"], quote="approved").to_dict(),
        "cover": b.cite(cover_hit["unit_ref"], quote="cover").to_dict(),
        "hit": {k: hit[k] for k in ("file", "page", "unit_ref", "cite", "highlights")},
        "trimmed_hit": {k: hit[k] for k in ("file", "page", "unit_ref", "highlights")},
        "record": b["page_text"].search("Clark", highlights=True).to_records()[0],
        "plain": b.cite(hit["unit_ref"], quote="Clark Dietz").to_dict(highlights=False),
    }
    b.add_table("awards", [{"id": 1, "vendor": b.cite(hit["unit_ref"], quote="Clark Dietz")}], key="id",
                types={"vendor": laceleaf.Citation})
    samples["plain_record"] = {"cite": [b["awards"].to_records()[0]["vendor"]]}
    assert samples["plain"]["surface"] and "highlights" not in samples["plain"]
    assert samples["plain_record"]["cite"][0]["surface"] and not samples["plain_record"]["cite"][0].get("highlights")
    assert isinstance(samples["record"]["cite"][0], dict)      # to_records() carries citations, rows() carries refs
    samples["gone"] = {**samples["vendor"], "status": "gone", "surface": None, "highlights": None}
    assert samples["vendor"]["highlights"] and samples["hit"]["highlights"]

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if ui.handle_http(self, b):
                return
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)   # one thread: the bucket handle is not shared
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = {"PLAYWRIGHT": str(PLAYWRIGHT), "CHROME": str(CHROME), "SAMPLES": json.dumps(samples, default=str),
               "URL": f"http://127.0.0.1:{server.server_port}/", "PATH": "/usr/bin:/bin"}
        proc = subprocess.run([NODE, "-e", SCRIPT], capture_output=True, text=True, check=False, env=env, timeout=120)
    finally:
        server.shutdown()
        server.server_close()
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip() == "ok"
