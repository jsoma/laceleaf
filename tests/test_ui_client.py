"""Browser tests for `laceleaf-client.js`: the same `connect()` calls against a live bucket and a published edition."""
from __future__ import annotations

import contextlib
import functools
import http.server
import json
import os
import subprocess
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf
import laceleaf_tools
from laceleaf import ui

NODE = os.environ.get("NODE_BIN", "/usr/bin/node")
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path(
    os.environ.get(
        "PW_CHROMIUM_BIN",
        str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"),
    )
)
PDFJS = Path(os.environ.get("PDFJS_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "pdfjs-dist"))
DUCKDB_CDN = "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.32.0/+esm"

needs_browser = pytest.mark.skipif(
    not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()),
    reason="node, playwright-core, or chromium not available",
)

RUNNER = r"""
const { chromium } = require(process.env.PLAYWRIGHT);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__result !== undefined, null, { timeout: 90000 });
    const result = await page.evaluate(() => window.__result);
    console.log(JSON.stringify({ result, errors }));
  } finally {
    await browser.close();
  }
})().catch((err) => { console.error(err); process.exit(1); });
"""

LIVE_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"></head>
<body>
<laceleaf-citation id="cite"></laceleaf-citation>
<laceleaf-map id="map" table="places" label="name" style="width:400px;--laceleaf-map-height:240px"></laceleaf-map>
<script type="module">
import { connect } from "/laceleaf/ui/laceleaf-client.js";
import "/laceleaf/ui/laceleaf-citation.js";
import "/laceleaf/ui/laceleaf-map.js";
const CITE = __CITE__;
const out = {};
const step = async (name, fn) => { try { out[name] = await fn(); } catch (e) { out[name] = { error: String(e.message || e) }; } };
const waitFor = (test, ms = 15000) => new Promise((resolve, reject) => {
  const t0 = Date.now();
  const tick = () => test() ? resolve(true) : Date.now() - t0 > ms ? reject(new Error("timed out")) : setTimeout(tick, 50);
  tick();
});
const imgSize = (src) => new Promise((resolve) => {
  const img = new Image();
  img.onload = () => resolve(img.naturalWidth);
  img.onerror = () => resolve(0);
  img.src = src;
});
const client = await connect("/laceleaf");
out.kind = client.kind;
await step("query", () => client.query('SELECT id, name FROM "items" WHERE id >= ? ORDER BY id', [1]));
await step("view", () => client.query('SELECT * FROM "names"'));
await step("truncated", () => client.query('SELECT id FROM "items" ORDER BY id', null, { limit: 1 }));
await step("project", () => client.query('SELECT count(*) AS n FROM sub.proj_words'));
await step("save", () => client.save("items", [{ id: 3, name: "gamma" }], { key: "id" }));
await step("review", async () => {
  const target = (await client.query('SELECT unit_ref FROM "found" LIMIT 1')).rows[0][0];
  const res = await client.review("found", target, "correct", {
    aspect: "vendor",
    note: "verified on page 1",
    reviewer: "alice",
  });
  const recorded = await client.query(
    'SELECT verdict, aspect, note, reviewer, match FROM "found_reviews" WHERE review_id = ?',
    [res.review_id],
  );
  return { ...res, recorded };
});
await step("saveReviewsForbidden", async () => {
  try {
    await client.save("reviews", [{ review_id: 99, verdict: "correct" }], { key: "review_id" });
    return { resolved: true };
  } catch (e) {
    return { status: e.status ?? null, code: e.code ?? null, message: String(e.message) };
  }
});
await step("saveLarge", () => client.save("items", [{ id: 4, name: "\u00e9".repeat(600000) }], { key: "id" }));
await step("reviewLarge", async () => {
  const target = (await client.query('SELECT unit_ref FROM "found" LIMIT 1')).rows[0][0];
  return client.review("found", target, "correct", { note: "\u00e9".repeat(600000) });
});
await step("watch", async () => {
  let fired = null;
  const stop = client.watch((rev) => { fired = rev; });
  await new Promise((r) => setTimeout(r, 400));
  await fetch("/__write");
  await waitFor(() => fired !== null, 10000);
  stop();
  return { fired };
});
await step("decimals", () => client.query(
  "SELECT 123.45::DECIMAL(10,2) AS a, -0.07::DECIMAL(10,2) AS b, 12.30::DECIMAL(10,2) AS c, 'nan'::DOUBLE AS d, '\\x01'::BLOB AS e"));
await step("nested", () => client.query('SELECT count(*) AS n FROM "alice__housing"."words"'));
await step("nestedDecimals", () => client.query(
  "SELECT struct_pack(amount := 123.45::DECIMAL(10,2)) AS invoice, [-0.07::DECIMAL(10,2)] AS adjustments, "
  + "0.00000001::DECIMAL(10,8) AS tiny, 0::DECIMAL(10,8) AS zero, MAP {'a': 1.50::DECIMAL(5,2)} AS m, "
  + "123456789012345678901234.56::DECIMAL(30,2) AS big, DATE '2024-05-01' AS d, TIMESTAMP '2024-05-01 12:30:00.25' AS ts, "
  + "TIMESTAMPTZ '2024-05-01 12:30:00+00' AS tz, struct_pack(d := DATE '2024-05-01', ts := TIMESTAMP '2024-05-01 12:30:00') AS when_"));
await step("citationError", async () => {
  try { await client.citation(""); return { resolved: true }; }
  catch (e) { return { code: e.code ?? null, message: String(e.message) }; }
});
await step("citation", () => client.citation(CITE));
await step("parallel", async () => {
  const results = await Promise.all([0, 1, 2, 3, 4].map((i) =>
    client.query(`SELECT ${i} AS k, range AS n FROM range(20000)`, null, { limit: 2 })));
  return results.map((r) => r.rows);
});
await step("parallelCitations", async () =>
  (await Promise.all([CITE, CITE, CITE].map((ref) => client.citation(ref)))).map((c) => c.status));
await step("afterFailure", async () => {
  let failed = null;
  try { await client.query("SELECT * FROM no_such_table"); } catch (e) { failed = String(e.message || e).slice(0, 40); }
  const next = await client.query("SELECT 7 AS n");
  return { failed: failed !== null, rows: next.rows };
});
await step("pageReuse", async () => {
  const a = await client.pageImage("_files__docs:1.0", 1, { dpi: 72 });
  const b = await client.pageImage("_files__docs:1.0", 1, { dpi: 72 });
  return a === b;
});
await step("pageImage", async () => {
  const src = await client.pageImage("_files__docs:1.0", 1, { dpi: 72 });
  return { src, width: await imgSize(src) };
});
await step("fileUrl", async () => {
  const url = await client.fileUrl("_files__docs:1.0");
  const res = await fetch(url);
  return { url, status: res.status, type: res.headers.get("content-type") };
});
await step("text", () => client.text({ relation: "items", column: "name", unitRef: "items:1.0", start: 1 }));
await step("element", async () => {
  const el = document.querySelector("#cite");
  el.client = client;
  el.ref = CITE;
  await waitFor(() => el.querySelector(".tc-page img")?.naturalWidth > 0);
  return { status: el.querySelector(".tc-item").dataset.status, src: el.querySelector(".tc-page img").src };
});
await step("map", async () => {
  const el = document.querySelector("#map");
  const meta = new Promise((r) => el.addEventListener("map-meta", (e) => r(e.detail), { once: true }));
  el.client = client;
  el.reload();
  const detail = await meta;
  return { mapped: detail.mapped_rows, unique: detail.unique_locations, labels: detail.top_locations.map((l) => l.label).sort() };
});
window.__result = out;
</script></body></html>
"""

PUBLISHED_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"></head>
<body>
<laceleaf-citation id="cite"></laceleaf-citation>
<laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>
<laceleaf-text-view id="tv"></laceleaf-text-view>
<script type="module">
import { connect } from "./assets/laceleaf-client.js";
import "./assets/laceleaf-citation.js";
import "./assets/laceleaf-page-viewer.js";
import "./assets/laceleaf-text-view.js";
const CITE = __CITE__;
const out = {};
const step = async (name, fn) => { try { out[name] = await fn(); } catch (e) { out[name] = { error: String(e.message || e) }; } };
const imgSize = (src) => new Promise((resolve) => {
  const img = new Image();
  img.onload = () => resolve(img.naturalWidth);
  img.onerror = () => resolve(0);
  img.src = src;
});
const client = await connect("./pub/", { pdfjs: new URL("./pdfjs/build/pdf.mjs", location.href).href });
const tiny = await connect("./pub/", { pdfjs: new URL("./pdfjs/build/pdf.mjs", location.href).href, renderedPages: 1 });
out.kind = client.kind;
await step("query", () => client.query('SELECT id, name FROM "items" WHERE id >= ? ORDER BY id', [1]));
await step("view", () => client.query('SELECT * FROM "names"'));
await step("found", () => client.query('SELECT file, page, vendor FROM "found"'));
await step("project", () => client.query('SELECT count(*) AS n FROM "sub"."proj_words"'));
await step("status", () => client.query('SELECT count(*) AS n FROM "found_status"'));
await step("truncated", () => client.query('SELECT id FROM "items" ORDER BY id', null, { limit: 1 }));
await step("decimals", () => client.query(
  "SELECT 123.45::DECIMAL(10,2) AS a, -0.07::DECIMAL(10,2) AS b, 12.30::DECIMAL(10,2) AS c, 'nan'::DOUBLE AS d, '\\x01'::BLOB AS e"));
await step("nested", () => client.query('SELECT count(*) AS n FROM "alice__housing"."words"'));
await step("nestedDecimals", () => client.query(
  "SELECT struct_pack(amount := 123.45::DECIMAL(10,2)) AS invoice, [-0.07::DECIMAL(10,2)] AS adjustments, "
  + "0.00000001::DECIMAL(10,8) AS tiny, 0::DECIMAL(10,8) AS zero, MAP {'a': 1.50::DECIMAL(5,2)} AS m, "
  + "123456789012345678901234.56::DECIMAL(30,2) AS big, DATE '2024-05-01' AS d, TIMESTAMP '2024-05-01 12:30:00.25' AS ts, "
  + "TIMESTAMPTZ '2024-05-01 12:30:00+00' AS tz, struct_pack(d := DATE '2024-05-01', ts := TIMESTAMP '2024-05-01 12:30:00') AS when_"));
await step("derivedPage", async () => {
  const derived = (await client.query('SELECT CAST(spot AS VARCHAR) FROM "spots"')).rows[0][0];
  const [viaCite, page2, page1] = await Promise.all([
    client.pageImage(derived, null, { dpi: 36 }),
    client.pageImage("_files__minutes:1.0", 2, { dpi: 36 }),
    client.pageImage("_files__minutes:1.0", 1, { dpi: 36 }),
  ]);
  return { derived, samePage2: viaCite === page2, notPage1: viaCite !== page1 };
});
await step("shorthand", async () => ({
  file: (await client.fileUrl("docs:1.0")) === (await client.fileUrl("_files__docs:1.0")),
  page: (await imgSize(await client.pageImage("docs:1p1.0", null, { dpi: 36 }))) > 0,
}));
await step("sixPdfs", async () => {
  const refs = (await client.query('SELECT unit_ref FROM "many" ORDER BY unit_ref')).rows.map((r) => r[0]);
  const widths = await Promise.all(refs.map(async (ref) => imgSize(await client.pageImage(ref, 1, { dpi: 36 }))));
  return { n: refs.length, ok: widths.every((w) => w > 0) };
});
await step("citation", () => client.citation(CITE));
await step("parallel", async () => {
  const results = await Promise.all([0, 1, 2, 3, 4].map((i) =>
    client.query(`SELECT ${i} AS k, range AS n FROM range(20000)`, null, { limit: 2 })));
  return results.map((r) => r.rows);
});
await step("parallelCitations", async () =>
  (await Promise.all([CITE, CITE, CITE].map((ref) => client.citation(ref)))).map((c) => c.status));
await step("afterFailure", async () => {
  let failed = null;
  try { await client.query("SELECT * FROM no_such_table"); } catch (e) { failed = String(e.message || e).slice(0, 40); }
  const next = await client.query("SELECT 7 AS n");
  return { failed: failed !== null, rows: next.rows };
});
await step("evictedRenders", async () =>
  Promise.all([72, 75].map(async (dpi) => imgSize(await tiny.pageImage("_files__docs:1.0", 1, { dpi })))));
await step("manyRenders", async () =>
  Promise.all(Array.from({ length: 25 }, async (_, i) => imgSize(await client.pageImage("_files__docs:1.0", 1, { dpi: 36 + i })))));
await step("pageReuse", async () => {
  const a = await client.pageImage("_files__docs:1.0", 1, { dpi: 72 });
  const b = await client.pageImage("_files__docs:1.0", 1, { dpi: 72 });
  return a === b;
});
await step("pageImage", async () => {
  const src = await client.pageImage("_files__docs:1.0", 1, { dpi: 72 });
  return { src, width: await imgSize(src) };
});
await step("citePageImage", async () => {
  const src = await client.pageImage(CITE, null, { dpi: 72 });
  return { width: await imgSize(src) };
});
await step("fileUrl", async () => {
  const url = await client.fileUrl("_files__docs:1.0");
  const res = await fetch(url);
  const head = new TextDecoder().decode((await res.arrayBuffer()).slice(0, 5));
  return { url, status: res.status, head };
});
await step("text", () => client.text({ relation: "items", column: "name", unitRef: "items:1.0", start: 1 }));
await step("save", async () => {
  try { await client.save("items", [{ id: 4, name: "delta" }]); return { resolved: true }; }
  catch (e) { return { rejected: e.message }; }
});
await step("review", async () => {
  try { await client.review("found", "found:1.0", "correct"); return { resolved: true }; }
  catch (e) { return { rejected: e.message }; }
});
out.watchStop = typeof client.watch(() => {});
await step("element", async () => {
  const el = document.querySelector("#cite");
  el.client = client;
  el.ref = CITE;
  const t0 = Date.now();
  while (!(el.querySelector(".tc-page img")?.naturalWidth > 0) && Date.now() - t0 < 20000) {
    await new Promise((r) => setTimeout(r, 50));
  }
  return { status: el.querySelector(".tc-item")?.dataset.status, width: el.querySelector(".tc-page img")?.naturalWidth ?? 0 };
});
await step("viewer", async () => {
  const el = document.querySelector("#viewer");
  el.client = client;
  const shown = await el.show(CITE);
  const t0 = Date.now();
  while (!(el.querySelector("img")?.naturalWidth > 0) && Date.now() - t0 < 20000) {
    await new Promise((r) => setTimeout(r, 50));
  }
  return { shown, boxes: el.highlights.length, width: el.querySelector("img")?.naturalWidth ?? 0 };
});
await step("textView", async () => {
  const el = document.querySelector("#tv");
  el.client = client;
  const ok = await el.open({ relation: "items", column: "name", unit_ref: "items:2.0" });
  return { ok, text: el.textContent.includes("beta") };
});
window.__result = out;
</script></body></html>
"""


@laceleaf.tool(columns={"vendor": "cite"})
def find_vendor(page):
    return {"vendor": page.cite("Flock Safety contract")}


@laceleaf.tool(columns={"word": str})
def first_word(page):
    return {"word": page.text().split()[0]}


@laceleaf.tool(columns={"spot": laceleaf.Citation})
def harbor(row):
    return {"spot": row.cite("harbor", field="text")} if "harbor" in row["text"] else None


# The live /query route's JSON for the nestedDecimals query: str(Decimal) and isoformat() at every depth.
NESTED_DECIMALS = [[
    {"amount": "123.45"}, ["-0.07"], "1E-8", "0E-8", {"a": "1.50"}, "123456789012345678901234.56",
    "2024-05-01", "2024-05-01T12:30:00.250000", "2024-05-01T12:30:00+00:00", {"d": "2024-05-01", "ts": "2024-05-01T12:30:00"},
]]


def _build_bucket(tmp_path: Path) -> tuple[laceleaf.Bucket, str]:
    pdf = make_pdf(tmp_path / "memo.pdf", ["Flock Safety contract 500"])
    b = laceleaf.open(tmp_path / "bucket", create=True)
    b.add_table("items", [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}], key="id")
    b.add_table("places", [
        {"id": 1, "name": "Albany", "lat": 42.65, "lon": -73.75},
        {"id": 2, "name": "Boston", "lat": 42.36, "lon": -71.06},
    ], key="id")
    b.add_files("docs", [pdf], root=tmp_path)
    b.run(find_vendor, over=b.pages("docs"), into="found")
    b.save_view("names", "SELECT id, name FROM items WHERE id > 1")
    proj = b.project("sub")
    proj.define("proj_words", first_word, over=b.pages("docs"))
    proj.refresh("proj_words")
    b.project("alice")
    nested = b.project("alice.housing")
    nested.define("words", first_word, over=b.pages("docs"))
    nested.refresh("words")
    (tmp_path / "minutes").mkdir()
    (tmp_path / "many").mkdir()
    make_pdf(tmp_path / "minutes" / "minutes.pdf", ["cover sheet", "Page two mentions the harbor."])
    b.add_files("minutes", [tmp_path / "minutes" / "minutes.pdf"], root=tmp_path / "minutes")
    laceleaf_tools.read_pages(b, "minutes", ocr=None)
    b.run(harbor, over="page_text", into="spots")
    many = [make_pdf(tmp_path / "many" / f"m{i}.pdf", [f"Sheet {i}"]) for i in range(6)]
    b.add_files("many", many, root=tmp_path / "many")
    cite = b["found"].rows()[0]["vendor"].ref
    return b, cite


@contextlib.contextmanager
def _serve(handler: type[http.server.BaseHTTPRequestHandler]) -> Iterator[str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _run_page(url: str) -> dict:
    env = {**os.environ, "PLAYWRIGHT": str(PLAYWRIGHT), "CHROME": str(CHROME), "URL": url}
    proc = subprocess.run([NODE, "-e", RUNNER], capture_output=True, text=True, env=env, timeout=180, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["errors"] == [], data["errors"]
    return data["result"]


def _cdn_reachable() -> bool:
    try:
        with urllib.request.urlopen(urllib.request.Request(DUCKDB_CDN, method="HEAD"), timeout=8) as res:
            return res.status == 200
    except OSError:
        return False


@needs_browser
def test_client_against_live_bucket(tmp_path: Path) -> None:
    b, cite = _build_bucket(tmp_path)
    page = LIVE_PAGE.replace("__CITE__", json.dumps(cite)).encode()
    writes: list[int] = []
    review_posts: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/__write":
                b.add_table("items", [{"id": 9, "name": "from python"}], key="id")
                writes.append(b.revision)
                self._send(b"{}", "application/json")
            elif self.path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif not ui.handle_http(self, b):
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/laceleaf/reviews":
                review_posts.append(self.path)
            if not ui.handle_http(self, b):
                self.send_error(404)

        def _send(self, body: bytes, ctype: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    try:
        rev_before = b.revision
        with _serve(Handler) as origin:
            r = _run_page(origin + "/")
        expected_citation = b.read(cite).to_dict(chain=False, highlights=True)

        assert r["kind"] == "live"
        assert r["decimals"]["rows"] == [["123.45", "-0.07", "12.30", None, None]]
        assert r["nested"]["rows"] == [[1]]
        assert r["nestedDecimals"]["rows"] == NESTED_DECIMALS, r["nestedDecimals"]["rows"][0][6:]
        assert r["citationError"]["code"] and "already" not in r["citationError"]["message"], r["citationError"]
        assert r["parallel"] == [[[i, 0], [i, 1]] for i in range(5)]
        assert r["afterFailure"] == {"failed": True, "rows": [[7]]}
        assert r["query"]["columns"] == ["id", "name"]
        assert r["query"]["rows"] == [[1, "alpha"], [2, "beta"]]
        assert r["view"]["rows"] == [[2, "beta"]]
        assert r["truncated"]["rows"] == [[1]] and r["truncated"]["truncated"] is True
        assert r["project"]["rows"] == [[1]]

        assert r["save"]["added"] == 1 and r["save"]["conflicts"] == []
        assert r["save"]["revision"] > rev_before
        assert b.sql("SELECT name FROM items WHERE id = 3").fetchall() == [("gamma",)]

        assert r["review"]["review_id"] == 1
        assert r["review"]["revision"] > r["save"]["revision"]
        assert r["review"]["recorded"]["columns"] == ["verdict", "aspect", "note", "reviewer", "match"]
        assert r["review"]["recorded"]["rows"] == [["correct", "vendor", "verified on page 1", "alice", "current"]]
        assert r["saveReviewsForbidden"] == {
            "status": 403,
            "code": "forbidden",
            "message": r["saveReviewsForbidden"]["message"],
        }
        large_utf8 = "\u00e9" * 600_000
        assert len(large_utf8.encode("utf-8")) > 1_048_576
        assert r["saveLarge"]["added"] == 1 and r["saveLarge"]["conflicts"] == []
        assert r["saveLarge"]["revision"] > r["review"]["revision"]
        assert b.sql("SELECT name FROM items WHERE id = 4").fetchall() == [(large_utf8,)]
        assert r["reviewLarge"]["review_id"] == 2 and r["reviewLarge"]["revision"] > r["saveLarge"]["revision"]
        assert b.sql("SELECT note FROM found_reviews WHERE review_id = 2").fetchall() == [(large_utf8,)]
        assert len(review_posts) == 2

        assert writes and r["watch"]["fired"] == writes[0] and b.revision == writes[0]

        assert json.loads(json.dumps(expected_citation)) == r["citation"]
        assert r["citation"]["highlights"] and r["citation"]["surface"]["page"] == 1
        assert r["pageImage"]["width"] > 0 and "/laceleaf/page/" in r["pageImage"]["src"]
        assert r["fileUrl"]["status"] == 200 and r["fileUrl"]["type"] == "application/pdf"
        assert r["text"] == {"start": 1, "total": 5, "text": "lpha"}
        assert r["element"]["status"] == "located" and "/laceleaf/page/" in r["element"]["src"]
        assert r["map"] == {"mapped": 2, "unique": 2, "labels": ["Albany", "Boston"]}
    finally:
        b.close()


def _check_concurrency_and_parity(r: dict, live_citation: dict) -> None:
    """Published-only checks: concurrent calls, page cache, decimals, stored names, derived pages, file refs."""
    assert r["parallel"] == [[[i, 0], [i, 1]] for i in range(5)]
    assert r["parallelCitations"] == [live_citation["status"]] * 3
    assert r["afterFailure"] == {"failed": True, "rows": [[7]]}
    assert r["pageReuse"] is True
    assert r["decimals"]["rows"] == [["123.45", "-0.07", "12.30", None, None]]
    assert r["nested"]["rows"] == [[1]]
    assert r["nestedDecimals"]["rows"] == NESTED_DECIMALS, r["nestedDecimals"]["rows"][0][6:]
    assert r["derivedPage"]["derived"].startswith("page_text_embedded:2.0#")
    assert r["derivedPage"]["samePage2"] is True and r["derivedPage"]["notPage1"] is True, r["derivedPage"]
    assert r["shorthand"] == {"file": True, "page": True}
    assert r["sixPdfs"] == {"n": 6, "ok": True}


@needs_browser
@pytest.mark.parametrize("ranged", [False, True], ids=["whole-file-server", "range-server"])
def test_client_against_published_edition(tmp_path: Path, ranged: bool) -> None:
    if not _cdn_reachable():
        pytest.skip(f"DuckDB-WASM CDN unreachable: {DUCKDB_CDN}")
    if not PDFJS.exists():
        pytest.skip(f"local pdfjs-dist not found at {PDFJS}")
    b, cite = _build_bucket(tmp_path)
    try:
        live_citation = json.loads(json.dumps(b.read(cite).to_dict(chain=False, highlights=True)))
        site = tmp_path / "site"
        b.publish((site / "pub").as_uri())
    finally:
        b.close()
    ui.copy_assets(site / "assets")
    (site / "pdfjs").symlink_to(PDFJS, target_is_directory=True)
    (site / "index.html").write_text(PUBLISHED_PAGE.replace("__CITE__", json.dumps(cite)), encoding="utf-8")

    parquet_gets: list[str] = []

    class Static(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path.endswith(".parquet"):
                parquet_gets.append(self.headers.get("Range") or "whole")
            rng = self.headers.get("Range") if ranged else None
            if not rng or not rng.startswith("bytes="):
                super().do_GET()
                return
            path = Path(self.translate_path(self.path))
            data = path.read_bytes()
            lo_s, _, hi_s = rng[6:].partition("-")
            lo = int(lo_s) if lo_s else len(data) - int(hi_s)
            hi = min(int(hi_s), len(data) - 1) if lo_s and hi_s else len(data) - 1
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
            self.send_header("Content-Length", str(hi - lo + 1))
            self.end_headers()
            self.wfile.write(data[lo : hi + 1])

        def end_headers(self) -> None:
            if ranged:
                self.send_header("Accept-Ranges", "bytes")
            super().end_headers()

    with _serve(functools.partial(Static, directory=str(site))) as origin:  # type: ignore[arg-type]
        r = _run_page(origin + "/index.html")

    assert r["kind"] == "published"
    assert parquet_gets
    if ranged:
        assert "whole" not in parquet_gets, sorted(set(parquet_gets))
    assert r["query"] == {"columns": ["id", "name"], "rows": [[1, "alpha"], [2, "beta"]], "truncated": False}
    assert r["view"]["rows"] == [[2, "beta"]]
    assert r["found"]["rows"] == [["memo.pdf", 1, cite]]
    assert r["project"]["rows"] == [[1]]
    assert r["status"]["rows"] == [[1]]
    assert r["truncated"]["rows"] == [[1]] and r["truncated"]["truncated"] is True

    assert r["citation"] == live_citation
    _check_concurrency_and_parity(r, live_citation)
    assert len(r["evictedRenders"]) == 2 and all(w > 0 for w in r["evictedRenders"]), r["evictedRenders"]
    assert len(r["manyRenders"]) == 25 and all(w > 0 for w in r["manyRenders"]), r["manyRenders"]
    assert r["pageImage"]["src"].startswith("data:image/png") and r["pageImage"]["width"] > 0
    assert r["citePageImage"]["width"] > 0
    assert r["fileUrl"]["url"].endswith(".pdf") and "/pub/files/" in r["fileUrl"]["url"]
    assert r["fileUrl"]["status"] == 200 and r["fileUrl"]["head"] == "%PDF-"
    assert r["text"] == {"start": 1, "total": 5, "text": "lpha"}

    assert "read-only" in r["save"]["rejected"]
    assert "read-only" in r["review"]["rejected"]
    assert r["watchStop"] == "function"
    assert r["element"] == {"status": "located", "width": r["element"]["width"]} and r["element"]["width"] > 0
    assert r["viewer"]["shown"] is True and r["viewer"]["boxes"] == 1 and r["viewer"]["width"] > 0
    assert r["textView"] == {"ok": True, "text": True}
