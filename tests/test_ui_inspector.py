"""Headless-Chromium checks for <laceleaf-inspector> citation ref strings, mixed citations, and extraction rows."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from conftest import found_fields, make_pdf
from pydantic import BaseModel
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf
import laceleaf_tools

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'


class _Invoice(BaseModel):
    vendor: str | None = None
    amount: float | None = None


def _run(bucket: laceleaf.Bucket, tmp_path: Path, body: str, data: object, script: str) -> None:
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path)


def test_inspector_citation_refs_objects_mixed_and_switching(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "insp.bucket", create=True)
    pdf = make_pdf(tmp_path / "award.pdf", ["Clark Dietz change order", "Harbor dredge contract"])
    b.add_files("files", [pdf])
    unit = b["files"].rows()[0]["unit_ref"]
    first = b.cite(unit, page=1, start=0, end=11)
    second = b.cite(unit, page=2, start=0, end=13)
    obj = {
        "ref": "notes:3#text:4-10",
        "unit_ref": "notes:3",
        "found_in": "notes",
        "kind": "text_span",
        "location": {"start": 2, "end": 8, "field": "text"},
        "quote": "harbor",
        "status": "located",
        "file": "notes.txt",
        "page": None,
        "surface": None,
        "text": "a harbor plan",
    }

    body = '<laceleaf-inspector id="i"></laceleaf-inspector><laceleaf-inspector id="custom" prefix="/alt" dpi="150"></laceleaf-inspector>'
    data = {
        "first": first.ref,
        "second": second.ref,
        "row": {
            "row_ref": "r:1",
            "fields": [
                {"name": "both", "value": "two refs", "citations": [first.ref, second.ref]},
                {"name": "empty", "value": "none", "citations": None},
                {"name": "resolved", "value": "obj", "citations": [obj]},
                {"name": "single", "value": "one ref", "citations": first.ref},
                {"name": "mixed", "value": "obj + ref", "citations": [obj, second.ref]},
            ],
        },
    }
    script = r"""
main(async (page) => {
  const altHits = [];
  await page.route("**/alt/citation*?*", async (route) => {
    altHits.push(...new URL(route.request().url()).searchParams.getAll("ref"));
    await route.continue({ url: route.request().url().replace("/alt/", "/laceleaf/") });
  });
  await page.route("**/alt/page/**", async (route) => {
    await route.continue({ url: route.request().url().replace("/alt/", "/laceleaf/") });
  });

  await page.evaluate(() => {
    document.getElementById("i").data = DATA.row;
    document.getElementById("custom").data = {
      row_ref: "r:custom",
      fields: [{ name: "both", value: "v", citations: [DATA.first, DATA.second] }],
    };
  });

  // Source count badges and data-uncited match for ref strings, objects, mixed, and empty fields.
  const badges = await page.$$eval("#i tr.ti-field", (trs) => trs.map((tr) => ({
    name: tr.dataset.name,
    sources: tr.querySelector(".ti-sources").textContent,
    uncited: tr.hasAttribute("data-uncited"),
  })));
  assert.deepEqual(badges, [
    { name: "both", sources: "2", uncited: false },
    { name: "empty", sources: "none", uncited: true },
    { name: "resolved", sources: "1", uncited: false },
    { name: "single", sources: "1", uncited: false },
    { name: "mixed", sources: "2", uncited: false },
  ]);

  // First field (`both`) loads two page crops using the default /laceleaf prefix without any client fetch code.
  await page.waitForFunction(() => document.querySelectorAll('#i .ti-evidence .tc-page[data-state="loaded"]').length === 2);
  assert.deepEqual(await page.$$eval("#i .ti-evidence .tc-quote", (qs) => qs.map((q) => q.textContent)), ["Clark Dietz", "Harbor dredge"]);
  assert.equal(await page.$eval("#i .ti-evidence", (el) => el.hasAttribute("ref")), false);

  // Explicit prefix and dpi propagate to the inner <laceleaf-citation>.
  await page.waitForFunction(() => document.querySelectorAll('#custom .ti-evidence .tc-page[data-state="loaded"]').length === 2);
  const customSrcs = await page.$$eval("#custom .ti-evidence .tc-page", (ps) => ps.map((p) => p.src));
  for (const src of customSrcs) assert.match(src, /^\/alt\/page\/.*dpi=150/);
  assert.deepEqual(altHits.sort(), [DATA.first, DATA.second].sort());

  // Switch to empty field -> cleanly cleared with zero crops.
  await page.click('#i tr[data-name="empty"] .ti-name');
  assert.deepEqual(await page.$eval("#i .ti-evidence", (el) => ({
    items: el.querySelectorAll(".tc-item").length,
    empty: el.hasAttribute("data-empty"),
    loading: el.hasAttribute("data-loading"),
    ref: el.ref,
  })), { items: 0, empty: true, loading: false, ref: null });

  // Switch to object-citation field -> renders object directly without stale crops.
  await page.click('#i tr[data-name="resolved"] .ti-name');
  assert.equal(await page.$$eval("#i .ti-evidence .tc-item", (items) => items.length), 1);
  assert.equal(await page.$$eval("#i .ti-evidence .tc-page", (ps) => ps.length), 0);
  assert.equal(await page.$eval("#i .ti-evidence mark", (m) => m.textContent), "harbor");

  // Switch to single-string ref field -> fetches and renders its crop.
  await page.click('#i tr[data-name="single"] .ti-name');
  await page.waitForSelector('#i .ti-evidence .tc-page[data-state="loaded"]');
  assert.deepEqual(await page.$$eval("#i .ti-evidence .tc-quote", (qs) => qs.map((q) => q.textContent)), ["Clark Dietz"]);
  assert.equal(await page.$eval("#i .ti-evidence", (el) => el.ref), DATA.first);

  // Switch to mixed [object, ref] field -> preserves order, renders object and fetched crop together.
  await page.click('#i tr[data-name="mixed"] .ti-name');
  await page.waitForFunction(() =>
    document.querySelectorAll("#i .ti-evidence .tc-item").length === 2
    && document.querySelectorAll('#i .ti-evidence .tc-page[data-state="loaded"]').length === 1
  );
  assert.deepEqual(await page.$$eval("#i .ti-evidence mark", (ms) => ms.map((m) => m.textContent)), ["harbor", "Harbor dredge"]);
});
"""
    _run(b, tmp_path, body, data, script)


def test_inspector_extraction_rows_two_one_null_and_late_fetch_clear(tmp_path: Path) -> None:
    """Saved extraction rows (2 cites, 1 cite, NULL) render directly and stay cleared if an old fetch finishes late."""
    p1 = make_pdf(tmp_path / "01_both.pdf", ["Acme Corp paid $500"])
    p2 = make_pdf(tmp_path / "02_one.pdf", ["Beta LLC memo only"])
    p3 = make_pdf(tmp_path / "03_none.pdf", ["Blank cover sheet"])

    def respond(_sys: str, user: str) -> dict[str, Any]:
        if "Acme Corp" in user:
            return found_fields({
                "vendor": {"value": "Acme Corp", "quote": "Acme Corp", "page": 1},
                "amount": {"value": 500.0, "quote": "$500", "page": 1},
            })
        if "Beta LLC" in user:
            return found_fields({
                "vendor": {"value": "Beta LLC", "quote": "Beta LLC", "page": 1},
                "amount": {"value": None, "quote": None, "page": None},
            })
        return found_fields({
            "vendor": {"value": None, "quote": None, "page": None},
            "amount": {"value": None, "quote": None, "page": None},
        })

    eng = "test_ui_inspector_extract_rows"
    laceleaf_tools.register_extractor(eng, respond, version="1")
    try:
        b = laceleaf.open(tmp_path / "extract.bucket", create=True)
        b.add_files("docs", [p1, p2, p3])
        b["docs"].run(laceleaf_tools.extract(schema=_Invoice, engine=eng), into="inv", strict=True)
        assert dict(zip(b["inv"].columns, map(str, b["inv"].types), strict=True))["cite"] == "VARCHAR[]"
        rows = b["inv"].order("file").to_records(citations=False)
        assert [0 if r["cite"] is None else len(r["cite"]) for r in rows] == [2, 1, 0]
        assert all(isinstance(ref, str) for r in rows if r["cite"] for ref in r["cite"])

        body = '<laceleaf-inspector id="i"></laceleaf-inspector>'
        script = r"""
main(async (page) => {
  const rowData = (r) => ({
    row_ref: r.file,
    fields: [
      { name: "vendor", value: r.vendor, citations: r.cite },
      { name: "notes", value: r.file, citations: null },
    ],
  });
  const [twoRow, oneRow, nullRow] = DATA.rows;

  // 1. Two-cite saved row renders both page crops.
  await page.evaluate((d) => { document.getElementById("i").data = d; }, rowData(twoRow));
  await page.waitForFunction(() => document.querySelectorAll('#i .ti-evidence .tc-page[data-state="loaded"]').length === 2);
  assert.deepEqual(
    await page.$$eval("#i .ti-evidence .tc-quote", (qs) => qs.map((q) => q.textContent).sort()),
    ["$500", "Acme Corp"],
  );
  assert.equal(await page.$eval('#i tr[data-name="vendor"] .ti-sources', (e) => e.textContent), "2");

  // 2. One-cite saved row renders one page crop.
  await page.evaluate((d) => { document.getElementById("i").data = d; }, rowData(oneRow));
  await page.waitForFunction(() =>
    document.querySelectorAll('#i .ti-evidence .tc-page[data-state="loaded"]').length === 1
    && document.querySelectorAll("#i .ti-evidence .tc-item").length === 1
  );
  assert.deepEqual(await page.$$eval("#i .ti-evidence .tc-quote", (qs) => qs.map((q) => q.textContent)), ["Beta LLC"]);
  assert.equal(await page.$eval('#i tr[data-name="vendor"] .ti-sources', (e) => e.textContent), "1");

  // 3. Uncited (NULL) saved row renders no citations.
  await page.evaluate((d) => { document.getElementById("i").data = d; }, rowData(nullRow));
  assert.equal(await page.$eval('#i tr[data-name="vendor"] .ti-sources', (e) => e.textContent), "none");
  assert.equal(await page.$eval('#i tr[data-name="vendor"]', (tr) => tr.hasAttribute("data-uncited")), true);
  assert.equal(await page.$$eval("#i .ti-evidence .tc-item", (items) => items.length), 0);
  assert.equal(await page.$eval("#i .ti-evidence", (el) => el.hasAttribute("data-empty")), true);

  // 4. Race test (row switch): hold the batch for the two-cite row, switch to the uncited (NULL) row,
  //    then release the canceled batch and verify the inspector stays cleanly cleared.
  const doneResponses = page.waitForEvent("requestfailed", (r) => r.url().includes("/laceleaf/citations?"));
  let releaseRow;
  const heldRow = new Promise((r) => { releaseRow = r; });
  let sawHeld = 0;
  await page.route("**/laceleaf/citations?*", async (route) => {
    sawHeld += 1;
    await heldRow;
    await route.continue();
  });

  await page.evaluate((d) => { document.getElementById("i").data = d; }, rowData(twoRow));
  await page.waitForFunction(() => document.querySelector("#i .ti-evidence").hasAttribute("data-loading"));
  await page.waitForFunction(() => true);
  assert.ok(sawHeld >= 1, "expected in-flight citation fetch for two-cite row");

  await page.evaluate((d) => { document.getElementById("i").data = d; }, rowData(nullRow));
  assert.deepEqual(await page.$eval("#i .ti-evidence", (el) => ({
    items: el.querySelectorAll(".tc-item").length,
    loading: el.hasAttribute("data-loading"),
    empty: el.hasAttribute("data-empty"),
  })), { items: 0, loading: false, empty: true });

  releaseRow();
  await doneResponses;
  await page.waitForTimeout(250);
  assert.deepEqual(await page.$eval("#i .ti-evidence", (el) => ({
    items: el.querySelectorAll(".tc-item").length,
    loading: el.hasAttribute("data-loading"),
    empty: el.hasAttribute("data-empty"),
  })), { items: 0, loading: false, empty: true });
  await page.unroute("**/laceleaf/citations?*");

  // 5. Race test (same-row field switch): hold two-cite field fetch, click uncited field, release late fetches.
  const doneFieldResponses = page.waitForEvent("requestfailed", (r) => r.url().includes("/laceleaf/citations?"));
  let releaseField;
  const heldField = new Promise((r) => { releaseField = r; });
  await page.route("**/laceleaf/citations?*", async (route) => {
    await heldField;
    await route.continue();
  });

  await page.evaluate((d) => { document.getElementById("i").data = d; }, rowData(twoRow));
  await page.waitForFunction(() => document.querySelector("#i .ti-evidence").hasAttribute("data-loading"));
  await page.click('#i tr[data-name="notes"] .ti-name');
  assert.deepEqual(await page.$eval("#i .ti-evidence", (el) => ({
    items: el.querySelectorAll(".tc-item").length,
    loading: el.hasAttribute("data-loading"),
    empty: el.hasAttribute("data-empty"),
  })), { items: 0, loading: false, empty: true });

  releaseField();
  await doneFieldResponses;
  await page.waitForTimeout(250);
  assert.deepEqual(await page.$eval("#i .ti-evidence", (el) => ({
    items: el.querySelectorAll(".tc-item").length,
    loading: el.hasAttribute("data-loading"),
    empty: el.hasAttribute("data-empty"),
  })), { items: 0, loading: false, empty: true });
});
"""
        _run(b, tmp_path, body, {"rows": rows}, script)
    finally:
        laceleaf_tools.unregister_extractor(eng)


def test_inspector_row_citations_go_to_their_labelled_fields(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "rowcites.bucket", create=True)

    def cite(ref: str, quote: str | None, label: str | None, **extra: Any) -> dict[str, Any]:
        return {"ref": ref, "unit_ref": "words:1", "found_in": "words", "kind": "text_span",
                "location": {"start": 0, "end": 5, "field": "text"}, "quote": quote, "label": label,
                "status": "located", "file": "hearing.wav", "page": None, "surface": None, "meta": None,
                "time_range": None, **extra}

    data = {"row": {"row_ref": "r:1", "citations": [
        cite("w#1", "Clark Dietz", "vendor", time_range={"t0": 12.5, "t1": 18.0}),
        cite("w#2", None, "amount", status="not_located", attempted_quote="1,200",
             meta={"grounding_reason": "ambiguous"}),
        cite("w#3", "the whole hearing", None),
        cite("w#4", "Harbor", "vendor"),
        cite("w#5", "Oak Lane", "made_by"),
        cite("w#6", "budget", "topic"),
    ], "fields": [
        {"name": "vendor", "value": "Clark Dietz", "citations": []},
        {"name": "amount", "value": "1200", "citations": []},
        {"name": "topic", "value": "budget"},
        {"name": "review_note", "value": "", "citations": []},
    ]}}
    script = r"""
main(async (page) => {
  await page.evaluate(() => { document.getElementById("i").data = DATA.row; });
  const counts = await page.$$eval("#i tr.ti-field", (trs) => trs.map((tr) => [tr.dataset.name, tr.querySelector(".ti-sources").textContent]));
  assert.deepEqual(counts, [["vendor", "2"], ["amount", "1, 1 not found"], ["topic", "2"], ["review_note", "none"]]);

  const shown = () => page.$$eval("#i .ti-evidence .tc-item", (items) => items.map((it) => ({
    quote: it.querySelector(".tc-quote")?.textContent ?? null,
    status: it.querySelector(".tc-status").textContent,
    play: it.querySelector(".tc-play")?.getAttribute("aria-label") ?? null,
  })));
  // A transcript span with a `time_range` gets a Play button for its recording's span.
  const vendor = await shown();
  assert.deepEqual(vendor.map((x) => x.quote), ["Clark Dietz", "Harbor"]);
  assert.match(vendor[0].play, /^Play /);
  assert.equal(vendor[1].play, null);
  const played = page.evaluate(() => new Promise((resolve) => document.getElementById("i")
    .addEventListener("citation-play", (e) => resolve([e.detail.t0, e.detail.t1]), { once: true })));
  await page.click("#i .ti-evidence .tc-play");
  assert.deepEqual(await played, [12.5, 18]);

  await page.click('#i tr[data-name="amount"] .ti-name');
  const amount = await shown();
  assert.equal(amount.length, 1);
  assert.equal(amount[0].status, "Found in several places");
  assert.equal(await page.$eval("#i .ti-evidence .tc-item", (it) => it.hasAttribute("data-ambiguous")), true);

  await page.click('#i tr[data-name="topic"] .ti-name');
  // Its own labelled source comes before the row source; the one labelled for an unshown field goes nowhere.
  assert.deepEqual((await shown()).map((x) => x.quote), ["budget", "the whole hearing"]);

  await page.click('#i tr[data-name="review_note"] .ti-name');
  assert.equal(await page.$$eval("#i .ti-evidence .tc-item", (items) => items.length), 0);

  // A moved or changed source reads as gone even when its quote was ambiguous.
  await page.evaluate(() => { document.getElementById("i").data = DATA.gone; });
  const gone = await shown();
  assert.equal(gone.length, 1);
  assert.notEqual(gone[0].status, "Found in several places");
  assert.equal(await page.$eval("#i .ti-evidence .tc-item", (it) => it.hasAttribute("data-ambiguous")), false);
});
"""
    data["gone"] = {"row_ref": "r:2", "fields": [{"name": "amount", "value": "1200", "citations": [
        cite("w#7", None, "amount", status="gone", meta={"grounding_reason": "ambiguous"}),
    ]}]}
    _run(b, tmp_path, '<laceleaf-inspector id="i"></laceleaf-inspector>', data, script)
