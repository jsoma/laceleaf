"""Headless-Chromium checks for <laceleaf-table>, <laceleaf-filter>, <laceleaf-entry>, <laceleaf-citation> and <laceleaf-inspector>:
render from plain data, click or type, assert the event detail."""
from __future__ import annotations

from pathlib import Path

import pytest
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'
PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def _run(bucket: laceleaf.Bucket, tmp_path: Path, body: str, data: object, script: str, shot: str = "") -> None:
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path, shot=shot)


def test_table_draws_rows_and_reports_clicks(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = """<laceleaf-table id="t" key="id" selectable>
      <template data-part="head"><tr><th>Name</th></tr></template>
      <template><tr><td data-text="name"></td><td><button data-action="flag">flag</button></td></tr></template>
    </laceleaf-table>"""
    data = {"rows": [{"id": "a", "name": "Ana"}, {"id": 2, "name": "Ben"}]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const t = document.getElementById("t");
    window.seen = [];
    for (const type of ["row-click", "select", "row-action"]) t.addEventListener(type, (e) => seen.push([type, e.detail.key ?? e.detail.keys, e.detail.action ?? null]));
    t.rows = DATA.rows;
  });
  assert.deepEqual(await page.$$eval("#t .tt-row .tabulator-cell:first-child", (tds) => tds.map((td) => td.textContent)), ["Ana", "Ben"]);
  await page.click('#t [data-key="2"] .tabulator-cell:first-child');
  await page.click('#t [data-key="a"] button');
  const seen = await page.evaluate(() => seen);
  assert.deepEqual(seen.slice(0, 2), [["row-click", 2, null], ["select", [2], null]]);
  assert.deepEqual(seen.at(-1), ["row-action", "a", "flag"]);
  assert.equal(await page.$eval('#t [data-key="2"]', (tr) => tr.getAttribute("aria-selected")), "true");
  const selected = await page.evaluate(() => {
    const table = document.querySelector("#t");
    table.rows = [{id: "2", name: "string"}, {id: 2, name: "number"}];
    table.select([2]);
    return [...table.querySelectorAll('.tt-row[aria-selected="true"] .tabulator-cell:first-child')].map(cell => cell.textContent);
  });
  assert.deepEqual(selected, ["number"]);
  await page.evaluate(() => {
    const t = document.querySelector("#t");
    t.setAttribute("selectable", "many");
    t.select([5]); // The host remembers a selection from a previous result set.
  });
  await page.getByText("number", {exact: true}).click({modifiers: ["Shift"]});
  assert.deepEqual(await page.locator("#t").evaluate(t => [...t.selected]), [2]);
  assert.equal(await page.getByText("number", {exact: true}).locator("..").getAttribute("aria-selected"), "true");
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_filter_toggle_narrows_its_table(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = """<laceleaf-filter id="f" for="t" key="label" empty>Unlabelled only</laceleaf-filter>
    <laceleaf-table id="t" key="id"><template><tr><td data-text="id"></td></tr></template></laceleaf-table>"""
    data = {"rows": [{"id": "a", "label": "Ana"}, {"id": "b", "label": None}, {"id": "c", "label": ""}]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    document.getElementById("t").rows = DATA.rows;
    document.getElementById("f").addEventListener("filter-change", (e) => { window.detail = e.detail; });
  });
  await page.click("#f .tf-button");
  await page.waitForFunction(() => window.detail);
  const detail = await page.evaluate(() => window.detail);
  assert.equal(detail.on, true);
  assert.equal(detail.shown, 2);
  assert.deepEqual(await page.$$eval("#t .tt-row:not([hidden])", (trs) => trs.map((tr) => tr.dataset.key)), ["b", "c"]);
  assert.equal(await page.$eval("#f .tf-button", (b) => b.getAttribute("aria-pressed")), "true");
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_entry_completes_with_tab_and_submits(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-entry id="e" placeholder="Who?"></laceleaf-entry>'
    data = {"suggestions": ["Ana Ruiz", "Mark Townsend"]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const e = document.getElementById("e");
    e.suggestions = DATA.suggestions;
    e.addEventListener("entry-submit", (ev) => { window.detail = ev.detail; });
  });
  await page.click("#e .te-input");
  await page.keyboard.type("mar");
  assert.equal(await page.$eval("#e .te-hint", (h) => h.textContent), "Mark Townsend");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Shift+Enter");
  assert.deepEqual(await page.evaluate(() => window.detail), { text: "Mark Townsend", shift: true });
  assert.equal(await page.$eval("#e .te-input", (i) => i.value), "");
});
"""
    _run(bucket, tmp_path, body, data, script)


PAGE_CITE = {
    "ref": "files:1#p2", "unit_ref": "files:1", "found_in": "files", "kind": "text_span",
    "location": {"start": 10, "end": 20, "page": 2}, "quote": "water main", "status": "located",
    "file": "minutes.pdf", "page": 2, "surface": {"unit_ref": "files:1", "page": 2},
    "highlights": [{"x0": 0.1, "y0": 0.2, "x1": 0.5, "y1": 0.25}], "src": PNG,
}
ROW_CITE = {
    "ref": "notes:3#text:4-10", "unit_ref": "notes:3", "found_in": "notes", "kind": "text_span",
    "location": {"start": 4, "end": 10, "field": "text"}, "quote": "harbor", "status": "located",
    "file": "notes.txt", "page": None, "surface": None, "text": "\U0001f600 a harbor plan",
}
CLIP_CITE = {
    "ref": "files:2#t", "unit_ref": "files:2", "found_in": "files", "kind": "time_range",
    "location": {"t0": 1.5, "t1": 4.0}, "quote": None, "status": "located", "file": "meeting.mp3",
    "page": None, "surface": None,
}
MISSING_CITE = {**ROW_CITE, "ref": "notes:3", "kind": "whole_unit", "location": {}, "quote": None,
                "attempted_quote": "dredging", "status": "not_located", "text": None}


def test_citation_renders_each_kind_and_emits_events(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-citation id="c"></laceleaf-citation>'
    data = {"cites": [PAGE_CITE, ROW_CITE, CLIP_CITE, MISSING_CITE]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const c = document.getElementById("c");
    window.seen = [];
    for (const type of ["citation-open", "citation-play"]) c.addEventListener(type, (e) => seen.push({ type, ...e.detail, citation: e.detail.citation.ref }));
    c.citation = DATA.cites;
  });
  await page.waitForSelector('#c .tc-page[data-state="loaded"]');
  const shown = await page.evaluate(() => [...document.querySelectorAll("#c .tc-item")].map((it) => ({
    status: it.dataset.status,
    where: it.querySelector(".tc-open").textContent,
    boxes: it.querySelectorAll(".laceleaf-page-box").length,
    mark: it.querySelector("mark")?.textContent ?? null,
    play: Boolean(it.querySelector(".tc-play")),
  })));
  assert.deepEqual(shown.map((s) => s.where), ["minutes.pdf · p. 2", "notes.txt · notes.text", "meeting.mp3 · 0:01 – 0:04", "notes.txt · notes row"]);
  assert.equal(shown[0].boxes, 1);
  const crop = await page.$eval("#c .tc-page", viewer => {
    const rect = node => node.getBoundingClientRect();
    const card = rect(viewer), image = rect(viewer.querySelector("img")), box = rect(viewer.querySelector(".laceleaf-page-box"));
    return {
      enlarged: image.width > card.width * 1.5,
      clipped: card.height < image.height / 2,
      inside: box.left >= card.left && box.right <= card.right && box.top >= card.top && box.bottom <= card.bottom,
    };
  });
  assert.deepEqual(crop, {enlarged: true, clipped: true, inside: true});
  const viewer = page.locator("#c .tc-page");
  await page.evaluate(() => { document.querySelector("#c").citation = [{...DATA.cites[0], highlights: []}, ...DATA.cites.slice(1)]; });
  await page.waitForSelector('#c .tc-page[data-state="loaded"]');
  assert.equal(await viewer.evaluate(v => v.clientWidth === v.querySelector("img").clientWidth), true);
  assert.equal(shown[0].mark, "water main");
  assert.equal(shown[1].mark, "harbor");  // code-point offsets past an emoji
  assert.ok(shown[2].play);
  assert.equal(shown[3].status, "not_located");
  assert.equal(await page.$eval('#c .tc-item[data-index="3"] .tc-quote', (q) => q.textContent), "dredging");
  await page.click('#c .tc-item[data-index="2"] .tc-play');
  await page.click('#c .tc-item[data-index="1"] .tc-open');
  assert.deepEqual(await page.evaluate(() => seen), [
    { type: "citation-play", citation: "files:2#t", index: 2, t0: 1.5, t1: 4 },
    { type: "citation-open", citation: "notes:3#text:4-10", index: 1 },
  ]);
});
"""
    _run(bucket, tmp_path, body, data, script, shot="laceleaf-citation.png")


def test_citation_without_src_or_prefix_shows_placeholder_and_warns_once(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-citation id="c"></laceleaf-citation>'
    bare = {k: v for k, v in PAGE_CITE.items() if k != "src"}
    data = {"cites": [bare, {**bare, "ref": "files:1#p2b"}], "bare": bare, "png": PNG}
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    window.warns = [];
    console.warn = (...args) => warns.push(args.join(" "));
    document.getElementById("c").citation = DATA.cites;
  });
  assert.equal(await page.$$eval("#c laceleaf-page-viewer", (v) => v.length), 0);
  assert.deepEqual(await page.$$eval("#c .tc-noimage", (els) => els.map((e) => e.textContent)),
                   ['No page image: set prefix="/laceleaf" or a src', 'No page image: set prefix="/laceleaf" or a src']);
  const warns = await page.evaluate(() => warns);
  assert.equal(warns.length, 1);
  assert.ok(warns[0].includes('prefix="/laceleaf"') && warns[0].includes("ui.handle_http") && warns[0].includes("src"));
  await page.evaluate(() => { document.getElementById("c").citation = {...DATA.bare, src: DATA.png}; });
  await page.waitForSelector('#c .tc-page[data-state="loaded"]');
  assert.equal(await page.$$eval("#c .tc-noimage", (els) => els.length), 0);
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_inspector_selects_and_edits_fields(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-inspector id="i"></laceleaf-inspector>'
    data = {"row": {"row_ref": "records:1", "fields": [
        {"name": "amount", "value": "1200", "original": "1,200", "citations": [PAGE_CITE]},
        {"name": "project", "value": "Harbor plan", "citations": [ROW_CITE, MISSING_CITE]},
    ]}}
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const i = document.getElementById("i");
    window.seen = [];
    for (const type of ["field-select", "field-edit"]) i.addEventListener(type, (e) => seen.push({ type, ...e.detail }));
    i.data = DATA.row;
  });
  const rows = await page.$$eval("#i tr.ti-field", (trs) => trs.map((tr) => ({
    name: tr.dataset.name, edited: tr.hasAttribute("data-edited"), sources: tr.querySelector(".ti-sources").textContent,
    selected: tr.getAttribute("aria-selected"),
  })));
  assert.deepEqual(rows, [
    { name: "amount", edited: true, sources: "1", selected: "true" },
    { name: "project", edited: false, sources: "2, 1 not found", selected: "false" },
  ]);
  assert.equal(await page.$eval("#i .ti-original", (o) => o.textContent), "edited was 1,200");
  await page.click('#i tr[data-name="project"] .ti-name');
  assert.equal(await page.$$eval("#i .ti-evidence .tc-item", (items) => items.length), 2);
  await page.fill('#i tr[data-name="project"] .ti-value', "Harbor dredge");
  await page.keyboard.press("Enter");
  await page.click('#i tr[data-name="amount"] .ti-name');  // leaving the box after Enter does not emit again
  assert.deepEqual(await page.evaluate(() => seen), [
    { type: "field-select", name: "project" },
    { type: "field-edit", name: "project", value: "Harbor dredge" },
    { type: "field-select", name: "amount" },
  ]);
});
"""
    _run(bucket, tmp_path, body, data, script, shot="laceleaf-inspector.png")
