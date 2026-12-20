"""Headless-Chromium checks for <laceleaf-inspector> typed inputs and the player/entry/filter lifecycle fixes:
drive the controls with the mouse and keyboard, assert events, values and focus."""
from __future__ import annotations

from pathlib import Path

import pytest
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'

# The host saves each edit and sets `data` again at once, as a page holding rows in memory does.
HOST = r"""
function host(id, fields) {
  const i = document.getElementById(id);
  window.seen = [];
  window.saveNow = (e) => {
    seen.push(e.detail);
    i.data = { row_ref: "r:1", fields: i.data.fields.map((f) => f.name === e.detail.name
      ? { ...f, value: e.detail.value, original: "original" in f ? f.original : f.value } : f) };
  };
  i.addEventListener("field-edit", saveNow);
  i.data = { row_ref: "r:1", fields };
  return i;
}
"""

FOCUS = """() => {
  const a = document.activeElement;
  return { name: a.closest("tr.ti-field")?.dataset.name ?? null, tag: a.tagName, type: a.type ?? null };
}"""


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def _run(bucket: laceleaf.Bucket, tmp_path: Path, body: str, data: object, script: str) -> None:
    with serve(bucket, page_html(body + f"<script>{HOST}</script>" + READY, data)) as url:
        run_browser(script.replace("FOCUS", FOCUS), url, data, tmp_path)


def test_inspector_renders_typed_inputs_and_saves_typed_values(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-inspector id="i"></laceleaf-inspector>'
    data = {"fields": [
        {"name": "title", "value": "Harbor plan"},
        {"name": "count", "value": 3, "type": "number"},
        {"name": "held", "value": "2024-05-01", "type": "date"},
        {"name": "approved", "value": True, "type": "checkbox"},
        {"name": "status", "value": "open", "type": "select", "options": ["open", {"value": "closed", "label": "Closed"}]},
        {"name": "summary", "value": "short", "type": "textarea"},
        {"name": "ref", "value": "A-1", "readonly": True},
    ]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => host("i", DATA.fields));
  const kinds = await page.$$eval("#i .ti-value", (els) => els.map((e) => [e.tagName, e.type, e.readOnly ?? null]));
  assert.deepEqual(kinds, [
    ["INPUT", "text", false], ["INPUT", "number", false], ["INPUT", "date", false], ["INPUT", "checkbox", false],
    ["SELECT", "select-one", null], ["TEXTAREA", "textarea", false], ["INPUT", "text", true],
  ]);
  assert.deepEqual(await page.$$eval('#i tr[data-name="status"] option', (os) => os.map((o) => [o.value, o.textContent])),
    [["open", "open"], ["closed", "Closed"]]);
  assert.equal(await page.isChecked('#i tr[data-name="approved"] .ti-value'), true);
  assert.equal(await page.inputValue('#i tr[data-name="held"] .ti-value'), "2024-05-01");

  // Unticking saves a real false, and the row shows it as edited from true.
  await page.click('#i tr[data-name="approved"] .ti-value');
  assert.deepEqual(await page.evaluate(() => seen), [{ name: "approved", value: false }]);
  assert.equal(await page.isChecked('#i tr[data-name="approved"] .ti-value'), false);
  assert.equal(await page.$eval('#i tr[data-name="approved"]', (tr) => tr.hasAttribute("data-edited")), true);
  assert.equal(await page.$eval('#i tr[data-name="approved"] .ti-original', (o) => o.textContent), "edited was true");
  await page.click('#i tr[data-name="approved"] .ti-value');
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "approved", value: true });

  await page.fill('#i tr[data-name="count"] .ti-value', "42");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "count", value: 42 });
  await page.fill('#i tr[data-name="count"] .ti-value', "");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "count", value: null });

  await page.selectOption('#i tr[data-name="status"] .ti-value', "closed");
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "status", value: "closed" });

  await page.fill('#i tr[data-name="held"] .ti-value', "2024-06-02");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "held", value: "2024-06-02" });

  // A read-only field takes no typing and emits nothing.
  const before = await page.evaluate(() => seen.length);
  await page.click('#i tr[data-name="ref"] .ti-value');
  await page.keyboard.type("zz");
  await page.keyboard.press("Enter");
  assert.equal(await page.inputValue('#i tr[data-name="ref"] .ti-value'), "A-1");
  assert.equal(await page.evaluate(() => seen.length), before);
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_inspector_keeps_focus_after_save_so_tab_continues(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-inspector id="i"></laceleaf-inspector>'
    data = {"fields": [
        {"name": "first", "value": "a"},
        {"name": "approved", "value": True, "type": "checkbox"},
        {"name": "count", "value": 1, "type": "number"},
        {"name": "last", "value": "z"},
    ]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => host("i", DATA.fields));
  await page.click('#i tr[data-name="first"] .ti-value');
  await page.keyboard.press("End");
  await page.keyboard.type("b");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "first", tag: "INPUT", type: "text" });
  await page.keyboard.type("c");  // the caret is at the end of the saved text
  await page.keyboard.press("Tab");  // saves "abc" and moves on
  assert.deepEqual(await page.evaluate(FOCUS), { name: "approved", tag: "INPUT", type: "checkbox" });
  await page.keyboard.press("Space");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "approved", tag: "INPUT", type: "checkbox" });
  await page.keyboard.press("Tab");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "count", tag: "INPUT", type: "number" });
  await page.keyboard.type("5");  // focusing by Tab selects the text, so this replaces it
  await page.keyboard.press("Shift+Tab");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "approved", tag: "INPUT", type: "checkbox" });
  assert.deepEqual(await page.evaluate(() => seen), [
    { name: "first", value: "ab" },
    { name: "first", value: "abc" },
    { name: "approved", value: false },
    { name: "count", value: 5 },
  ]);
  assert.equal(await page.isChecked('#i tr[data-name="approved"] .ti-value'), false);
  assert.equal(await page.$eval('#i tr[data-name="approved"]', (tr) => tr.getAttribute("aria-selected")), "true");

  // A save that comes back later keeps focus, and the text being typed, in the next field.
  await page.evaluate(() => {
    const i = document.getElementById("i");
    i.removeEventListener("field-edit", saveNow);
    i.addEventListener("field-edit", (e) => {
      const fields = i.data.fields.map((f) => f.name === e.detail.name ? { ...f, value: e.detail.value } : f);
      setTimeout(() => { i.data = { row_ref: "r:1", fields }; window.saved = true; }, 150);
    });
  });
  await page.fill('#i tr[data-name="count"] .ti-value', "150");
  await page.keyboard.press("Tab");
  await page.keyboard.press("End");
  await page.keyboard.type("y");
  await page.waitForFunction(() => window.saved === true);
  assert.deepEqual(await page.evaluate(FOCUS), { name: "last", tag: "INPUT", type: "text" });
  await page.keyboard.type("x");
  assert.equal(await page.inputValue('#i tr[data-name="last"] .ti-value'), "zyx");
  assert.equal(await page.inputValue('#i tr[data-name="count"] .ti-value'), "150");
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_inspector_render_input_hook_commits_through_the_same_event(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-inspector id="i"></laceleaf-inspector>'
    cite = {
        "ref": "notes:3#text:4-10", "unit_ref": "notes:3", "found_in": "notes", "kind": "text_span",
        "location": {"start": 4, "end": 10, "field": "text"}, "quote": "harbor", "status": "located",
        "file": "notes.txt", "page": None, "surface": None, "text": "a harbor plan",
    }
    data = {"fields": [
        {"name": "title", "value": "Harbor plan"},
        {"name": "flag", "value": True, "citations": [cite, {**cite, "status": "not_located"}]},
    ]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const i = document.getElementById("i");
    i.renderInput = (field, commit) => {
      if (field.name !== "flag") return null;
      const b = document.createElement("button");
      b.className = "flag";
      b.textContent = field.value ? "Yes" : "No";
      b.addEventListener("click", () => commit(!field.value));
      return b;
    };
    host("i", DATA.fields);
  });
  assert.equal(await page.$eval('#i tr[data-name="title"] .ti-value', (e) => e.type), "text");
  assert.equal(await page.$eval('#i tr[data-name="flag"] .ti-sources', (e) => e.textContent), "2, 1 not found");
  await page.click("#i button.flag");
  assert.deepEqual(await page.evaluate(() => seen), [{ name: "flag", value: false }]);
  assert.equal(await page.$eval("#i button.flag", (b) => b.textContent), "No");
  assert.equal(await page.$eval('#i tr[data-name="flag"] .ti-original', (o) => o.textContent), "edited was true");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "flag", tag: "BUTTON", type: "submit" });
  assert.equal(await page.$eval('#i tr[data-name="flag"]', (tr) => tr.getAttribute("aria-selected")), "true");
  assert.equal(await page.$$eval("#i .ti-evidence .tc-item", (items) => items.length), 2);
  await page.keyboard.press("Shift+Tab");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "title", tag: "INPUT", type: "text" });
  assert.equal(await page.$$eval("#i .ti-evidence .tc-item", (items) => items.length), 0);
  await page.keyboard.press("Tab");  // focusing the page's own control selects its field
  assert.equal(await page.$eval('#i tr[data-name="flag"]', (tr) => tr.getAttribute("aria-selected")), "true");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "flag", value: true });
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_player_removes_its_key_listener_when_disconnected(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<div id="box"><laceleaf-player id="p" audio keys></laceleaf-player></div>'
    script = r"""
main(async (page) => {
  const presses = await page.evaluate(() => {
    const p = document.getElementById("p");
    let calls = 0;
    p._key = () => { calls += 1; };
    const press = () => { document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "x", bubbles: true })); return calls; };
    const out = [press()];
    p.remove();
    out.push(press());
    document.getElementById("box").append(p);
    out.push(press());
    p.remove();
    document.getElementById("box").append(p);
    out.push(press());
    return out;
  });
  assert.deepEqual(presses, [1, 1, 2, 3]);
});
"""
    _run(bucket, tmp_path, body, {}, script)


def test_sticky_entry_gives_focus_to_a_select(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = (
        '<laceleaf-entry id="e" sticky></laceleaf-entry><button id="b" type="button">Mark</button>'
        '<select id="s"><option>one</option><option>two</option></select>'
    )
    script = r"""
main(async (page) => {
  await page.click("#e .te-input");
  await page.click("#b");
  assert.equal(await page.evaluate(() => document.activeElement.className), "te-input");
  await page.click("#s");
  await page.keyboard.press("Escape");
  assert.equal(await page.evaluate(() => document.activeElement.id), "s");
});
"""
    _run(bucket, tmp_path, body, {}, script)


def test_entry_submit_is_cancelable(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-entry id="e"></laceleaf-entry>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    document.getElementById("e").addEventListener("entry-submit", (ev) => {
      window.got = ev.detail.text;
      if (ev.detail.text === "keep") ev.preventDefault();
    });
  });
  await page.click("#e .te-input");
  await page.keyboard.type("keep");
  await page.keyboard.press("Enter");
  assert.equal(await page.evaluate(() => window.got), "keep");
  assert.equal(await page.inputValue("#e .te-input"), "keep");
  await page.keyboard.type("s");
  assert.equal(await page.inputValue("#e .te-input"), "keeps");
  await page.keyboard.press("Enter");
  assert.equal(await page.evaluate(() => window.got), "keeps");
  assert.equal(await page.inputValue("#e .te-input"), "");
});
"""
    _run(bucket, tmp_path, body, {}, script)


def test_filter_narrows_any_target_with_set_filter(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = (
        '<my-cards id="cards"></my-cards>'
        '<laceleaf-filter id="f" for="cards" key="tag" equals="budget">Budget</laceleaf-filter>'
        "<script>"
        "setTimeout(() => customElements.define('my-cards', class extends HTMLElement {"
        "  constructor() { super(); this.calls = []; }"
        "  setFilter(name, fn) { this.calls.push([typeof name, fn ? DATA.rows.filter(fn).map((r) => r.id) : null]); }"
        "  get shownCount() { return 7; }"
        "}), 100);"
        "</script>"
    )
    data = {"rows": [{"id": 1, "tag": "budget"}, {"id": 2, "tag": "quote"}, {"id": 3, "tag": "budget"}]}
    script = r"""
main(async (page) => {
  await page.waitForFunction(() => document.getElementById("cards").calls?.length === 1);
  await page.evaluate(() => {
    document.getElementById("f").addEventListener("filter-change", (e) => { window.change = e.detail; });
  });
  await page.click("#f .tf-button");
  await page.waitForFunction(() => window.change);
  assert.deepEqual(await page.evaluate(() => document.getElementById("cards").calls),
    [["symbol", null], ["symbol", [1, 3]]]);
  assert.deepEqual(await page.evaluate(() => window.change), { on: true, value: null, any: false, shown: 7 });
  await page.evaluate(() => document.getElementById("f").remove());
  assert.deepEqual(await page.evaluate(() => document.getElementById("cards").calls.at(-1)), ["symbol", null]);
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_inspector_switching_rows_drops_the_old_rows_draft(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-inspector id="i"></laceleaf-inspector><button id="after">after</button>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const i = document.getElementById("i");
    window.edits = [];
    i.addEventListener("field-edit", (e) => edits.push({ row: i.data.row_ref, ...e.detail }));
    i.data = { row_ref: "records:A", fields: [{ name: "note", value: "" }, { name: "tag", value: "" }] };
  });
  await page.click('#i tr[data-name="note"] .ti-value');
  await page.keyboard.type("for record A");
  await page.evaluate(() => {
    document.getElementById("i").data = {
      row_ref: "records:B", fields: [{ name: "note", value: "" }, { name: "tag", value: "" }],
    };
  });
  await page.keyboard.press("Tab");
  await page.keyboard.press("Tab");
  await page.evaluate(() => document.getElementById("after").focus());
  assert.deepEqual(await page.evaluate(() => edits), []);
  assert.equal(await page.inputValue('#i tr[data-name="note"] .ti-value'), "");

  // Typing in row B afterwards saves once, for row B.
  await page.click('#i tr[data-name="note"] .ti-value');
  await page.keyboard.type("for record B");
  await page.keyboard.press("Tab");
  await page.evaluate(() => document.getElementById("after").focus());
  assert.deepEqual(await page.evaluate(() => edits), [{ row: "records:B", name: "note", value: "for record B" }]);
});
"""
    _run(bucket, tmp_path, body, {}, script)
