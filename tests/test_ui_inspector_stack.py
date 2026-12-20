"""Headless-Chromium checks for <laceleaf-inspector> checkbox labels and `layout="stack"`, with laceleaf-ui.css and with
only laceleaf-base.css loaded: drive the boxes with mouse and keyboard, assert events, focus and bounding boxes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from ui_browser import needs_browser, run_browser, serve

import laceleaf

pytestmark = needs_browser

STYLESHEETS = ["laceleaf-ui.css", "laceleaf-base.css"]

# The host saves each edit and sets `data` again at once.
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

# Rectangles of each field's name, value box and sources cell, plus header and evidence visibility.
GEOMETRY = """() => {
  const rect = (el) => {
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { top: r.top, bottom: r.bottom, left: r.left, right: r.right, width: r.width, height: r.height };
  };
  const shown = (el) => Boolean(el) && el.getClientRects().length > 0 && el.getBoundingClientRect().height > 0;
  const fields = [...document.querySelectorAll("#i tr.ti-field")].map((tr) => ({
    name: tr.dataset.name,
    row: rect(tr),
    label: rect(tr.querySelector(".ti-name")),
    value: rect(tr.querySelector(".ti-value")),
    sources: shown(tr.querySelector(".ti-sources")) ? rect(tr.querySelector(".ti-sources")) : null,
  }));
  return {
    fields,
    head: shown(document.querySelector("#i thead")),
    evidence: shown(document.querySelector("#i .ti-evidence")),
  };
}"""

CITE = {
    "ref": "notes:3#text:4-10", "unit_ref": "notes:3", "found_in": "notes", "kind": "text_span",
    "location": {"start": 4, "end": 10, "field": "text"}, "quote": "harbor", "status": "located",
    "file": "notes.txt", "page": None, "surface": None, "text": "a harbor plan",
}


def _html(stylesheet: str, body: str, data: object) -> str:
    payload = json.dumps(data).replace("</", "<\\/")
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f'<link rel="stylesheet" href="/laceleaf/ui/{stylesheet}"><style>#i {{ width: 480px; }}</style></head><body>'
        f"<script>window.DATA = {payload};</script>{body}<script>{HOST}</script>"
        '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script></body></html>'
    )


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def _run(bucket: laceleaf.Bucket, tmp_path: Path, stylesheet: str, body: str, data: object, script: str) -> None:
    script = script.replace("FOCUS", FOCUS).replace("GEOMETRY", GEOMETRY)
    with serve(bucket, _html(stylesheet, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@pytest.mark.parametrize("stylesheet", STYLESHEETS)
def test_checkbox_label_text_toggles_and_emits_field_edit(bucket: laceleaf.Bucket, tmp_path: Path, stylesheet: str) -> None:
    body = '<laceleaf-inspector id="i"></laceleaf-inspector>'
    data = {"fields": [
        {"name": "title", "value": "Harbor plan"},
        {"name": "approved", "value": True, "type": "checkbox"},
        {"name": "public", "value": True, "type": "checkbox", "checkbox_label": "Shown on the site"},
        {"name": "locked", "value": True, "type": "checkbox", "readonly": True, "checkbox_label": "Locked"},
    ]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => host("i", DATA.fields));
  // Without a hint the box shows no text and is named by the field; with one, the text names it.
  assert.equal(await page.$eval('#i tr[data-name="approved"] label.ti-check', (l) => l.textContent), "");
  assert.equal(await page.$$eval('#i tr[data-name="approved"] .ti-check-text', (els) => els.length), 0);
  assert.equal(await page.$eval('#i tr[data-name="public"] .ti-check-text', (e) => e.textContent), "Shown on the site");
  assert.equal(await page.getByRole("checkbox", { name: "approved", exact: true }).count(), 1);
  assert.equal(await page.getByRole("checkbox", { name: "Shown on the site", exact: true }).count(), 1);
  assert.equal(await page.$eval('#i tr[data-name="public"] label.ti-check', (l) => l.control?.classList.contains("ti-value")), true);

  await page.click('#i tr[data-name="public"] .ti-check-text');
  assert.deepEqual(await page.evaluate(() => seen), [{ name: "public", value: false }]);
  assert.equal(await page.isChecked('#i tr[data-name="public"] .ti-value'), false);
  assert.deepEqual(await page.evaluate(FOCUS), { name: "public", tag: "INPUT", type: "checkbox" });
  assert.equal(await page.$eval('#i tr[data-name="public"]', (tr) => tr.getAttribute("aria-selected")), "true");
  assert.equal(await page.$eval('#i tr[data-name="public"] .ti-original', (o) => o.textContent), "edited was true");
  await page.click('#i tr[data-name="public"] .ti-check-text');
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "public", value: true });

  // A box without text still toggles when clicked.
  await page.click('#i tr[data-name="approved"] .ti-value');
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "approved", value: false });
  await page.click('#i tr[data-name="approved"] .ti-value');
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), { name: "approved", value: true });

  const before = await page.evaluate(() => seen.length);
  await page.click('#i tr[data-name="locked"] .ti-check-text', { force: true });
  assert.equal(await page.isChecked('#i tr[data-name="locked"] .ti-value'), true);
  assert.equal(await page.evaluate(() => seen.length), before);
});
"""
    _run(bucket, tmp_path, stylesheet, body, data, script)


@pytest.mark.parametrize("stylesheet", STYLESHEETS)
def test_stack_layout_puts_names_above_values_and_hides_empty_parts(
    bucket: laceleaf.Bucket, tmp_path: Path, stylesheet: str
) -> None:
    body = '<laceleaf-inspector id="i" layout="stack"></laceleaf-inspector>'
    data = {"fields": [
        {"name": "title", "value": "Harbor plan"},
        {"name": "count", "value": 3, "type": "number", "citations": [CITE]},
        {"name": "approved", "value": True, "type": "checkbox"},
        {"name": "summary", "value": "short", "type": "textarea"},
    ]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => host("i", DATA.fields));
  const g = await page.evaluate(GEOMETRY);
  assert.equal(g.head, false, "header hidden");
  assert.equal(g.evidence, false, "empty evidence hidden while the selected field has no citations");
  for (const f of g.fields) {
    assert.ok(f.value.top >= f.label.bottom - 1, `${f.name}: value below its name`);
    assert.ok(Math.abs(f.value.left - f.label.left) < 40, `${f.name}: value starts under its name`);
  }
  for (let k = 1; k < g.fields.length; k++) {
    assert.ok(g.fields[k].row.top >= g.fields[k - 1].row.bottom - 1, `${g.fields[k].name} sits under the field before`);
  }
  const by = Object.fromEntries(g.fields.map((f) => [f.name, f]));
  assert.equal(by.title.sources, null, "empty sources hidden");
  assert.equal(by.approved.sources, null);
  assert.ok(by.count.sources, "a cited field shows its sources");
  assert.ok(by.count.sources.top >= by.count.value.bottom - 1, "sources below the value");
  // A text box fills the width rather than a narrow table column.
  assert.ok(by.title.value.width > 400, `title box width ${by.title.value.width}`);

  await page.click('#i tr[data-name="count"] .ti-name');
  const g2 = await page.evaluate(GEOMETRY);
  assert.equal(g2.evidence, true, "evidence shown for a cited field");
  assert.equal(await page.$$eval("#i .ti-evidence .tc-item", (items) => items.length), 1);
});
"""
    _run(bucket, tmp_path, stylesheet, body, data, script)


@pytest.mark.parametrize("stylesheet", STYLESHEETS)
def test_stack_layout_typed_inputs_keyboard_and_edited_mark(bucket: laceleaf.Bucket, tmp_path: Path, stylesheet: str) -> None:
    body = '<laceleaf-inspector id="i" layout="stack"></laceleaf-inspector>'
    data = {"fields": [
        {"name": "first", "value": "a"},
        {"name": "approved", "value": True, "type": "checkbox", "checkbox_label": "Approved"},
        {"name": "count", "value": 1, "type": "number"},
        {"name": "status", "value": "open", "type": "select", "options": ["open", {"value": "closed", "label": "Closed"}]},
        {"name": "last", "value": "z"},
    ]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => host("i", DATA.fields));
  await page.click('#i tr[data-name="first"] .ti-value');
  await page.keyboard.press("End");
  await page.keyboard.type("b");
  await page.keyboard.press("Tab");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "approved", tag: "INPUT", type: "checkbox" });
  await page.keyboard.press("Space");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "approved", tag: "INPUT", type: "checkbox" });
  await page.keyboard.press("Tab");
  await page.keyboard.type("42");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(FOCUS), { name: "count", tag: "INPUT", type: "number" });
  await page.selectOption('#i tr[data-name="status"] .ti-value', "closed");
  await page.click('#i tr[data-name="approved"] .ti-check-text');
  assert.deepEqual(await page.evaluate(FOCUS), { name: "approved", tag: "INPUT", type: "checkbox" });
  assert.equal(await page.$eval('#i tr[data-name="approved"]', (tr) => tr.getAttribute("aria-selected")), "true");
  await page.fill('#i tr[data-name="last"] .ti-value', "zz");
  await page.keyboard.press("Escape");
  assert.equal(await page.inputValue('#i tr[data-name="last"] .ti-value'), "z");
  assert.deepEqual(await page.evaluate(() => seen), [
    { name: "first", value: "ab" },
    { name: "approved", value: false },
    { name: "count", value: 42 },
    { name: "status", value: "closed" },
    { name: "approved", value: true },
  ]);
  // The edited mark and the old value show under the box.
  const was = await page.$eval('#i tr[data-name="count"]', (tr) => {
    const o = tr.querySelector(".ti-original");
    const v = tr.querySelector(".ti-value").getBoundingClientRect();
    return { text: o.textContent, below: o.getBoundingClientRect().top >= v.bottom - 1, h: o.getBoundingClientRect().height };
  });
  assert.equal(was.text, "edited was 1");
  assert.ok(was.below && was.h > 0);
});
"""
    _run(bucket, tmp_path, stylesheet, body, data, script)


@pytest.mark.parametrize("stylesheet", STYLESHEETS)
def test_table_layout_is_unchanged(bucket: laceleaf.Bucket, tmp_path: Path, stylesheet: str) -> None:
    body = '<laceleaf-inspector id="i"></laceleaf-inspector>'
    data = {"fields": [
        {"name": "title", "value": "Harbor plan"},
        {"name": "count", "value": 3, "type": "number", "citations": [CITE]},
        {"name": "approved", "value": True, "type": "checkbox"},
    ]}
    script = r"""
main(async (page) => {
  await page.evaluate(() => host("i", DATA.fields));
  const g = await page.evaluate(GEOMETRY);
  assert.equal(g.head, true, "table header shown");
  assert.deepEqual(await page.$$eval("#i thead th", (ths) => ths.map((t) => t.textContent)), ["Field", "Value", "Sources"]);
  for (const f of g.fields) {
    assert.ok(f.value.left >= f.label.right - 1, `${f.name}: value to the right of its name`);
    assert.ok(f.value.top < f.label.bottom, `${f.name}: value on the same line as its name`);
    assert.ok(f.sources && f.sources.left >= f.value.right - 1, `${f.name}: sources column on the right`);
  }
  assert.equal(await page.$eval('#i tr[data-name="title"] .ti-sources', (e) => e.textContent), "none");
  assert.equal(await page.$eval('#i tr[data-name="count"] .ti-sources', (e) => e.textContent), "1");
  assert.equal(g.evidence, true, "evidence panel shown under the table");
});
"""
    _run(bucket, tmp_path, stylesheet, body, data, script)
