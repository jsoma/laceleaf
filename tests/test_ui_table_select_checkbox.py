"""Headless-Chromium checks for `data-select` checkboxes in <laceleaf-table>: a row checkbox that is that row's
selection, a group-header checkbox for its shown members, and a header checkbox for every shown row."""
from __future__ import annotations

from pathlib import Path

import pytest
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'
ROWS = [
    {"id": "a", "name": "Ana", "kind": "x", "g": "g1", "done": True},
    {"id": "b", "name": "Ben", "kind": "y", "g": "g1", "done": False},
    {"id": "c", "name": "Cy", "kind": "x", "g": "g2", "done": True},
    {"id": "d", "name": "Di", "kind": "y", "g": "g2", "done": False},
    {"id": "e", "name": "Ed", "kind": "x", "g": "g2", "done": False},
]
GROUPS = [{"id": "g1", "label": "One"}, {"id": "g2", "label": "Two"}]


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def _run(bucket: laceleaf.Bucket, tmp_path: Path, body: str, script: str) -> None:
    data = {"rows": ROWS, "groups": GROUPS}
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path)


def _table(selectable: str = 'selectable="many"', extra: str = "") -> str:
    return f"""<laceleaf-table id="t" key="id" {selectable} keys="m:mark" {extra}>
  <template data-part="head"><tr><th><input type="checkbox" class="all" data-select></th><th>Name</th>
    <th></th><th></th></tr></template>
  <template data-part="group"><tr><td><input type="checkbox" class="gbox" data-select></td>
    <td data-text="label"></td><td></td><td></td></tr></template>
  <template><tr>
    <td><input type="checkbox" class="box" data-select></td>
    <td data-text="name"></td>
    <td><input type="checkbox" class="done" data-checked="done"></td>
    <td><input type="checkbox" class="act" data-checked="done" data-action="toggle-done"></td>
  </tr></template>
</laceleaf-table>"""


SETUP = r"""
  await page.evaluate(() => {
    const t = document.getElementById("t");
    window.seen = [];
    for (const type of ["row-click", "select", "row-action"]) {
      t.addEventListener(type, (e) => seen.push([type, e.detail.action ?? null, [...(e.detail.keys || [])].sort().join("")]));
    }
    t.rows = DATA.rows;
  });
  const state = () => page.evaluate(() => {
    const t = document.getElementById("t");
    const all = t.querySelector("input.all");
    return {
      selected: [...t.selected].sort().join(""),
      boxes: [...t.querySelectorAll(".tt-row:not([hidden]) input.box")].map((b) => b.checked ? "1" : "0").join(""),
      all: all ? (all.indeterminate ? "some" : all.checked ? "all" : "none") : null,
    };
  });
  const take = () => page.evaluate(() => { const out = seen; window.seen = []; return out; });
  const box = (k) => `#t [data-key="${k}"] input.box`;
"""


def test_row_checkbox_adds_and_removes_without_replacing(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click(box("b"));
  assert.deepEqual(await state(), { selected: "b", boxes: "01000", all: "some" });
  assert.deepEqual(await take(), [["select", null, "b"]]);
  await page.click(box("d"));
  assert.deepEqual(await state(), { selected: "bd", boxes: "01010", all: "some" });
  assert.deepEqual(await take(), [["select", null, "bd"]]);
  await page.click(box("b"));
  assert.deepEqual(await state(), { selected: "d", boxes: "00010", all: "some" });
  assert.deepEqual(await take(), [["select", null, "d"]]);
});
"""
    _run(bucket, tmp_path, _table(), script)


def test_row_checkbox_follows_clicks_keys_and_code(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click('#t [data-key="a"] .tabulator-cell:nth-child(2)');
  assert.deepEqual(await state(), { selected: "a", boxes: "10000", all: "some" });
  await page.click('#t [data-key="c"] .tabulator-cell:nth-child(2)', { modifiers: ["Shift"] });
  assert.deepEqual(await state(), { selected: "abc", boxes: "11100", all: "some" });
  await page.click('#t [data-key="e"] .tabulator-cell:nth-child(2)', { modifiers: ["Control"] });
  assert.deepEqual(await state(), { selected: "abce", boxes: "11101", all: "some" });
  await page.keyboard.press("ArrowUp");
  assert.deepEqual(await state(), { selected: "d", boxes: "00010", all: "some" });
  await page.keyboard.press("Shift+ArrowDown");
  assert.deepEqual(await state(), { selected: "de", boxes: "00011", all: "some" });
  await page.keyboard.press("Space");
  assert.deepEqual(await state(), { selected: "d", boxes: "00010", all: "some" });
  await page.evaluate(() => document.getElementById("t").select(["a", "b", "c", "d", "e"]));
  assert.deepEqual(await state(), { selected: "abcde", boxes: "11111", all: "all" });
  await page.evaluate(() => document.getElementById("t").select([]));
  assert.deepEqual(await state(), { selected: "", boxes: "00000", all: "none" });
});
"""
    _run(bucket, tmp_path, _table(), script)


def test_shift_click_on_a_row_checkbox_sets_the_range_to_its_new_state(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click(box("e"));
  await page.click(box("a"));
  await take();
  await page.click(box("c"), { modifiers: ["Shift"] });
  // a..c are checked and e stays: a range from a checkbox adds to the selection
  assert.deepEqual(await state(), { selected: "abce", boxes: "11101", all: "some" });
  assert.deepEqual(await take(), [["select", null, "abce"]]);
  assert.equal(await page.evaluate(() => window.getSelection().toString()), "");
  await page.click(box("b"), { modifiers: ["Shift"] });
  // unchecking with Shift clears the range from the anchor (a) to b
  assert.deepEqual(await state(), { selected: "ce", boxes: "00101", all: "some" });
  assert.deepEqual(await take(), [["select", null, "ce"]]);
});
"""
    _run(bucket, tmp_path, _table(), script)


def test_space_on_a_focused_row_checkbox_toggles_and_letter_keys_reach_the_table(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click(box("a"));
  await take();
  await page.focus(box("c"));
  await page.keyboard.press("Space");
  assert.deepEqual(await state(), { selected: "ac", boxes: "10100", all: "some" });
  assert.deepEqual(await take(), [["select", null, "ac"]]);
  assert.equal(await page.evaluate(() => document.activeElement.className), "box");
  await page.keyboard.press("m");
  assert.deepEqual(await take(), [["row-action", "mark", "ac"]]);
  await page.keyboard.press("ArrowDown");
  assert.deepEqual(await state(), { selected: "ac", boxes: "10100", all: "some" });
});
"""
    _run(bucket, tmp_path, _table(), script)


def test_redraw_and_filters_keep_checkboxes_in_step(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click(box("a"));
  await page.click(box("b"));
  await page.click(box("d"));
  await page.evaluate(() => { const t = document.getElementById("t"); t.rows = [...DATA.rows]; });
  assert.deepEqual(await state(), { selected: "abd", boxes: "11010", all: "some" });
  await page.evaluate(() => { const t = document.getElementById("t"); t.draw(DATA.rows.filter((r) => r.id !== "b")); });
  assert.deepEqual(await state(), { selected: "ad", boxes: "1010", all: "some" });
  await take();
  await page.evaluate(() => document.getElementById("t").setFilter("kind", (r) => r.kind === "x"));
  // d is hidden, so it leaves the selection; the shown rows are a, c, e
  assert.deepEqual(await state(), { selected: "a", boxes: "100", all: "some" });
  assert.deepEqual(await take(), [["select", null, "a"]]);
  await page.click("#t input.all");
  assert.deepEqual(await state(), { selected: "ace", boxes: "111", all: "all" });
  assert.deepEqual(await take(), [["select", null, "ace"]]);
  await page.evaluate(() => document.getElementById("t").setFilter("kind", null));
  assert.deepEqual(await state(), { selected: "ace", boxes: "1101", all: "some" });
  await page.evaluate(() => document.getElementById("t").setFilter("kind", (r) => r.kind === "y"));
  assert.deepEqual(await state(), { selected: "", boxes: "0", all: "none" });
  await page.evaluate(() => document.getElementById("t").setFilter("kind", (r) => r.kind === "z"));
  assert.deepEqual(await state(), { selected: "", boxes: "", all: "none" });
});
"""
    _run(bucket, tmp_path, _table(), script)


def test_header_checkbox_selects_and_clears_every_shown_row(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click(box("c"));
  await take();
  assert.deepEqual(await state(), { selected: "c", boxes: "00100", all: "some" });
  await page.click("#t input.all");
  assert.deepEqual(await state(), { selected: "abcde", boxes: "11111", all: "all" });
  assert.deepEqual(await take(), [["select", null, "abcde"]]);
  await page.click("#t input.all");
  assert.deepEqual(await state(), { selected: "", boxes: "00000", all: "none" });
  assert.deepEqual(await take(), [["select", null, ""]]);
});
"""
    _run(bucket, tmp_path, _table(), script)


def test_group_header_checkbox_covers_its_shown_members(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
  await page.evaluate(() => { document.getElementById("t").groups = DATA.groups; });
""" + SETUP + r"""
  const gbox = (g) => page.evaluate((g) => {
    const b = document.querySelector(`#t [data-key="group:${g}"] input.gbox`);
    return b.indeterminate ? "some" : b.checked ? "all" : "none";
  }, g);
  await page.click(box("a"));
  await take();
  assert.equal(await gbox("g1"), "some");
  await page.click('#t [data-key="group:g2"] input.gbox');
  assert.deepEqual(await state(), { selected: "acde", boxes: "10111", all: "some" });
  assert.equal(await gbox("g2"), "all");
  const events = await take();
  assert.deepEqual(events, [["select", null, "acde"]]);
  await page.evaluate(() => document.getElementById("t").setFilter("kind", (r) => r.kind === "x"));
  assert.equal(await gbox("g2"), "all");
  await page.click('#t [data-key="group:g2"] input.gbox');
  assert.deepEqual(await state(), { selected: "a", boxes: "100", all: "some" });
});
"""
    _run(bucket, tmp_path, _table(extra='group-by="g"'), script)


def test_single_select_row_checkbox_replaces_the_selection(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  await page.click(box("a"));
  await page.click(box("c"));
  assert.deepEqual(await state(), { selected: "c", boxes: "00100", all: "some" });
  await page.click(box("c"));
  assert.deepEqual(await state(), { selected: "", boxes: "00000", all: "none" });
  assert.deepEqual(await take(), [["select", null, "a"], ["select", null, "c"], ["select", null, ""]]);
  // the header checkbox only selects all with selectable="many"
  await page.click("#t input.all");
  assert.deepEqual(await state(), { selected: "", boxes: "00000", all: "none" });
  assert.deepEqual(await take(), []);
});
"""
    _run(bucket, tmp_path, _table(selectable="selectable"), script)


def test_data_checked_and_data_action_checkboxes_are_unchanged(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + SETUP + r"""
  const bound = () => page.$$eval("#t .tt-row", (trs) => trs.map((tr) =>
    (tr.querySelector("input.done").checked ? "1" : "0") + (tr.querySelector("input.act").checked ? "1" : "0")).join(" "));
  assert.equal(await bound(), "11 00 11 00 00");
  await page.click('#t [data-key="b"] input.done');
  await page.click('#t [data-key="d"] input.act');
  assert.deepEqual(await take(), [["row-action", "toggle-done", "d"]]);
  assert.equal(await page.evaluate(() => document.querySelector('#t [data-key="d"] input.act').checked), true);
  assert.deepEqual(await state(), { selected: "", boxes: "00000", all: "none" });
  await page.click(box("a"));
  await page.evaluate(() => { const t = document.getElementById("t"); t.rows = [...DATA.rows]; });
  assert.equal(await bound(), "11 00 11 00 00");
  assert.deepEqual(await state(), { selected: "a", boxes: "10000", all: "some" });
});
"""
    _run(bucket, tmp_path, _table(), script)


def test_virtual_scroll_keeps_data_select_checkboxes_checked(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = """<laceleaf-table id="t" key="id" selectable="many">
  <template data-part="head"><tr><th><input type="checkbox" class="all" data-select></th><th>Name</th></tr></template>
  <template><tr><td><input type="checkbox" class="box" data-select></td><td data-text="name"></td></tr></template>
</laceleaf-table>"""
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const t = document.getElementById("t");
    const rows = Array.from({ length: 120 }, (_, i) => ({ id: "r" + i, name: "Row " + i }));
    t.configure({ rows, height: "160px" });
  });
  await page.click("#t input.all");
  await page.evaluate(() => document.getElementById("t").scrollToRow("r110"));
  await page.waitForSelector('#t [data-key="r110"] input.box');
  const r110 = await page.$eval('#t [data-key="r110"]', (el) => ({
    aria: el.getAttribute("aria-selected"),
    checked: el.querySelector("input.box").checked,
    indeterminate: el.querySelector("input.box").indeterminate,
  }));
  assert.deepEqual(r110, { aria: "true", checked: true, indeterminate: false });
});
"""
    _run(bucket, tmp_path, body, script)
