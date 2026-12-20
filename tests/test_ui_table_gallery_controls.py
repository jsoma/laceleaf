"""Headless-Chromium checks for controls inside <laceleaf-table> rows, `data-value`, `shownRows`, and filtering a
<laceleaf-gallery> with <laceleaf-filter>."""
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
ROWS = [
    {"id": "a", "name": "Ana", "status": "open", "note": "first", "choices": ["x", "y", "z"], "pick": "y"},
    {"id": "b", "name": "Ben", "status": "done", "note": "second", "choices": ["x", "y", "z"], "pick": "z"},
    {"id": "c", "name": "Cy", "status": "open", "note": "third", "choices": ["x", "y", "z"], "pick": "x"},
]
ITEMS = [
    {"key": "p1", "src": PNG, "label": "Page 1", "kind": "scan", "keep": True},
    {"key": "p2", "src": PNG, "label": "Page 2", "kind": "text", "keep": True},
    {"key": "p3", "src": PNG, "label": "Page 3", "kind": "scan", "keep": False},
    {"key": "p4", "src": PNG, "label": "Page 4", "kind": "scan", "keep": True},
]


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def _run(bucket: laceleaf.Bucket, tmp_path: Path, body: str, script: str) -> None:
    data = {"rows": ROWS, "items": ITEMS}
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path)


TABLE = """<laceleaf-table id="t" key="id" selectable>
  <template><tr>
    <td data-text="name"></td>
    <td><select class="status" data-value="status">
      <option value="open">open</option><option value="done">done</option><option value="later">later</option>
    </select></td>
    <td><select class="pick" data-value="pick"><option data-each="choices" data-text="." data-attr="value:."></option></select></td>
    <td><input class="note" data-value="note"></td>
    <td data-action="edit"><select class="inner"><option>one</option><option>two</option></select></td>
  </tr></template>
</laceleaf-table>"""

TABLE_SETUP = r"""
  await page.evaluate(() => {
    const t = document.getElementById("t");
    window.seen = [];
    for (const type of ["row-click", "select", "row-action"]) t.addEventListener(type, (e) => seen.push([type, e.detail.action ?? null]));
    t.rows = DATA.rows;
  });
"""


def test_arrow_keys_in_a_row_select_belong_to_the_select(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + TABLE_SETUP + r"""
  await page.focus('#t [data-key="a"] select.status');
  await page.keyboard.press("ArrowDown");
  const state = await page.evaluate(() => ({
    value: document.querySelector('#t [data-key="a"] select.status').value,
    active: document.activeElement.className,
    selected: [...document.getElementById("t").selected],
  }));
  assert.deepEqual(state, { value: "done", active: "status", selected: [] });
  await page.keyboard.press("End");
  assert.equal(await page.evaluate(() => document.activeElement.className), "status");
  assert.deepEqual(await page.evaluate(() => [...document.getElementById("t").selected]), []);
  assert.deepEqual(await page.evaluate(() => seen), []);
});
"""
    _run(bucket, tmp_path, TABLE, script)


def test_clicking_a_select_inside_a_data_action_cell_does_not_fire_the_action(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + TABLE_SETUP + r"""
  await page.click('#t [data-key="b"] select.inner');
  await page.keyboard.press("Escape");
  assert.deepEqual(await page.evaluate(() => seen), []);
  // a click on the cell itself, outside the select, still fires it
  await page.locator('#t [data-key="b"] [data-action]').click({ position: { x: 1, y: 1 } });
  assert.deepEqual(await page.evaluate(() => seen), [["row-action", "edit"]]);
});
"""
    _run(bucket, tmp_path, TABLE, script)


def test_data_value_sets_select_and_input_values(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + TABLE_SETUP + r"""
  const values = await page.$$eval("#t .tt-row", (trs) => trs.map((tr) => [
    tr.querySelector("select.status").value, tr.querySelector("select.pick").value, tr.querySelector("input.note").value,
    tr.querySelector("input.note").hasAttribute("value"),
  ]));
  assert.deepEqual(values, [["open", "y", "first", false], ["done", "z", "second", false], ["open", "x", "third", false]]);
});
"""
    _run(bucket, tmp_path, TABLE, script)


def test_shown_rows_lists_rows_the_filters_leave(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
""" + TABLE_SETUP + r"""
  const out = await page.evaluate(() => {
    const t = document.getElementById("t");
    const all = t.shownRows.map((r) => r.id);
    t.setFilter("open", (r) => r.status === "open");
    const open = t.shownRows.map((r) => r.id);
    t.filter = (r) => r.id !== "a";
    const both = t.shownRows.map((r) => r.id);
    return { all, open, both, count: t.shownCount, same: t.shownRows[0] === t.rows[2] };
  });
  assert.deepEqual(out, { all: ["a", "b", "c"], open: ["a", "c"], both: ["c"], count: 1, same: true });
});
"""
    _run(bucket, tmp_path, TABLE, script)


def test_home_end_keys_enter_action_and_input_caret(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = TABLE.replace('selectable>', 'selectable keys="Enter:open">')
    script = r"""
main(async (page) => {
""" + TABLE_SETUP + r"""
  await page.click('#t [data-key="b"] .tabulator-cell:first-child');
  await page.evaluate(() => { seen.length = 0; });
  await page.keyboard.press("End");
  assert.deepEqual(await page.evaluate(() => [...document.getElementById("t").selected]), ["c"]);
  await page.keyboard.press("Home");
  assert.deepEqual(await page.evaluate(() => [...document.getElementById("t").selected]), ["a"]);
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(() => seen.at(-1)), ["row-action", "open"]);
  // Home/End inside an <input> moves the caret without changing row selection
  await page.focus('#t [data-key="a"] input.note');
  await page.keyboard.press("End");
  const endPos = await page.$eval('#t [data-key="a"] input.note', (el) => el.selectionStart);
  await page.keyboard.press("Home");
  const startPos = await page.$eval('#t [data-key="a"] input.note', (el) => el.selectionStart);
  assert.equal(endPos, 5);
  assert.equal(startPos, 0);
  assert.deepEqual(await page.evaluate(() => [...document.getElementById("t").selected]), ["a"]);
});
"""
    _run(bucket, tmp_path, body, script)


def test_inplace_mutation_layer_cascade_badges_escape_and_basic_scroll(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = """<link rel="stylesheet" href="/laceleaf/ui/tabulator.min.css">
    <style>#basic { max-height: 90px; overflow: auto; }</style>
    <div id="slot1"><laceleaf-table id="grid" selectable></laceleaf-table></div>
    <div id="slot2"></div>
    <laceleaf-table id="basic" key="id"><template><tr data-show="vis"><td data-text="name"></td></tr></template></laceleaf-table>
    <laceleaf-table id="grp" key="id" selectable group-by="g">
      <template data-part="group"><tr><td><span class="glbl" data-text="label"></span></td></tr></template>
      <template><tr><td data-text="name"></td></tr></template>
    </laceleaf-table>"""
    script = r"""
main(async (page) => {
  const res = await page.evaluate(() => {
    const g = document.getElementById("grid");
    // Empty initial mount then populate -> columns resize from sample rows + independent badges
    g.configure({
      keyCol: "id",
      columns: [
        { key: "loc", label: "Location", headerMenu: [{ label: "Filter", action: "filter" }], badge: { populating: true, generated: true, title: "AI extracted" } },
        { key: "note", label: "Note", badge: { generated: true, action: "edit-col", title: "Edit formula" } },
      ],
      rows: [],
    });
    const rows = [{ id: 1, loc: { lat: 10.0, lon: 20.0 }, note: "A very long note value for width sizing" }];
    g.rows = rows;
    const beforeLoc = g.querySelector('[data-key="1"] .tabulator-cell').textContent;
    // In-place nested Point mutation on same object ref triggers reformat
    rows[0].loc.lat = 40.7128;
    g.rows = rows;
    const afterLoc = g.querySelector('[data-key="1"] .tabulator-cell').textContent;

    const locCol = g.querySelector('[data-col="loc"]');
    const noteCol = g.querySelector('[data-col="note"]');
    const badges = {
      populating: locCol.querySelector(".col-badge")?.textContent,
      spanBoltTag: locCol.querySelector(".col-bolt")?.localName,
      spanBoltRole: locCol.querySelector(".col-bolt")?.getAttribute("role"),
      spanBoltAria: locCol.querySelector(".col-bolt")?.getAttribute("aria-label"),
      btnBoltTag: noteCol.querySelector(".col-bolt")?.localName,
      btnBoltAria: noteCol.querySelector(".col-bolt")?.getAttribute("aria-label"),
    };

    // Synchronous reparent preserves Tabulator instance
    const tabBefore = g.tabulator;
    document.getElementById("slot2").append(g);

    // Basic-mode scrollToRow scrolls host container + <tr data-show> false -> true unhides cleanly
    const b = document.getElementById("basic");
    const bRows = Array.from({ length: 30 }, (_, i) => ({ id: i, name: "Item " + i, vis: i !== 0 }));
    b.rows = bRows;
    const hiddenBefore = b.querySelector('[data-key="0"]').hidden;
    bRows[0] = { id: 0, name: "Item 0 shown", vis: true };
    b.rows = bRows;
    const row0After = { hidden: b.querySelector('[data-key="0"]').hidden, text: b.querySelector('[data-key="0"] .tabulator-cell').textContent };
    const scrollBefore = b.scrollTop;
    b.scrollToRow(25);
    const scrollAfter = b.scrollTop;

    // Group cascade layer + renaming a group label with unchanged group IDs refreshes header text
    const grp = document.getElementById("grp");
    grp.draw([{ id: 1, g: "a", name: "One" }], [{ id: "a", label: "Alpha" }]);
    const gEl = grp.querySelector('[data-key="group:a"]');
    const spanColor = getComputedStyle(gEl.querySelector("span.glbl")).color;
    const unselectedBg = getComputedStyle(gEl).backgroundColor;
    grp.select([1]);
    const selectedBg = getComputedStyle(gEl).backgroundColor;
    grp.groups = [{ id: "a", label: "Alpha Renamed" }];
    const renamedGroupLabel = grp.querySelector('[data-key="group:a"] span.glbl').textContent;

    return { beforeLoc, afterLoc, badges, sameTab: g.tabulator === tabBefore, hiddenBefore, row0After, scrollBefore, scrollAfter, spanColor, unselectedBg, selectedBg, renamedGroupLabel };
  });
  await page.waitForTimeout(20);
  assert.equal(await page.evaluate(() => Boolean(document.getElementById("grid").tabulator)), true);
  assert.equal(res.sameTab, true);
  assert.equal(res.hiddenBefore, true);
  assert.deepEqual(res.row0After, { hidden: false, text: "Item 0 shown" });
  assert.equal(res.renamedGroupLabel, "Alpha Renamed");
  assert.equal(res.beforeLoc, "10.0000, 20.0000");
  assert.equal(res.afterLoc, "40.7128, 20.0000");
  assert.deepEqual(res.badges, {
    populating: "Populating\u2026",
    spanBoltTag: "span",
    spanBoltRole: "img",
    spanBoltAria: "AI extracted",
    btnBoltTag: "button",
    btnBoltAria: "Edit formula",
  });
  assert.ok(res.scrollAfter > res.scrollBefore, `expected basic-mode scroll: ${res.scrollBefore} -> ${res.scrollAfter}`);
  assert.notEqual(res.spanColor, "rgb(221, 0, 0)");
  assert.notEqual(res.selectedBg, res.unselectedBg);

  // Escape closes an open headerMenu immediately
  await page.click('#grid [data-col="loc"] .tabulator-header-popup-button');
  await page.waitForSelector(".tabulator-menu");
  await page.keyboard.press("Escape");
  assert.equal(await page.evaluate(() => Boolean(document.querySelector(".tabulator-menu"))), false);
});
"""
    _run(bucket, tmp_path, body, script)


GALLERY_FILTERS = """
<laceleaf-filter id="f-scan" for="g" key="kind" equals="scan">Scans</laceleaf-filter>
<laceleaf-filter id="f-keep" for="g" key="keep">Kept</laceleaf-filter>
"""

GALLERY_SCRIPT = r"""
main(async (page) => {
  await page.evaluate(() => {
    window.shown = [];
    document.addEventListener("filter-change", (e) => shown.push(e.detail.shown));
    const g = document.getElementById("g");
    g.items = DATA.items;
    g.selected = "p3";
  });
  const visible = () => page.$$eval("#g .laceleaf-gallery-item", (els) => els.filter((el) => !el.hidden && el.offsetParent !== null).map((el) => el.dataset.key));
  assert.deepEqual(await visible(), ["p1", "p2", "p3", "p4"]);
  await page.click("#f-scan button");
  await page.waitForFunction(() => shown.length === 1);
  assert.deepEqual(await visible(), ["p1", "p3", "p4"]);
  assert.equal(await page.$eval("#g", (g) => g.shownCount), 3);
  await page.click("#f-keep button");
  await page.waitForFunction(() => shown.length === 2);
  assert.deepEqual(await visible(), ["p1", "p4"]);
  assert.deepEqual(await page.evaluate(() => shown), [3, 2]);
  // the selected item was filtered out, so nothing is selected
  assert.equal(await page.$eval("#g", (g) => g.selected), null);
  // filters stay in force when the items are set again
  await page.evaluate(() => { document.getElementById("g").items = DATA.items.slice(); });
  assert.deepEqual(await visible(), ["p1", "p4"]);
  // arrow keys skip hidden tiles
  await page.focus('#g .laceleaf-gallery-item[data-key="p1"]');
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.evaluate(() => document.activeElement.dataset.key), "p4");
  await page.click("#f-scan button");
  await page.waitForFunction(() => shown.length === 3);
  assert.deepEqual(await visible(), ["p1", "p2", "p4"]);
  assert.equal(await page.$eval("#g", (g) => g.shownCount), 3);
  await page.evaluate(() => document.getElementById("g").setFilter("x", null));
});
"""


def test_laceleaf_filter_narrows_an_untemplated_gallery(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    _run(bucket, tmp_path, GALLERY_FILTERS + '<laceleaf-gallery id="g"></laceleaf-gallery>', GALLERY_SCRIPT)


def test_laceleaf_filter_narrows_a_templated_gallery(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = GALLERY_FILTERS + """<laceleaf-gallery id="g">
  <template><div class="card"><span data-text="label"></span><input type="checkbox" data-checked="keep"></div></template>
</laceleaf-gallery>"""
    _run(bucket, tmp_path, body, GALLERY_SCRIPT)


def test_letter_shortcuts_reach_the_table_from_a_row_checkbox(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = """<laceleaf-table id="t" key="id" selectable="many" keys="u:untag a:accept">
  <template><tr><td data-text="name"></td><td><input type="checkbox" class="pick"></td></tr></template>
</laceleaf-table>"""
    script = r"""
main(async (page) => {
""" + TABLE_SETUP + r"""
  await page.click('#t [data-key="b"] input.pick');
  assert.equal(await page.$eval('#t [data-key="b"] input.pick', (el) => el.checked), true);
  await page.keyboard.press("u");
  const action = await page.evaluate(() => seen.at(-1));
  assert.deepEqual(action, ["row-action", "untag"]);
  assert.deepEqual(await page.evaluate(() => window.lastKeys), ["b"]);
  await page.evaluate(() => { seen.length = 0; document.getElementById("t").select([]); });
  await page.keyboard.press(" ");
  const state = await page.evaluate(() => ({
    checked: document.querySelector('#t [data-key="b"] input.pick').checked,
    active: document.activeElement.className,
    selected: [...document.getElementById("t").selected],
    seen,
  }));
  assert.deepEqual(state, { checked: false, active: "pick", selected: [], seen: [] });
  await page.keyboard.press("ArrowDown");
  assert.equal(await page.evaluate(() => document.activeElement.className), "pick");
  assert.deepEqual(await page.evaluate(() => seen), []);
});
"""
    _run(bucket, tmp_path, body, script.replace(
        "t.rows = DATA.rows;",
        't.addEventListener("row-action", (e) => { window.lastKeys = e.detail.keys; }); t.rows = DATA.rows;',
    ))


SHOW_GALLERY = """<laceleaf-filter id="f-scan" for="g" key="kind" equals="scan">Scans</laceleaf-filter>
<laceleaf-gallery id="g"><template><article data-show="keep" data-text="label"></article></template></laceleaf-gallery>"""


def test_template_data_show_on_the_tile_root_hides_it_with_no_filter(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-gallery id="g"><template><article data-show="keep" data-text="label"></article></template></laceleaf-gallery>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => { document.getElementById("g").items = DATA.items.slice(1, 3); });
  const tiles = await page.$$eval("#g .laceleaf-gallery-item", (els) => els.map((el) => [el.dataset.key, el.hidden, el.offsetParent !== null]));
  assert.deepEqual(tiles, [["p2", false, true], ["p3", true, false]]);
  assert.equal(await page.$eval("#g", (g) => g.shownCount), 1);
});
"""
    _run(bucket, tmp_path, body, script)


def test_clearing_a_filter_keeps_template_hidden_tiles_hidden(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    window.shown = [];
    document.addEventListener("filter-change", (e) => shown.push(e.detail.shown));
    document.getElementById("g").items = DATA.items;
  });
  const visible = () => page.$$eval("#g .laceleaf-gallery-item", (els) => els.filter((el) => !el.hidden && el.offsetParent !== null).map((el) => el.dataset.key));
  // p3 has keep=false, so the template hides it
  assert.deepEqual(await visible(), ["p1", "p2", "p4"]);
  assert.equal(await page.$eval("#g", (g) => g.shownCount), 3);
  await page.click("#f-scan button");
  await page.waitForFunction(() => shown.length === 1);
  assert.deepEqual(await visible(), ["p1", "p4"]);
  await page.click("#f-scan button");
  await page.waitForFunction(() => shown.length === 2);
  assert.deepEqual(await visible(), ["p1", "p2", "p4"]);
  assert.deepEqual(await page.evaluate(() => shown), [2, 3]);
  // arrow keys skip the template-hidden tile
  await page.focus('#g .laceleaf-gallery-item[data-key="p2"]');
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.evaluate(() => document.activeElement.dataset.key), "p4");
});
"""
    _run(bucket, tmp_path, SHOW_GALLERY, script)


def test_gallery_refresh_keeps_unchanged_tiles_focus_and_scroll(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    items = [{"key": f"k{i}", "src": PNG, "label": f"Tile {i}"} for i in range(80)]
    body = '<div id="box" style="height:300px;overflow:auto;width:400px"><laceleaf-gallery id="g"></laceleaf-gallery></div>'
    script = r"""
main(async (page) => {
  const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const r = await page.evaluate(async (frameSrc) => {
    const frame = eval(frameSrc);
    const g = document.getElementById("g"), box = document.getElementById("box");
    g.items = DATA.items;
    await frame();
    const t40 = g.querySelector('[data-key="k40"]'), t41 = g.querySelector('[data-key="k41"]');
    box.scrollTop = t40.offsetTop; t40.focus();
    const top = box.scrollTop;
    // A refresh: same data in new objects, k41 relabelled, k3 removed, k79 moved to the front.
    const next = DATA.items.map((x) => ({ ...x })).filter((x) => x.key !== "k3");
    next.find((x) => x.key === "k41").label = "Tile 41 (edited)";
    next.unshift(next.pop());
    g.items = next;
    await frame();
    return {
      same40: g.querySelector('[data-key="k40"]') === t40,
      focus40: document.activeElement === t40,
      scrollKept: Math.abs(box.scrollTop - top) <= t40.offsetHeight,
      new41: g.querySelector('[data-key="k41"]') !== t41,
      label41: g.querySelector('[data-key="k41"] .laceleaf-gallery-label').textContent,
      gone3: g.querySelector('[data-key="k3"]') === null,
      order: [...g.querySelectorAll(".laceleaf-gallery-item")].slice(0, 2).map((t) => t.dataset.key),
      indexes: [...g.querySelectorAll(".laceleaf-gallery-item")].every((t, i) => t.dataset.index === String(i)),
      count: g.querySelectorAll(".laceleaf-gallery-item").length,
    };
  }, frame.toString());
  assert.deepEqual(r, {
    same40: true, focus40: true, scrollKept: true, new41: true, label41: "Tile 41 (edited)", gone3: true,
    order: ["k79", "k0"], indexes: true, count: 79,
  });
});
"""
    data = {"items": items}
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path)


def test_gallery_refresh_after_a_template_edit_redraws_every_tile_and_a_moved_tile_keeps_focus(
    bucket: laceleaf.Bucket, tmp_path: Path,
) -> None:
    body = '<laceleaf-gallery id="g"><template><div class="t">First</div></template></laceleaf-gallery>'
    script = r"""
main(async (page) => {
  const r = await page.evaluate(async () => {
    const g = document.getElementById("g");
    const keys = (ks) => ks.map((k) => ({ key: k }));
    g.items = keys(["a", "b", "c"]);
    g.querySelector(":scope > template").innerHTML = '<div class="t">Second</div>';
    g.items = keys(["a", "b", "c", "d"]);
    const texts = [...g.querySelectorAll(".t")].map((t) => t.textContent);
    const c = g.querySelector('[data-key="c"]');
    c.tabIndex = 0; c.focus();
    g.items = keys(["c", "a", "b", "d"]);
    return { texts, sameC: g.querySelector('[data-key="c"]') === c, focusC: document.activeElement === c,
             order: [...g.querySelectorAll(".laceleaf-gallery-item")].map((t) => t.dataset.key) };
  });
  assert.deepEqual(r, { texts: ["Second", "Second", "Second", "Second"], sameC: true, focusC: true, order: ["c", "a", "b", "d"] });
});
"""
    data = {}
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path)


def test_gallery_boxes_emit_box_select_align_to_letterboxed_image_and_avoid_nested_buttons(
    bucket: laceleaf.Bucket, tmp_path: Path,
) -> None:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (160, 90), (220, 210, 200)).save(buf, format="PNG")
    wide_png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    body = '<div style="width:420px"><laceleaf-gallery id="g"></laceleaf-gallery></div>'
    items = [
        {
            "key": "f1",
            "src": wide_png,
            "label": "0:03",
            "boxes": [
                {"id": "det1", "x0": 0.1, "y0": 0.2, "x1": 0.35, "y1": 0.7, "label": "Alice", "group": "c1", "active": True},
                {"id": "det2", "x0": 0.6, "y0": 0.25, "x1": 0.85, "y1": 0.75, "group": "c2"},
                {"id": "bad", "x0": 0.5, "y0": 0.5, "x1": 0.5, "y1": 0.8},
            ],
        },
        {"key": "f2", "src": wide_png, "label": "0:06"},
    ]
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const g = document.getElementById("g");
    window.events = [];
    g.addEventListener("item-select", (e) => events.push(["item-select", e.detail.key, e.detail.index]));
    g.addEventListener("box-select", (e) => events.push(["box-select", e.detail.key, e.detail.index, e.detail.boxIndex, e.detail.box.id, e.detail.box.group]));
    g.items = DATA.items;
  });
  await page.waitForFunction(() => {
    const img = document.querySelector('#g [data-key="f1"] img');
    const ov = document.querySelector('#g [data-key="f1"] .laceleaf-gallery-boxes');
    return img && img.complete && img.naturalWidth === 160 && ov && ov.getBoundingClientRect().height > 10;
  });
  await page.waitForTimeout(100);

  const dom = await page.evaluate(() => {
    const f1 = document.querySelector('#g [data-key="f1"]');
    const f2 = document.querySelector('#g [data-key="f2"]');
    const frame = f1.querySelector(".laceleaf-gallery-frame").getBoundingClientRect();
    const ov = f1.querySelector(".laceleaf-gallery-boxes").getBoundingClientRect();
    const b0 = f1.querySelectorAll(".laceleaf-gallery-box")[0];
    const b1 = f1.querySelectorAll(".laceleaf-gallery-box")[1];
    const r0 = b0.getBoundingClientRect();
    return {
      listRole: document.querySelector("#g .laceleaf-gallery-list").getAttribute("role"),
      f1Tag: f1.localName,
      f1Role: f1.getAttribute("role"),
      f1AriaLabel: f1.getAttribute("aria-label"),
      f2Tag: f2.localName,
      f2Role: f2.getAttribute("role"),
      hasNestedButton: Boolean(f1.querySelector("button button")),
      boxCount: f1.querySelectorAll(".laceleaf-gallery-box").length,
      b0Active: b0.hasAttribute("data-active"),
      b0Label: b0.querySelector(".laceleaf-gallery-box-label")?.textContent || "",
      b1Group: b1.dataset.group,
      b1Id: b1.dataset.boxId,
      frameRatio: frame.width / frame.height,
      ovRatio: ov.width / ov.height,
      ovCenteredY: Math.abs((ov.top - frame.top) - (frame.bottom - ov.bottom)),
      boxRelX0: (r0.left - ov.left) / ov.width,
      boxRelY0: (r0.top - ov.top) / ov.height,
      boxRelW: r0.width / ov.width,
      boxRelH: r0.height / ov.height,
    };
  });
  assert.equal(dom.listRole, null);
  assert.equal(dom.f1Tag, "div");
  assert.equal(dom.f1Role, "group");
  assert.equal(dom.f1AriaLabel, "0:03");
  assert.equal(dom.f2Tag, "button");
  assert.equal(dom.f2Role, null);
  assert.equal(dom.hasNestedButton, false);
  assert.equal(dom.boxCount, 2);
  assert.equal(dom.b0Active, true);
  assert.equal(dom.b0Label, "Alice");
  assert.equal(dom.b1Group, "c2");
  assert.equal(dom.b1Id, "det2");
  // Overlay fits the 16:9 drawn image inside the 4:3 frame, centered vertically.
  assert.ok(Math.abs(dom.ovRatio - 16 / 9) < 0.05, JSON.stringify(dom));
  assert.ok(dom.ovCenteredY < 2, JSON.stringify(dom));
  assert.ok(Math.abs(dom.boxRelX0 - 0.1) < 0.02, JSON.stringify(dom));
  assert.ok(Math.abs(dom.boxRelY0 - 0.2) < 0.02, JSON.stringify(dom));
  assert.ok(Math.abs(dom.boxRelW - 0.25) < 0.02, JSON.stringify(dom));
  assert.ok(Math.abs(dom.boxRelH - 0.5) < 0.02, JSON.stringify(dom));

  // Click second box -> box-select only, no item-select.
  await page.click('#g [data-key="f1"] .laceleaf-gallery-box[data-box-id="det2"]');
  // Keyboard Enter on first box -> box-select only, no item-select.
  await page.focus('#g [data-key="f1"] .laceleaf-gallery-box[data-box-id="det1"]');
  await page.keyboard.press("Enter");
  // Click label area outside boxes -> item-select still fires.
  await page.click('#g [data-key="f1"] .laceleaf-gallery-label');
  // Strip layout keeps box tile width equal to default button tile width (132px).
  await page.evaluate(() => { document.getElementById("g").layout = "strip"; });
  await page.waitForTimeout(50);
  const stripWidths = await page.evaluate(() => [
    Math.round(document.querySelector('#g [data-key="f1"]').getBoundingClientRect().width),
    Math.round(document.querySelector('#g [data-key="f2"]').getBoundingClientRect().width),
  ]);
  assert.deepEqual(stripWidths, [132, 132]);
  assert.deepEqual(await page.evaluate(() => events), [
    ["box-select", "f1", 0, 1, "det2", "c2"],
    ["box-select", "f1", 0, 0, "det1", "c1"],
    ["item-select", "f1", 0],
  ]);
});
"""
    data = {"items": items}
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path)
