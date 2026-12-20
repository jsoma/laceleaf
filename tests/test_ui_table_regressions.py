"""Headless-Chromium regression tests for Tabulator-backed <laceleaf-table>."""
from __future__ import annotations

from pathlib import Path

import pytest
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def test_xss_safe_titles_empty_message_menu_and_preview_clamp(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = (
        '<laceleaf-table id="grid" key="id" style="display:block;width:480px;height:220px"></laceleaf-table>'
        '<laceleaf-table id="prev" key="id" readonly style="display:block;width:320px"></laceleaf-table>'
    )
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    window.__xss = 0;
    const g = document.getElementById("grid");
    g.configure({
      keyCol: "id",
      height: "100%",
      emptyMessage: "No rows missing <img src=x onerror=window.__xss+=10>",
      columns: [{
        key: "evil",
        label: "<img src=x onerror=window.__xss+=1>",
        sortable: true,
        headerTooltip: "Tip <img src=x onerror=window.__xss+=1000>",
        headerMenu: [{ label: "Menu <img src=x onerror=window.__xss+=100>", action: "act" }],
      }],
      rows: [],
    });
    const p = document.getElementById("prev");
    p.configure({
      keyCol: "id",
      readOnly: true,
      columns: [{ key: "txt", label: "<img src=x onerror=window.__xss+=10000>" }],
      rows: [{ id: 1, txt: "The council voted to defer the contract until the audit is complete. ".repeat(10) }],
    });
  });
  await page.waitForTimeout(200);
  await page.click("#grid .tabulator-header-popup-button");
  await page.waitForTimeout(150);
  const res = await page.evaluate(() => ({
    xss: window.__xss,
    title: document.querySelector("#grid .tt-head-label")?.textContent,
    empty: document.querySelector("#grid .tabulator-placeholder-contents")?.textContent,
    menu: document.querySelector(".tabulator-menu .tabulator-menu-item")?.textContent,
    previewTitle: document.querySelector("#prev .tt-head-label")?.textContent,
    previewClamp: getComputedStyle(document.querySelector("#prev .cell-clamp")).webkitLineClamp,
  }));
  assert.equal(res.xss, 0);
  assert.equal(res.title, "<img src=x onerror=window.__xss+=1>");
  assert.equal(res.empty, "No rows missing <img src=x onerror=window.__xss+=10>");
  assert.equal(res.menu, "Menu <img src=x onerror=window.__xss+=100>");
  assert.equal(res.previewTitle, "<img src=x onerror=window.__xss+=10000>");
  assert.equal(res.previewClamp, "1");
});
"""
    with serve(bucket, page_html(body + READY, {})) as url:
        run_browser(script, url, {}, tmp_path)


def test_right_side_sort_keeps_scroll_left_and_wide_placeholder_visible(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-table id="wide" key="id" selectable style="display:block;width:640px;height:300px"></laceleaf-table>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const t = document.getElementById("wide");
    const cols = Array.from({ length: 40 }, (_, j) => ({
      key: `col_${String(j).padStart(2, "0")}`,
      label: `col_${String(j).padStart(2, "0")}`,
      sortable: true,
      headerMenu: [{ label: "Sort asc", action: "sort-asc" }],
    }));
    const rows = Array.from({ length: 50 }, (_, i) => {
      const r = { id: i };
      for (let j = 0; j < 40; j++) r[`col_${String(j).padStart(2, "0")}`] = `v${i}-${j}`;
      return r;
    });
    window.__cols = cols;
    window.__rows = rows;
    t.addEventListener("sort", (e) => {
      const { col, dir } = e.detail;
      const nextCols = cols.map((c) => ({ ...c, sortDir: c.key === col ? (dir === "desc" ? "descending" : "ascending") : undefined }));
      const nextRows = [...rows].reverse();
      t.configure({ keyCol: "id", height: "100%", columns: nextCols, rows: nextRows, resetScrollTop: true, resetScrollLeft: false });
    });
    t.configure({ keyCol: "id", height: "100%", columns: cols, rows, emptyMessage: "No rows match the filters." });
  });
  await page.waitForTimeout(200);
  await page.evaluate(() => {
    const h = document.querySelector("#wide .tabulator-tableholder");
    h.scrollLeft = 2400;
    h.scrollTop = 300;
    h.dispatchEvent(new Event("scroll"));
  });
  await page.waitForTimeout(200);
  const target = await page.evaluate(() => {
    const box = document.querySelector("#wide").getBoundingClientRect();
    const col = [...document.querySelectorAll("#wide .tabulator-col")].find((c) => {
      const r = c.getBoundingClientRect();
      return r.width > 0 && r.left > box.left + 80 && r.right < box.right - 40;
    });
    const r = col.getBoundingClientRect();
    return { key: col.dataset.col, x: r.left + 12, y: r.top + r.height / 2 };
  });
  // Select a visible row first so focusKey is set, then sort via header click.
  await page.mouse.click(target.x, target.y + 44);
  await page.waitForTimeout(100);
  await page.mouse.click(target.x, target.y);
  await page.waitForTimeout(300);
  const afterSort = await page.evaluate((key) => {
    const h = document.querySelector("#wide .tabulator-tableholder");
    const col = document.querySelector(`#wide .tabulator-col[data-col="${key}"]`);
    const other = document.querySelector(`#wide .tabulator-col[data-col]:not([data-col="${key}"])`);
    return {
      left: Math.round(h.scrollLeft),
      top: Math.round(h.scrollTop),
      activeCol: document.activeElement?.dataset?.col ?? null,
      ariaSort: col?.getAttribute("aria-sort"),
      sortedArrow: col ? getComputedStyle(col.querySelector(".tabulator-col-sorter")).display : null,
      unsortedArrow: other ? getComputedStyle(other.querySelector(".tabulator-col-sorter")).display : null,
    };
  }, target.key);
  assert.equal(afterSort.left, 2400);
  assert.equal(afterSort.top, 0);
  assert.equal(afterSort.activeCol, target.key);
  assert.equal(afterSort.ariaSort, "ascending");
  assert.equal(afterSort.sortedArrow, "flex");
  assert.equal(afterSort.unsortedArrow, "none");

  // Empty wide table keeps placeholder centered inside the visible viewport.
  await page.evaluate(() => {
    const t = document.getElementById("wide");
    t.configure({ keyCol: "id", height: "100%", columns: window.__cols, rows: [], emptyMessage: "No rows match the filters.", resetScrollLeft: true });
  });
  await page.waitForTimeout(200);
  const ph = await page.evaluate(() => {
    const box = document.querySelector("#wide").getBoundingClientRect();
    const el = document.querySelector("#wide .tabulator-placeholder-contents").getBoundingClientRect();
    return { left: Math.round(el.left), right: Math.round(el.right), boxLeft: Math.round(box.left), boxRight: Math.round(box.right) };
  });
  assert.ok(ph.left >= ph.boxLeft - 2 && ph.right <= ph.boxRight + 2, JSON.stringify(ph));
});
"""
    with serve(bucket, page_html(body + READY, {})) as url:
        run_browser(script, url, {}, tmp_path)


def test_pagedown_space_resize_focus_dblclick_and_keyboard_headers(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<div id="wrap" style="width:720px;height:280px"><laceleaf-table id="tall" key="id" selectable keys="Space:open" style="display:block;width:100%;height:100%"></laceleaf-table></div>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const t = document.getElementById("tall");
    window.__events = [];
    t.addEventListener("sort", (e) => window.__events.push(["sort", e.detail.col, e.detail.dir]));
    t.addEventListener("row-action", (e) => {
      window.__events.push(["action", e.detail.action, e.detail.key]);
      if (e.detail.action === "open") document.getElementById("wrap").style.width = "480px";
    });
    t.configure({
      keyCol: "id",
      height: "100%",
      columns: [
        { key: "id", label: "id", sortable: true },
        { key: "note", label: "Note", sortable: true, headerMenu: [{ label: "Filter", action: "filter" }] },
      ],
      rows: Array.from({ length: 300 }, (_, i) => ({ id: i, note: `alpha beta gamma row${i}` })),
    });
  });
  await page.waitForTimeout(200);

  // Header label left edge aligns with cell value left edge; popup button sits to the right.
  const align = await page.evaluate(() => {
    const col = document.querySelector('#tall .tabulator-col[data-col="note"]');
    const lbl = col.querySelector(".tt-head-label").getBoundingClientRect();
    const btn = col.querySelector(".tabulator-header-popup-button").getBoundingClientRect();
    const cell = document.querySelector('#tall .tt-row .tabulator-cell[tabulator-field="note"] .cell-clamp').getBoundingClientRect();
    return { lblLeft: Math.round(lbl.left), cellLeft: Math.round(cell.left), btnAfterLbl: btn.left > lbl.left };
  });
  assert.equal(align.lblLeft, align.cellLeft);
  assert.equal(align.btnAfterLbl, true);

  // Keyboard sort and header menu access.
  await page.locator('#tall .tabulator-col[data-col="note"]').focus();
  await page.keyboard.press("Enter");
  await page.waitForTimeout(100);
  await page.locator('#tall .tabulator-col[data-col="note"] .tabulator-header-popup-button').focus();
  await page.keyboard.press("Enter");
  await page.waitForTimeout(100);
  const menuCount = await page.evaluate(() => document.querySelectorAll(".tabulator-menu .tabulator-menu-item").length);
  assert.equal(menuCount, 1);
  await page.keyboard.press("Escape");
  await page.waitForTimeout(100);
  assert.ok(await page.evaluate(() => window.__events.some((e) => e[0] === "sort" && e[1] === "note")));

  // Double-clicking a word selects just that word, not the whole cell.
  const pt = await page.evaluate(() => {
    const c = document.querySelector('#tall .tt-row .tabulator-cell[tabulator-field="note"] .cell-clamp');
    const r = document.createRange();
    r.setStart(c.firstChild, 6);
    r.setEnd(c.firstChild, 10);
    const b = r.getBoundingClientRect();
    return { x: b.left + b.width / 2, y: b.top + b.height / 2 };
  });
  await page.mouse.dblclick(pt.x, pt.y);
  await page.waitForTimeout(100);
  assert.equal(await page.evaluate(() => getSelection().toString()), "beta");
  await page.evaluate(() => getSelection().removeAllRanges());

  // Space triggers container resize; focus stays on the row and ArrowDown moves to the next row.
  await page.locator('#tall .tt-row[data-key="0"] .tabulator-cell').first().click();
  await page.waitForTimeout(100);
  await page.keyboard.press("Space");
  await page.waitForTimeout(300);
  const afterSpace = await page.evaluate(() => ({ tag: document.activeElement.tagName, key: document.activeElement.dataset?.key }));
  assert.equal(afterSpace.tag, "DIV");
  assert.equal(afterSpace.key, "0");
  await page.keyboard.press("ArrowDown");
  await page.waitForTimeout(150);
  assert.equal(await page.evaluate(() => document.activeElement.dataset?.key), "1");

  // Repeated PageDown scrolls smoothly past virtual buffer detach.
  const tops = [];
  for (let i = 0; i < 5; i++) {
    await page.keyboard.press("PageDown");
    await page.waitForTimeout(180);
    tops.push(await page.evaluate(() => Math.round(document.querySelector("#tall .tabulator-tableholder").scrollTop)));
  }
  for (let i = 1; i < tops.length; i++) assert.ok(tops[i] > tops[i - 1], JSON.stringify(tops));
});
"""
    with serve(bucket, page_html(body + READY, {})) as url:
        run_browser(script, url, {}, tmp_path)


def test_dynamic_empty_message_and_set_columns_preserves_live_sort(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = (
        '<laceleaf-table id="dyn" key="id" style="display:block;width:480px;height:220px"></laceleaf-table>'
        '<laceleaf-table id="sortcol" key="id" style="display:block;width:480px;height:220px"></laceleaf-table>'
    )
    script = r"""
main(async (page) => {
  // (a) Dynamic emptyMessage transitions on an already-mounted 0-row table: "" -> "No rows." -> "No matches." -> ""
  const readPlaceholder = () => page.evaluate(() => {
    const el = document.querySelector("#dyn .tabulator-placeholder-contents");
    return el ? el.textContent : null;
  });
  await page.evaluate(() => {
    const t = document.getElementById("dyn");
    t.configure({ keyCol: "id", height: "100%", columns: [{ key: "name", label: "Name" }], rows: [], emptyMessage: "" });
  });
  await page.waitForTimeout(100);
  assert.equal(await readPlaceholder(), null);

  await page.evaluate(() => {
    document.getElementById("dyn").configure({ keyCol: "id", height: "100%", columns: [{ key: "name", label: "Name" }], rows: [], emptyMessage: "No rows." });
  });
  await page.waitForTimeout(100);
  assert.equal(await readPlaceholder(), "No rows.");

  await page.evaluate(() => {
    document.getElementById("dyn").configure({ keyCol: "id", height: "100%", columns: [{ key: "name", label: "Name" }], rows: [], emptyMessage: "No matches." });
  });
  await page.waitForTimeout(100);
  assert.equal(await readPlaceholder(), "No matches.");

  await page.evaluate(() => {
    document.getElementById("dyn").configure({ keyCol: "id", height: "100%", columns: [{ key: "name", label: "Name" }], rows: [], emptyMessage: "" });
  });
  await page.waitForTimeout(100);
  assert.equal(await readPlaceholder(), null);

  // (b) Triggering setColumns() on a sorted table keeps live column sort state and reverses asc -> desc on next click.
  await page.evaluate(() => {
    const t = document.getElementById("sortcol");
    window.__sorts = [];
    t.addEventListener("sort", (e) => window.__sorts.push([e.detail.col, e.detail.dir]));
    t.configure({
      keyCol: "id",
      height: "100%",
      columns: [{ key: "name", label: "Name", sortable: true, sortDir: "ascending" }],
      rows: [{ id: 1, name: "Ana" }, { id: 2, name: "Ben" }],
    });
  });
  await page.waitForTimeout(150);
  // Change badge to force setColumns() while still sorted ascending.
  await page.evaluate(() => {
    document.getElementById("sortcol").configure({
      keyCol: "id",
      height: "100%",
      columns: [{ key: "name", label: "Name", sortable: true, sortDir: "ascending", badge: "Updated" }],
      rows: [{ id: 1, name: "Ana" }, { id: 2, name: "Ben" }],
    });
  });
  await page.waitForTimeout(150);
  const afterRebuild = await page.evaluate(() => {
    const col = document.querySelector('#sortcol .tabulator-col[data-col="name"]');
    return {
      ariaSort: col?.getAttribute("aria-sort"),
      arrow: col ? getComputedStyle(col.querySelector(".tabulator-col-sorter")).display : null,
      badge: col?.querySelector(".col-badge")?.textContent ?? null,
    };
  });
  assert.equal(afterRebuild.ariaSort, "ascending");
  assert.equal(afterRebuild.arrow, "flex");
  assert.equal(afterRebuild.badge, "Updated");

  // Next header click must reverse asc -> desc (not emit asc again!).
  await page.locator('#sortcol .tabulator-col[data-col="name"] .tabulator-col-title').click();
  await page.waitForTimeout(150);
  assert.deepEqual(await page.evaluate(() => window.__sorts), [["name", "desc"]]);
});
"""
    with serve(bucket, page_html(body + READY, {})) as url:
        run_browser(script, url, {}, tmp_path)


def test_header_tab_syncs_horizontal_scroll_zero_drift(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-table id="wide" key="id" height="100%" style="display:block;width:640px;height:280px"></laceleaf-table>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const t = document.getElementById("wide");
    const cols = [
      { key: "id", label: "id", sortable: true },
      ...Array.from({ length: 40 }, (_, j) => ({
        key: `col_${String(j).padStart(2, "0")}`,
        label: `col_${String(j).padStart(2, "0")}`,
        sortable: true,
        headerMenu: [{ label: "Sort", action: "sort" }],
      })),
      { key: "__review__", label: "Review", sortable: true, frozen: true, width: 96 },
    ];
    const rows = Array.from({ length: 60 }, (_, i) => {
      const r = { id: i, __review__: `r${i}` };
      for (let j = 0; j < 40; j++) r[`col_${String(j).padStart(2, "0")}`] = `v${i}-${j}`;
      return r;
    });
    t.configure({ keyCol: "id", columns: cols, rows });
  });
  await page.waitForTimeout(200);
  const measureDrift = () => page.evaluate(() => {
    const diffs = [];
    for (const h of document.querySelectorAll('#wide .tabulator-col[data-col^="col_"]')) {
      const m = h.dataset.col.match(/^col_(\d+)$/);
      if (!m) continue;
      const cell = [...document.querySelectorAll("#wide .tt-row .tabulator-cell")].find((e) => e.textContent.trim() === `v0-${+m[1]}`);
      if (cell) diffs.push(Math.round(h.getBoundingClientRect().left - cell.getBoundingClientRect().left));
    }
    const holder = document.querySelector("#wide .tabulator-tableholder");
    const hc = document.querySelector("#wide .tabulator-header-contents");
    return {
      diffs,
      min: diffs.length ? Math.min(...diffs) : null,
      max: diffs.length ? Math.max(...diffs) : null,
      scrollLeft: Math.round(holder.scrollLeft),
      hcScrollLeft: Math.round(hc.scrollLeft),
      hasVScroll: holder.scrollHeight > holder.clientHeight,
    };
  });
  await page.locator('#wide .tabulator-col[data-col="col_00"]').focus();
  let maxScroll = 0;
  for (let i = 0; i < 82; i++) {
    await page.keyboard.press("Tab");
    await page.waitForTimeout(25);
    const d = await measureDrift();
    maxScroll = Math.max(maxScroll, d.scrollLeft);
    assert.ok(d.hasVScroll, "expected vertical scrollbar");
    assert.equal(d.hcScrollLeft, d.scrollLeft, `step ${i + 1}: ${JSON.stringify(d)}`);
    assert.ok(d.diffs.length > 0 && Math.abs(d.min) <= 3 && Math.abs(d.max) <= 3, `step ${i + 1}: ${JSON.stringify(d)}`);
  }
  assert.ok(maxScroll > 2000, `expected horizontal scroll to right edge during Tab, got maxScroll=${maxScroll}`);
  for (let i = 0; i < 12; i++) {
    await page.keyboard.press("Shift+Tab");
    await page.waitForTimeout(25);
    const d = await measureDrift();
    assert.equal(d.hcScrollLeft, d.scrollLeft, `shift-tab ${i + 1}: ${JSON.stringify(d)}`);
    assert.ok(d.diffs.length > 0 && Math.abs(d.min) <= 3 && Math.abs(d.max) <= 3, `shift-tab ${i + 1}: ${JSON.stringify(d)}`);
  }
});
"""
    with serve(bucket, page_html(body + READY, {})) as url:
        run_browser(script, url, {}, tmp_path)


def test_unheighted_template_scroll_preserved_and_placeholder_unclipped(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = (
        '<laceleaf-table id="empty" key="id" style="display:block;width:300px">'
        '<template data-part="head"><tr><th>Tag</th></tr></template>'
        '<template><tr><td data-text="tag"></td></tr></template>'
        '<template data-part="empty"><tr><td>Select a passage to tag it.</td></tr></template>'
        '</laceleaf-table>'
        '<laceleaf-table id="elscroll" key="id" style="display:block;width:480px;max-height:180px;overflow:auto">'
        '<template data-part="head"><tr><th>Name</th></tr></template>'
        '<template><tr><td data-text="name"></td></tr></template>'
        '</laceleaf-table>'
        '<laceleaf-table id="elgroup" key="id" group-by="g" style="display:block;width:480px;max-height:180px;overflow:auto">'
        '<template data-part="head"><tr><th>Name</th></tr></template>'
        '<template><tr><td data-text="name"></td></tr></template>'
        '<template data-part="group"><tr><td><span data-text="label"></span></td></tr></template>'
        '</laceleaf-table>'
        '<laceleaf-table id="winscroll" key="id" style="display:block;width:480px">'
        '<template data-part="head"><tr><th>Name</th></tr></template>'
        '<template><tr><td data-text="name"></td></tr></template>'
        '</laceleaf-table>'
        '<laceleaf-table id="wingroup" key="id" group-by="g" style="display:block;width:480px">'
        '<template data-part="head"><tr><th>Name</th></tr></template>'
        '<template><tr><td data-text="name"></td></tr></template>'
        '<template data-part="group"><tr><td><span data-text="label"></span></td></tr></template>'
        '</laceleaf-table>'
    )
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    document.getElementById("empty").rows = [];
    const groups = [{ id: "g1", label: "Group 1" }, { id: "g2", label: "Group 2" }];
    const makeRows = (n) => Array.from({ length: n }, (_, i) => ({ id: i, name: `Row ${i}`, g: i < n / 2 ? "g1" : "g2" }));
    document.getElementById("elscroll").rows = makeRows(40);
    const eg = document.getElementById("elgroup");
    eg.groups = groups;
    eg.rows = makeRows(40);
    document.getElementById("winscroll").rows = makeRows(60);
    const wg = document.getElementById("wingroup");
    wg.groups = groups;
    wg.rows = makeRows(60);
  });
  await page.waitForTimeout(200);

  // (a) Auto-height empty placeholder is not clipped, and short-value template table still fills 100% width.
  const ph = await page.evaluate(() => {
    const h = document.querySelector("#empty .tabulator-tableholder").getBoundingClientRect();
    const pc = document.querySelector("#empty .tabulator-placeholder-contents").getBoundingClientRect();
    const shortBox = document.querySelector("#elscroll .tabulator").getBoundingClientRect();
    const shortCol = document.querySelector("#elscroll .tabulator-col").getBoundingClientRect();
    return { h: Math.round(h.height), pc: Math.round(pc.height), shortBoxW: Math.round(shortBox.width), shortColW: Math.round(shortCol.width) };
  });
  assert.ok(ph.pc >= 30 && ph.h >= ph.pc, JSON.stringify(ph));
  assert.ok(ph.shortColW >= ph.shortBoxW - 4, JSON.stringify(ph));

  // (b) Element-scrolled un-heighted table preserves scrollTop across row add and grouped refresh.
  const elRes = await page.evaluate(() => {
    const el = document.getElementById("elscroll");
    el.scrollTop = 300;
    const before = Math.round(el.scrollTop);
    el.rows = [...el.rows, { id: 999, name: "Added" }];
    const after = Math.round(el.scrollTop);

    const eg = document.getElementById("elgroup");
    eg.scrollTop = 300;
    const gBefore = Math.round(eg.scrollTop);
    eg.rows = [...eg.rows, { id: 999, name: "Added", g: "g2" }];
    const gAfter = Math.round(eg.scrollTop);
    return { before, after, gBefore, gAfter };
  });
  assert.ok(elRes.before >= 290 && Math.abs(elRes.after - elRes.before) <= 2, JSON.stringify(elRes));
  assert.ok(elRes.gBefore >= 290 && Math.abs(elRes.gAfter - elRes.gBefore) <= 2, JSON.stringify(elRes));

  // (c) Window-scrolled un-heighted table preserves window.scrollY across row add and grouped refresh.
  await page.evaluate(() => window.scrollTo(0, 1200));
  await page.waitForTimeout(50);
  const winRes = await page.evaluate(() => {
    const y0 = Math.round(window.scrollY);
    const ws = document.getElementById("winscroll");
    ws.rows = [...ws.rows, { id: 999, name: "Added" }];
    const y1 = Math.round(window.scrollY);
    const wg = document.getElementById("wingroup");
    wg.rows = [...wg.rows, { id: 999, name: "Added", g: "g2" }];
    const y2 = Math.round(window.scrollY);
    return { y0, y1, y2 };
  });
  await page.waitForTimeout(150);
  const yAfter = await page.evaluate(() => Math.round(window.scrollY));
  assert.ok(winRes.y0 >= 1000 && Math.abs(winRes.y1 - winRes.y0) <= 2 && Math.abs(winRes.y2 - winRes.y0) <= 2 && Math.abs(yAfter - winRes.y0) <= 2, JSON.stringify({ ...winRes, yAfter }));
});
"""
    with serve(bucket, page_html(body + READY, {})) as url:
        run_browser(script, url, {}, tmp_path)


def test_header_tooltips_and_deferred_host_sort(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-table id="grid" key="id" style="display:block;width:540px;height:220px"></laceleaf-table>'
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    window.__xss = 0;
    window.__sorts = [];
    const g = document.getElementById("grid");
    g.addEventListener("sort", (e) => window.__sorts.push([e.detail.col, e.detail.dir]));
    g.configure({
      keyCol: "id",
      height: "100%",
      layout: "fitColumns",
      columns: [
        { key: "long", label: "Very Long Column Header Label That Truncates", sortable: true, widthGrow: 2, variableHeight: true },
        { key: "tip", label: "Short", sortable: true, headerTooltip: "Custom <img src=x onerror=window.__xss+=1>" },
      ],
      rows: [{ id: 1, long: "Alpha", tip: "One" }, { id: 2, long: "Beta", tip: "Two" }],
    });
  });
  await page.waitForTimeout(150);

  // Native title tooltip defaults to label and uses headerTooltip when set (XSS-safe).
  const tips = await page.evaluate(() => ({
    xss: window.__xss,
    longTitle: document.querySelector('#grid .tabulator-col[data-col="long"]')?.title,
    tipTitle: document.querySelector('#grid .tabulator-col[data-col="tip"]')?.title,
    layout: document.querySelector("#grid .tabulator")?.getAttribute("tabulator-layout"),
  }));
  assert.equal(tips.xss, 0);
  assert.equal(tips.longTitle, "Very Long Column Header Label That Truncates");
  assert.equal(tips.tipTitle, "Custom <img src=x onerror=window.__xss+=1>");
  assert.equal(tips.layout, "fitColumns");

  // Clicking a sortable header emits sort WITHOUT mutating aria-sort before configure() runs.
  await page.locator('#grid .tabulator-col[data-col="long"] .tabulator-col-title').click();
  await page.waitForTimeout(100);
  const beforeCfg = await page.evaluate(() => {
    const col = document.querySelector('#grid .tabulator-col[data-col="long"]');
    return {
      sorts: window.__sorts,
      ariaSort: col.getAttribute("aria-sort"),
      arrow: getComputedStyle(col.querySelector(".tabulator-col-sorter")).display,
    };
  });
  assert.deepEqual(beforeCfg.sorts, [["long", "asc"]]);
  assert.equal(beforeCfg.ariaSort, "none");
  assert.equal(beforeCfg.arrow, "none");

  // Once the host calls configure() with sortDir + sorted rows, aria-sort and arrow update.
  await page.evaluate(() => {
    document.getElementById("grid").configure({
      keyCol: "id",
      height: "100%",
      layout: "fitColumns",
      columns: [
        { key: "long", label: "Very Long Column Header Label That Truncates", sortable: true, sortDir: "ascending", widthGrow: 2, variableHeight: true },
        { key: "tip", label: "Short", sortable: true, headerTooltip: "Updated tip" },
      ],
      rows: [{ id: 1, long: "Alpha", tip: "One" }, { id: 2, long: "Beta", tip: "Two" }],
    });
  });
  await page.waitForTimeout(100);
  const afterCfg = await page.evaluate(() => {
    const col = document.querySelector('#grid .tabulator-col[data-col="long"]');
    return {
      ariaSort: col.getAttribute("aria-sort"),
      arrow: getComputedStyle(col.querySelector(".tabulator-col-sorter")).display,
      tipTitle: document.querySelector('#grid .tabulator-col[data-col="tip"]')?.title,
    };
  });
  assert.equal(afterCfg.ariaSort, "ascending");
  assert.equal(afterCfg.arrow, "flex");
  assert.equal(afterCfg.tipTitle, "Updated tip");

  // Next click emits desc while keeping aria-sort="ascending" until host responds.
  await page.locator('#grid .tabulator-col[data-col="long"] .tabulator-col-title').click();
  await page.waitForTimeout(100);
  const afterSecondClick = await page.evaluate(() => ({
    sorts: window.__sorts,
    ariaSort: document.querySelector('#grid .tabulator-col[data-col="long"]').getAttribute("aria-sort"),
  }));
  assert.deepEqual(afterSecondClick.sorts, [["long", "asc"], ["long", "desc"]]);
  assert.equal(afterSecondClick.ariaSort, "ascending");
});
"""
    with serve(bucket, page_html(body + READY, {})) as url:
        run_browser(script, url, {}, tmp_path)
