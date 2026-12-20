"""Headless-Chromium checks for <laceleaf-table> with no row <template>: it draws a plain header and one text cell
per column, from `columns` or the first row's keys, and row clicks still work."""
from __future__ import annotations

from pathlib import Path

import pytest
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'
ROWS = [
    {"id": 1, "file": "a.pdf", "sender": "Nina Ortiz", "cite": ["r1"], "unit_ref": "files:1", "_hidden": 1},
    {"id": 2, "file": "b.pdf", "sender": "Omar Reyes", "cite": ["r2"], "unit_ref": "files:2", "_hidden": 2},
]


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def test_table_without_template_draws_columns(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = (
        '<laceleaf-table id="inferred" key="id"></laceleaf-table>'
        '<laceleaf-table id="named" key="id"></laceleaf-table>'
        '<laceleaf-table id="early" key="id"></laceleaf-table>'
        '<laceleaf-table id="ownhead" key="id"><template data-part="head"><tr><th>Mine</th></tr></template></laceleaf-table>'
        '<laceleaf-table id="empty" key="id"></laceleaf-table>'
    )
    script = r"""
main(async (page) => {
  const read = (id) => page.$eval(`#${id}`, (t) => ({
    head: [...t.querySelectorAll(".tabulator-col-title")].map((th) => th.textContent).filter(Boolean),
    cells: [...t.querySelectorAll(".tt-row")].map((tr) => [...tr.querySelectorAll(".tabulator-cell")].map((td) => td.textContent)),
  }));
  await page.evaluate(() => {
    window.clicks = [];
    const inferred = document.getElementById("inferred");
    inferred.addEventListener("row-click", (e) => clicks.push(e.detail.row.sender));
    inferred.rows = DATA.rows;
    const named = document.getElementById("named");
    named.rows = DATA.rows;
    named.columns = ["sender", { key: "file", label: "File" }];  // set after rows
    const early = document.getElementById("early");
    early.columns = ["file"];  // set before rows
    early.rows = DATA.rows;
    document.getElementById("ownhead").rows = DATA.rows;
    document.getElementById("empty").rows = [];
  });
  // Inferred: first row's keys minus cite, unit_ref and _-prefixed keys.
  assert.deepEqual(await read("inferred"), {
    head: ["id", "file", "sender"],
    cells: [["1", "a.pdf", "Nina Ortiz"], ["2", "b.pdf", "Omar Reyes"]],
  });
  assert.deepEqual(await read("named"), {
    head: ["sender", "File"],
    cells: [["Nina Ortiz", "a.pdf"], ["Omar Reyes", "b.pdf"]],
  });
  assert.deepEqual(await read("early"), { head: ["file"], cells: [["a.pdf"], ["b.pdf"]] });
  // A head template the page wrote is kept; only the cells are generated.
  assert.deepEqual((await read("ownhead")).head, ["Mine"]);
  assert.equal((await read("ownhead")).cells.length, 2);
  assert.deepEqual(await read("empty"), { head: [], cells: [] });
  // Row clicks and keys work as with a template.
  await page.click("#inferred .tt-row:nth-child(2) .tabulator-cell");
  assert.deepEqual(await page.evaluate(() => clicks), ["Omar Reyes"]);
  assert.equal(await page.$eval("#inferred .tt-row:nth-child(2)", (tr) => tr.dataset.key), "2");
  // Changing columns again redraws header and cells.
  await page.evaluate(() => { document.getElementById("named").columns = null; });
  assert.deepEqual((await read("named")).head, ["id", "file", "sender"]);
});
"""
    with serve(bucket, page_html(body + READY, {"rows": ROWS})) as url:
        run_browser(script, url, {"rows": ROWS}, tmp_path)
