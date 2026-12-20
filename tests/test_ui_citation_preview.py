"""Headless-Chromium checks for <laceleaf-citation>: the page preview keeps readable context around the cited
boxes, and a page can rename the status labels."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import pytest
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf

pytestmark = needs_browser

READY = '<script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>'

# A letter-size page (612 x 792 pt) with a few lines of text, one of them ending in a short amount.
_LINES = [
    (360, "Contract award summary, Harbor dredge project"),
    (380, "Vendor: Coastal Marine Works LLC"),
    (400, "Total contract amount . . . . . . . . . . . . ."),
    (420, "Approved by the board on March 4"),
    (440, "Funding source: capital reserve"),
]
PAGE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="612" height="792" viewBox="0 0 612 792">'
    '<rect width="612" height="792" fill="white"/>'
    + "".join(f'<text x="72" y="{y}" font-family="serif" font-size="12">{t}</text>' for y, t in _LINES)
    + '<text x="380" y="400" font-family="serif" font-size="12">$128,400</text></svg>'
)
PAGE_SRC = "data:image/svg+xml;charset=utf-8," + quote(PAGE_SVG)

SHORT = {"x0": 0.62, "y0": 0.490, "x1": 0.70, "y1": 0.508}  # "$128,400"
CORNER = {"x0": 0.92, "y0": 0.96, "x1": 0.99, "y1": 0.985}
LARGE = {"x0": 0.10, "y0": 0.20, "x1": 0.90, "y1": 0.60}


def _cite(box: dict, **extra: object) -> dict:
    return {
        "ref": "files:1#p1", "unit_ref": "files:1", "found_in": "files", "kind": "text_span",
        "location": {"page": 1}, "quote": "$128,400", "status": "located", "file": "award.pdf", "page": 1,
        "surface": {"unit_ref": "files:1", "page": 1}, "highlights": [box], "src": PAGE_SRC, **extra,
    }


@pytest.fixture
def bucket(tmp_path: Path) -> laceleaf.Bucket:
    return laceleaf.open(tmp_path / "ui.bucket", create=True)


def _run(bucket: laceleaf.Bucket, tmp_path: Path, body: str, data: object, script: str, shot: str = "") -> None:
    with serve(bucket, page_html(body + READY, data)) as url:
        run_browser(script, url, data, tmp_path, shot=shot)


# Reads the shown crop back from layout, in page fractions: the card's rectangle relative to the page image.
CROP = r"""
async function crop(page, id) {
  await page.waitForSelector(`#${id} .tc-page[data-state="loaded"]`);
  return page.$eval(`#${id} .tc-page`, (viewer) => {
    const card = viewer.getBoundingClientRect();
    const img = viewer.querySelector("img").getBoundingClientRect();
    const left = (card.left - img.left) / img.width, top = (card.top - img.top) / img.height;
    return { left, top, right: left + card.width / img.width, bottom: top + card.height / img.height };
  });
}
function contains(c, box) {
  const e = 0.005;
  return c.left <= box.x0 + e && c.right >= box.x1 - e && c.top <= box.y0 + e && c.bottom >= box.y1 - e;
}
function insidePage(c) {
  const e = 0.005;
  return c.left >= -e && c.top >= -e && c.right <= 1 + e && c.bottom <= 1 + e;
}
"""


def test_short_token_keeps_context_and_stays_on_page(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-citation id="a"></laceleaf-citation><laceleaf-citation id="b"></laceleaf-citation>'
    data = {"short": _cite(SHORT), "corner": _cite(CORNER), "SHORT": SHORT, "CORNER": CORNER}
    script = CROP + r"""
main(async (page) => {
  await page.evaluate(() => {
    document.getElementById("a").citation = DATA.short;
    document.getElementById("b").citation = DATA.corner;
  });
  const a = await crop(page, "a");
  assert.ok(a.right - a.left >= 0.49, `short crop too narrow: ${JSON.stringify(a)}`);
  assert.ok(a.bottom - a.top >= 0.11, `short crop too short: ${JSON.stringify(a)}`);
  assert.ok(contains(a, DATA.SHORT), JSON.stringify(a));
  assert.ok(insidePage(a), JSON.stringify(a));
  // Centred on the box when there is room on every side.
  assert.ok(Math.abs((a.left + a.right) / 2 - 0.66) < 0.02, JSON.stringify(a));
  assert.ok(Math.abs((a.top + a.bottom) / 2 - 0.499) < 0.02, JSON.stringify(a));

  const b = await crop(page, "b");
  assert.ok(insidePage(b), `corner crop leaves the page: ${JSON.stringify(b)}`);
  assert.ok(contains(b, DATA.CORNER), JSON.stringify(b));
  assert.ok(b.right - b.left >= 0.49 && b.bottom - b.top >= 0.11, JSON.stringify(b));
});
"""
    _run(bucket, tmp_path, body, data, script, shot="laceleaf-citation-short.png")


def test_large_box_still_gets_a_margin(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-citation id="a"></laceleaf-citation>'
    data = {"cite": _cite(LARGE)}
    script = CROP + r"""
main(async (page) => {
  await page.evaluate(() => { document.getElementById("a").citation = DATA.cite; });
  const c = await crop(page, "a");
  assert.ok(insidePage(c), JSON.stringify(c));
  for (const [edge, gap] of [["left", 0.10 - c.left], ["right", c.right - 0.90], ["top", 0.20 - c.top], ["bottom", c.bottom - 0.60]]) {
    assert.ok(gap >= 0.02 && gap <= 0.08, `${edge} margin ${gap}: ${JSON.stringify(c)}`);
  }
});
"""
    _run(bucket, tmp_path, body, data, script)


def test_labels_replace_status_text(bucket: laceleaf.Bucket, tmp_path: Path) -> None:
    body = '<laceleaf-citation id="plain"></laceleaf-citation><laceleaf-citation id="custom"></laceleaf-citation>'
    base = {"ref": "notes:1", "unit_ref": "notes:1", "found_in": "notes", "kind": "whole_unit", "location": {},
            "quote": "harbor", "file": "notes.txt", "page": None, "surface": None}
    cites = [
        {**base, "status": "located"},
        {**base, "status": "located", "grounding": "ocr_match"},
        {**base, "status": "not_located", "quote": None, "attempted_quote": "dock"},
        {**base, "status": "gone"},
        {**base, "status": "error"},
        {**base, "status": "error", "error": {"message": "disk unplugged"}},
    ]
    data = {"cites": cites}
    script = r"""
main(async (page) => {
  const texts = (id) => page.$$eval(`#${id} .tc-status`, (els) => els.map((e) => e.textContent));
  await page.evaluate(() => {
    document.getElementById("plain").citation = DATA.cites;
    const custom = document.getElementById("custom");
    custom.citation = DATA.cites;
    custom.labels = { located: "matched", ocr_match: "matched (OCR)", not_located: "missing" };
  });
  assert.deepEqual(await texts("plain"), ["found", "found by OCR match", "not found", "source gone", "could not load", "disk unplugged"]);
  assert.deepEqual(await texts("custom"), ["matched", "matched (OCR)", "missing", "source gone", "could not load", "disk unplugged"]);
  assert.equal(await page.$eval("#custom", (c) => c.labels.located), "matched");
  assert.equal(await page.$eval("#plain", (c) => c.labels.located), "found");
  // Clearing goes back to the defaults; a property set before the element upgrades is kept.
  await page.evaluate(() => { document.getElementById("custom").labels = null; });
  assert.deepEqual(await texts("custom"), await texts("plain"));
  await page.evaluate(() => {
    const late = document.createElement("laceleaf-citation-late");
    late.labels = { gone: "file moved" };
    late.citation = [DATA.cites[3]];
    late.id = "late";
    document.body.append(late);
    class Late extends customElements.get("laceleaf-citation") {}
    customElements.define("laceleaf-citation-late", Late);
  });
  assert.deepEqual(await texts("late"), ["file moved"]);
});
"""
    _run(bucket, tmp_path, body, data, script)


@pytest.fixture
def cited(tmp_path: Path) -> tuple[laceleaf.Bucket, dict[str, str]]:
    from conftest import make_pdf

    b = laceleaf.open(tmp_path / "cited.bucket", create=True)
    pdf = make_pdf(tmp_path / "award.pdf", ["Clark Dietz change order", "Harbor dredge contract"])
    b.add_files("files", [pdf])
    unit = b["files"].rows()[0]["unit_ref"]
    first = b.cite(unit, page=1, start=0, end=11)
    second = b.cite(unit, page=2, start=0, end=13)
    b.add_table("clips", [{"id": 1, "cite": first}, {"id": 2, "cite": second}], key="id")
    return b, {"first": first.ref, "second": second.ref}


def test_ref_alone_fetches_and_shows_the_citation(cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path) -> None:
    b, refs = cited
    body = f'<laceleaf-citation id="a" ref="{refs["first"]}"></laceleaf-citation>'
    script = r"""
main(async (page) => {
  await page.waitForSelector('#a .tc-page[data-state="loaded"]');
  const shown = await page.$eval("#a", (el) => ({
    quote: el.querySelector(".tc-quote")?.textContent, status: el.querySelector(".tc-item").dataset.status,
    src: el.querySelector(".tc-page").src, loading: el.hasAttribute("data-loading"), ref: el.ref,
    width: el.querySelector(".tc-page img").naturalWidth,
  }));
  assert.equal(shown.quote, "Clark Dietz");
  assert.equal(shown.status, "located");
  assert.match(shown.src, /^\/laceleaf\/page\//);
  assert.equal(shown.loading, false);
  assert.equal(shown.ref, DATA.first);
  assert.ok(shown.width > 0);
});
"""
    _run(b, tmp_path, body, refs, script)


def test_changing_ref_drops_a_late_answer_for_the_old_ref(cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path) -> None:
    b, refs = cited
    body = '<laceleaf-citation id="a"></laceleaf-citation>'
    script = r"""
main(async (page) => {
  // Hold the answer for the first ref until the second one is on screen.
  let release;
  const held = new Promise((r) => { release = r; });
  let sawFirst = false;
  const canceled = page.waitForEvent("requestfailed", (r) => r.url().includes(encodeURIComponent(DATA.first)));
  await page.route("**/laceleaf/citation?*", async (route) => {
    const ref = new URL(route.request().url()).searchParams.get("ref");
    if (ref === DATA.first) { sawFirst = true; await held; }
    await route.continue();
  });
  await page.evaluate(() => { document.getElementById("a").ref = DATA.first; });
  await page.waitForFunction(() => document.getElementById("a").hasAttribute("data-loading"));
  await page.evaluate(() => { document.getElementById("a").setAttribute("ref", DATA.second); });
  await page.waitForSelector('#a .tc-page[data-state="loaded"]');
  assert.equal(await page.$eval("#a .tc-quote", (q) => q.textContent), "Harbor dredge");
  assert.ok(sawFirst);
  release();
  // Wait for the first fetch to finish in the page, then check it changed nothing.
  await canceled;
  await page.waitForTimeout(300);
  assert.equal(await page.$eval("#a .tc-quote", (q) => q.textContent), "Harbor dredge");
  assert.equal(await page.$$eval("#a .tc-item", (items) => items.length), 1);
});
"""
    _run(b, tmp_path, body, refs, script)


def test_failed_ref_fetch_shows_an_error(cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path) -> None:
    b, refs = cited
    body = '<laceleaf-citation id="bad" ref="files:999#p1"></laceleaf-citation><laceleaf-citation id="down"></laceleaf-citation>'
    script = r"""
main(async (page) => {
  await page.waitForSelector('#bad .tc-item[data-status="error"], #bad .tc-item[data-status="gone"]');
  const bad = await page.$eval("#bad .tc-status", (s) => s.textContent);
  assert.ok(bad.length > 0 && bad !== "found", bad);
  assert.equal(await page.$eval("#bad", (el) => el.hasAttribute("data-loading")), false);

  await page.route("**/laceleaf/citation?*", (route) => route.abort());
  await page.evaluate(() => { document.getElementById("down").ref = DATA.first; });
  await page.waitForSelector('#down .tc-item[data-status="error"]');
  assert.match(await page.$eval("#down .tc-status", (s) => s.textContent), /could not load citation/);
}, { allow: /Failed to load resource/ });
"""
    _run(b, tmp_path, body, refs, script)


def test_ref_array_fetches_all_and_handles_attributes_switching_and_preupgrade(
    cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path
) -> None:
    b, refs = cited
    body = '<laceleaf-citation id="a"></laceleaf-citation>'
    data = {**refs, "obj": _cite(SHORT)}
    script = r"""
main(async (page) => {
  // Assigning an array of refs fetches all in parallel with default /laceleaf prefix and never corrupts the ref attribute.
  await page.evaluate(() => {
    const el = document.getElementById("a");
    el.ref = [DATA.first, "", null, "   ", DATA.second];
  });
  await page.waitForFunction(() => document.querySelectorAll('#a .tc-page[data-state="loaded"]').length === 2);
  const shown = await page.$eval("#a", (el) => ({
    quotes: [...el.querySelectorAll(".tc-quote")].map((q) => q.textContent),
    statuses: [...el.querySelectorAll(".tc-item")].map((it) => it.dataset.status),
    srcs: [...el.querySelectorAll(".tc-page")].map((p) => p.src),
    widths: [...el.querySelectorAll(".tc-page img")].map((img) => img.naturalWidth),
    hasAttr: el.hasAttribute("ref"),
    attr: el.getAttribute("ref"),
    ref: el.ref,
    loading: el.hasAttribute("data-loading"),
  }));
  assert.deepEqual(shown.quotes, ["Clark Dietz", "Harbor dredge"]);
  assert.deepEqual(shown.statuses, ["located", "located"]);
  for (const src of shown.srcs) assert.match(src, /^\/laceleaf\/page\/.*dpi=100/);
  assert.ok(shown.widths.every((w) => w > 0));
  assert.equal(shown.hasAttr, false);
  assert.equal(shown.attr, null);
  assert.deepEqual(shown.ref, [DATA.first, DATA.second]);
  assert.equal(shown.loading, false);

  // Changing dpi re-renders active array refs with the new dpi while keeping the /laceleaf default prefix.
  await page.evaluate(() => { document.getElementById("a").setAttribute("dpi", "150"); });
  await page.waitForFunction(() =>
    [...document.querySelectorAll('#a .tc-page[data-state="loaded"]')].every((p) => p.src.includes("dpi=150"))
    && document.querySelectorAll('#a .tc-page[data-state="loaded"]').length === 2
  );

  // Changing prefix re-fetches active array refs from the new prefix.
  const altHits = [];
  await page.route("**/alt/citations?*", async (route) => {
    altHits.push(...new URL(route.request().url()).searchParams.getAll("ref"));
    const target = route.request().url().replace("/alt/", "/laceleaf/");
    await route.continue({ url: target });
  });
  await page.route("**/alt/page/**", async (route) => {
    await route.continue({ url: route.request().url().replace("/alt/", "/laceleaf/") });
  });
  await page.evaluate(() => { document.getElementById("a").setAttribute("prefix", "/alt"); });
  await page.waitForFunction(() =>
    [...document.querySelectorAll('#a .tc-page[data-state="loaded"]')].every((p) => p.src.startsWith("/alt/page/"))
    && document.querySelectorAll('#a .tc-page[data-state="loaded"]').length === 2
  );
  assert.deepEqual(altHits.sort(), [DATA.first, DATA.second].sort());

  // Switching to direct `citation` clears ref state so later prefix/dpi changes never resurrect the discarded refs.
  const countBefore = altHits.length;
  await page.evaluate(() => {
    const el = document.getElementById("a");
    el.citation = DATA.obj;
    el.setAttribute("prefix", "/alt");
    el.setAttribute("dpi", "120");
  });
  await page.waitForSelector('#a .tc-page[data-state="loaded"]');
  await page.waitForTimeout(150);
  assert.equal(altHits.length, countBefore);
  assert.equal(await page.$eval("#a", (el) => el.ref), null);
  assert.deepEqual(await page.$$eval("#a .tc-quote", (qs) => qs.map((q) => q.textContent)), ["$128,400"]);

  // Pre-upgrade array `el.ref` resolves cleanly once defined and connected.
  await page.evaluate(() => {
    const late = document.createElement("laceleaf-citation-arr-late");
    late.id = "late";
    late.ref = [DATA.first, DATA.second];
    document.body.append(late);
    class LateArr extends customElements.get("laceleaf-citation") {}
    customElements.define("laceleaf-citation-arr-late", LateArr);
  });
  await page.waitForFunction(() => document.querySelectorAll('#late .tc-page[data-state="loaded"]').length === 2);
  assert.deepEqual(await page.$$eval("#late .tc-quote", (qs) => qs.map((q) => q.textContent)), ["Clark Dietz", "Harbor dredge"]);
  assert.equal(await page.$eval("#late", (el) => el.hasAttribute("ref")), false);
});
"""
    _run(b, tmp_path, body, data, script)


def test_ref_array_race_protection_clear_and_partial_error(
    cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path
) -> None:
    b, refs = cited
    body = '<laceleaf-citation id="a"></laceleaf-citation>'
    script = r"""
main(async (page) => {
  // Hold the first ref in flight while reassigning el.ref to [second].
  let release;
  const held = new Promise((r) => { release = r; });
  let sawFirst = false;
  const canceled = page.waitForEvent("requestfailed", (r) => r.url().includes(encodeURIComponent(DATA.first)));
  await page.route("**/laceleaf/citations?*", async (route) => {
    const ref = new URL(route.request().url()).searchParams.get("ref");
    if (ref === DATA.first) { sawFirst = true; await held; }
    await route.continue();
  });

  await page.evaluate(() => { document.getElementById("a").ref = [DATA.first, DATA.second]; });
  await page.waitForFunction(() => document.getElementById("a").hasAttribute("data-loading"));
  await page.evaluate(() => { document.getElementById("a").ref = [DATA.second]; });
  await page.waitForSelector('#a .tc-page[data-state="loaded"]');
  assert.deepEqual(await page.$$eval("#a .tc-quote", (qs) => qs.map((q) => q.textContent)), ["Harbor dredge"]);
  assert.ok(sawFirst);

  release();
  await canceled;
  await page.waitForTimeout(250);
  assert.deepEqual(await page.$$eval("#a .tc-quote", (qs) => qs.map((q) => q.textContent)), ["Harbor dredge"]);
  assert.equal(await page.$$eval("#a .tc-item", (items) => items.length), 1);
  await page.unroute("**/laceleaf/citations?*");

  // Clearing via [], null, and "" removes items, loading, and error states cleanly.
  for (const empty of [[], null, ""]) {
    await page.evaluate((val) => { document.getElementById("a").ref = val; }, empty);
    const state = await page.$eval("#a", (el) => ({
      items: el.querySelectorAll(".tc-item").length,
      loading: el.hasAttribute("data-loading"),
      empty: el.hasAttribute("data-empty"),
      ref: el.ref,
      hasAttr: el.hasAttribute("ref"),
    }));
    assert.deepEqual(state, { items: 0, loading: false, empty: true, ref: null, hasAttr: false });
  }

  // Partial failure in an array renders the good ref and surfaces a visible error for the bad ref.
  await page.evaluate(() => { document.getElementById("a").ref = [DATA.first, "files:999#p1"]; });
  await page.waitForFunction(() =>
    document.querySelectorAll("#a .tc-item").length === 2
    && !document.getElementById("a").hasAttribute("data-loading")
  );
  await page.waitForSelector('#a .tc-page[data-state="loaded"]');
  const mixed = await page.$$eval("#a .tc-item", (items) => items.map((it) => ({
    status: it.dataset.status,
    quote: it.querySelector(".tc-quote")?.textContent ?? null,
    statusText: it.querySelector(".tc-status")?.textContent ?? "",
  })));
  assert.equal(mixed[0].status, "located");
  assert.equal(mixed[0].quote, "Clark Dietz");
  assert.ok(mixed[1].status === "error" || mixed[1].status === "gone", JSON.stringify(mixed[1]));
  assert.ok(mixed[1].statusText.length > 0 && mixed[1].statusText !== "found", JSON.stringify(mixed[1]));
}, { allow: /Failed to load resource/ });
"""
    _run(b, tmp_path, body, refs, script)


def test_ref_accepts_a_json_list_and_citation_objects(cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path) -> None:
    b, refs = cited

    data = {**refs, "objs": [{"ref": refs["first"], "kind": "text_span"}, {"ref": refs["second"]}]}
    body = (
        f"<laceleaf-citation id=\"a\" ref='{json.dumps([refs['first'], refs['second']])}'></laceleaf-citation>"
        f"<laceleaf-citation id=\"b\" ref='{json.dumps(data['objs'])}'></laceleaf-citation>"
        '<laceleaf-citation id="c"></laceleaf-citation>'
    )
    script = r"""
main(async (page) => {
  await page.evaluate(() => { document.getElementById("c").ref = DATA.objs; });
  for (const id of ["a", "b", "c"]) {
    await page.waitForFunction((id) => document.querySelectorAll(`#${id} .tc-quote`).length === 2, id);
    assert.deepEqual(await page.$$eval(`#${id} .tc-quote`, (q) => q.map((e) => e.textContent)), ["Clark Dietz", "Harbor dredge"]);
  }
  assert.deepEqual(await page.$eval("#c", (el) => el.ref), [DATA.first, DATA.second]);
  let fetched = 0;
  await page.route("**/laceleaf/citation?*", (route) => { fetched += 1; return route.continue(); });
  await page.evaluate(() => { document.getElementById("a").setAttribute("ref", "[]"); });
  await page.waitForFunction(() => document.querySelectorAll("#a .tc-item").length === 0);
  assert.equal(fetched, 0);
  assert.equal(await page.$eval("#a", (el) => el.hasAttribute("data-loading")), false);
});
"""
    _run(b, tmp_path, body, data, script)


def test_for_attribute_shows_clicks_in_the_named_viewer(cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path) -> None:
    # Each citation holds its own small page viewer; `for` must reach the named one, not the first in the page.
    b, refs = cited
    body = (
        f'<laceleaf-citation id="c" for="source" ref="{refs["second"]}"></laceleaf-citation>'
        f'<laceleaf-citation id="plain" ref="{refs["first"]}"></laceleaf-citation>'
        '<div id="host"></div><laceleaf-page-viewer id="source"></laceleaf-page-viewer>'
    )
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    window.opened = 0;
    document.addEventListener("citation-open", () => { window.opened += 1; });
    // A shadow root with its own id="source": the citation inside it uses that one.
    const root = document.getElementById("host").attachShadow({ mode: "open" });
    root.innerHTML = `<laceleaf-citation id="inner" for="source" ref="${DATA.first}"></laceleaf-citation><laceleaf-page-viewer id="source"></laceleaf-page-viewer>`;
  });
  await page.waitForSelector("#c .tc-open");
  await page.waitForSelector("#plain .tc-open");
  const src = () => page.evaluate(() => document.getElementById("source").src || null);
  await page.$eval("#plain .tc-open", (b) => b.click());
  assert.equal(await src(), null);  // no `for`: only the event
  await page.$eval("#c .tc-open", (b) => b.click());
  await page.waitForFunction(() => document.getElementById("source").src);
  const second = await src();
  assert.equal(await page.evaluate(() => window.opened), 2);  // the event still fires
  await page.waitForFunction(() => document.getElementById("host").shadowRoot.querySelector("#inner .tc-open"));
  await page.evaluate(() => document.getElementById("host").shadowRoot.querySelector("#inner .tc-open").click());
  await page.waitForFunction(() => document.getElementById("host").shadowRoot.getElementById("source").src);
  const inner = await page.evaluate(() => document.getElementById("host").shadowRoot.getElementById("source").src);
  assert.notEqual(inner, second);  // page 1 went to the shadow root's viewer
  assert.equal(await src(), second);  // the document viewer kept page 2
});
"""
    _run(b, tmp_path, body, refs, script)


def test_for_waits_for_a_viewer_the_click_mounts(cited: tuple[laceleaf.Bucket, dict[str, str]], tmp_path: Path) -> None:
    # Like a generated view: the row's click handler waits on a slow query, then mounts the viewer the
    # citation names. The first click must still land, and a second row clicked before then wins.
    b, refs = cited
    body = (
        '<table><tbody>'
        f'<tr id="r1"><td><laceleaf-citation id="c1" for="source" ref="{refs["first"]}"></laceleaf-citation></td></tr>'
        f'<tr id="r2"><td><laceleaf-citation id="c2" for="source" ref="{refs["second"]}"></laceleaf-citation></td></tr>'
        '</tbody></table><div id="pane"></div>'
    )
    script = r"""
main(async (page) => {
  await page.evaluate(() => {
    const mount = () => setTimeout(() => {  // a render that awaits a query before drawing the viewer
      const pane = document.getElementById("pane");
      if (!pane.querySelector("#source")) pane.innerHTML = '<laceleaf-page-viewer id="source"></laceleaf-page-viewer>';
    }, 800);
    for (const id of ["r1", "r2"]) document.getElementById(id).addEventListener("click", mount);
  });
  await page.waitForSelector("#c1 .tc-open");
  await page.waitForSelector("#c2 .tc-open");
  const src = () => page.evaluate(() => document.getElementById("source")?.src || null);
  // One click on a row whose viewer does not exist yet.
  await page.$eval("#c1 .tc-open", (b) => b.click());
  await page.waitForFunction(() => document.getElementById("source")?.src);
  const first = await src();
  // Remove the viewer, then click row 1 and quickly row 2 before it comes back: row 2 wins.
  await page.evaluate(() => { document.getElementById("pane").innerHTML = ""; });
  await page.$eval("#c1 .tc-open", (b) => b.click());
  await page.$eval("#c2 .tc-open", (b) => b.click());
  await page.waitForFunction(() => document.getElementById("source")?.src);
  await new Promise((r) => setTimeout(r, 300));
  const second = await src();
  assert.notEqual(second, first);
  // With the viewer present, a click shows at once.
  await page.$eval("#c1 .tc-open", (b) => b.click());
  await page.waitForFunction((s) => document.getElementById("source").src !== s, second);
  assert.equal(await src(), first);
});
"""
    _run(b, tmp_path, body, refs, script)
