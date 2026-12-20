"""Browser tests for Lane 1: laceleaf-base.css standalone mechanics and dark-app/white-scan token overrides."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from ui_browser import needs_browser, run_browser, serve

import laceleaf


def _white_scan_data_uri() -> str:
    """A crisp white scanned page SVG with dark black text (for dark-app/white-scan readability checks)."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="1000" viewBox="0 0 800 1000">'
        '<rect width="800" height="1000" fill="#ffffff"/>'
        '<text x="80" y="220" font-family="serif" font-size="36" fill="#000000">rezoning permit</text>'
        '<text x="80" y="420" font-family="serif" font-size="36" fill="#000000">parcel 14-B</text>'
        "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _html(stylesheet: str, extra_style: str, body: str, data: object) -> str:
    payload = json.dumps(data).replace("</", "<\\/")
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f'<link rel="stylesheet" href="{stylesheet}">'
        f"<style>{extra_style}</style></head><body>"
        f"<script>window.DATA = {payload};</script>{body}</body></html>"
    )


@needs_browser
def test_dark_app_white_scan_highlight_tokens_zoom_radius_and_tc_page_width(tmp_path: Path) -> None:
    """In a dark app with a white scan, highlight fill tokens override independently and zoom stays aligned."""
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    data = {"scan": _white_scan_data_uri()}
    extra_style = """
    :root {
      --laceleaf-bg: #111318;
      --laceleaf-bg-muted: #1a1d24;
      --laceleaf-bg-selected: #172554;
      --laceleaf-text: #f1f5f9;
      --laceleaf-text-muted: #94a3b8;
      --laceleaf-border: #2a2f3a;
      --laceleaf-accent: #38bdf8;
      --laceleaf-highlight: #d97706;
      --laceleaf-highlight-bg: rgba(245, 158, 11, 0.28);
      --laceleaf-highlight-active: #ea580c;
      --laceleaf-highlight-active-bg: rgba(234, 88, 12, 0.32);
      --laceleaf-radius: 6px;
      --tc-page-width: 180px;
    }
    body { background: var(--laceleaf-bg); color: var(--laceleaf-text); margin: 12px; }
    #stage { width: 400px; }
    """
    body = """
    <div id="stage"><laceleaf-page-viewer id="viewer"></laceleaf-page-viewer></div>
    <laceleaf-citation id="cite"></laceleaf-citation>
    <laceleaf-gallery id="gal"></laceleaf-gallery>
    <laceleaf-player id="player" audio></laceleaf-player>
    <laceleaf-filter id="flt" for="tbl" key="ok">OK</laceleaf-filter>
    <laceleaf-entry id="ent" placeholder="Tag"></laceleaf-entry>
    <laceleaf-inspector id="insp"></laceleaf-inspector>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await Promise.all([
        "laceleaf-page-viewer",
        "laceleaf-citation",
        "laceleaf-gallery",
        "laceleaf-player",
        "laceleaf-filter",
        "laceleaf-entry",
        "laceleaf-inspector",
      ].map((t) => customElements.whenDefined(t)));

      const viewer = document.getElementById("viewer");
      viewer.src = window.DATA.scan;
      viewer.highlights = [
        { x0: 0.1, y0: 0.18, x1: 0.45, y1: 0.24, label: "rezoning permit" },
        { x0: 0.1, y0: 0.38, x1: 0.35, y1: 0.44, label: "parcel 14-B" },
      ];
      viewer.active = 0;

      const cite = document.getElementById("cite");
      cite.citation = {
        kind: "box",
        surface: "page",
        status: "located",
        file: "oakridge.pdf",
        page: 4,
        src: window.DATA.scan,
        quote: "rezoning permit",
        highlights: [{ x0: 0.1, y0: 0.18, x1: 0.45, y1: 0.24 }],
      };

      const gal = document.getElementById("gal");
      gal.items = [{ key: "p4", src: window.DATA.scan, label: "Page 4", badge: "p.4" }];

      const insp = document.getElementById("insp");
      insp.data = { row_ref: "r:1", fields: [{ name: "category", value: "Zoning", citations: [] }] };

      await new Promise((resolve) => {
        const check = () => {
          if (viewer.dataset.state === "loaded") resolve();
          else setTimeout(check, 20);
        };
        check();
      });
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const res = await page.evaluate(async () => {
    const stage = document.getElementById("stage");
    const viewer = document.getElementById("viewer");
    const img = viewer.querySelector(".laceleaf-page-image");
    const boxes = [...viewer.querySelectorAll(".laceleaf-page-box")];
    const activeStyle = getComputedStyle(boxes[0]);
    const idleStyle = getComputedStyle(boxes[1]);

    function measureRel() {
      const ir = img.getBoundingClientRect();
      const br = boxes[0].getBoundingClientRect();
      return {
        imgW: ir.width,
        rx0: (br.left - ir.left) / ir.width,
        ry0: (br.top - ir.top) / ir.height,
        rx1: (br.right - ir.left) / ir.width,
        ry1: (br.bottom - ir.top) / ir.height,
      };
    }

    const at400 = measureRel();
    stage.style.width = "720px";
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const at720 = measureRel();
    stage.style.width = "280px";
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const at280 = measureRel();

    const tcPage = document.querySelector("#cite .tc-page");
    const radii = {
      playerBtn: getComputedStyle(document.querySelector("#player .tp-bar button")).borderRadius,
      galleryItem: getComputedStyle(document.querySelector("#gal .laceleaf-gallery-item")).borderRadius,
      filterBtn: getComputedStyle(document.querySelector("#flt .tf-button")).borderRadius,
      entryInput: getComputedStyle(document.querySelector("#ent .te-input")).borderRadius,
      inspectorInput: getComputedStyle(document.querySelector("#insp .ti-value")).borderRadius,
    };

    return {
      activeBg: activeStyle.backgroundColor,
      activeBorder: activeStyle.borderTopColor,
      idleBg: idleStyle.backgroundColor,
      idleBorder: idleStyle.borderTopColor,
      at400,
      at720,
      at280,
      tcPageWidth: getComputedStyle(tcPage).width,
      radii,
    };
  });

  // Translucent highlight fills honour --laceleaf-highlight-bg / --laceleaf-highlight-active-bg
  // independently from border colours, keeping white-scan black text readable underneath.
  assert.equal(res.idleBg, "rgba(245, 158, 11, 0.28)");
  assert.equal(res.idleBorder, "rgb(217, 119, 6)");
  assert.equal(res.activeBg, "rgba(234, 88, 12, 0.32)");
  assert.equal(res.activeBorder, "rgb(234, 88, 12)");

  // Zooming the viewer keeps boxes aligned to the normalized PDF coordinates without drift.
  assert.ok(res.at720.imgW > res.at400.imgW && res.at280.imgW < res.at400.imgW);
  for (const m of [res.at400, res.at720, res.at280]) {
    assert.ok(Math.abs(m.rx0 - 0.1) < 0.01, `rx0 drifted: ${m.rx0}`);
    assert.ok(Math.abs(m.ry0 - 0.18) < 0.01, `ry0 drifted: ${m.ry0}`);
    assert.ok(Math.abs(m.rx1 - 0.45) < 0.01, `rx1 drifted: ${m.rx1}`);
    assert.ok(Math.abs(m.ry1 - 0.24) < 0.01, `ry1 drifted: ${m.ry1}`);
  }

  // :root { --tc-page-width: 180px } reaches <laceleaf-citation> instead of being shadowed.
  assert.equal(res.tcPageWidth, "180px");

  // :root { --laceleaf-radius: 6px } applies consistently across controls.
  for (const [k, v] of Object.entries(res.radii)) {
    assert.equal(v, "6px", `${k} border-radius was ${v}`);
  }
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
def test_laceleaf_base_css_structural_mechanics_without_visual_chrome(tmp_path: Path) -> None:
    """Loading only laceleaf-base.css keeps positioning, scroll, and [hidden] working with zero chrome to undo."""
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    data = {"scan": _white_scan_data_uri()}
    extra_style = """
    /* Simulate an unlayered page or Tailwind utility class that sets display on tr/badges and styles cards. */
    tr { display: table-row; }
    .flag-pill { display: inline-flex; }
    .custom-card { padding: 14px; border-radius: 12px; background: rgb(250, 248, 245); }
    #viewer-wrap { width: 360px; }
    #tx-wrap { height: 90px; }
    """
    body = """
    <div id="viewer-wrap"><laceleaf-page-viewer id="viewer"></laceleaf-page-viewer></div>
    <laceleaf-player id="player" audio></laceleaf-player>
    <div id="tx-wrap"><laceleaf-transcript id="tx"></laceleaf-transcript></div>
    <laceleaf-gallery id="gal"></laceleaf-gallery>
    <laceleaf-gallery id="gal-tpl">
      <template>
        <div class="custom-card">
          <span class="flag-pill" data-show="flagged">Flagged</span>
          <span data-text="label"></span>
        </div>
      </template>
    </laceleaf-gallery>
    <laceleaf-gallery id="strip" layout="strip"></laceleaf-gallery>
    <laceleaf-table id="tbl" key="id">
      <template><tr><td data-text="name"></td></tr></template>
    </laceleaf-table>
    <laceleaf-citation id="cite"></laceleaf-citation>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await Promise.all([
        "laceleaf-page-viewer",
        "laceleaf-player",
        "laceleaf-transcript",
        "laceleaf-gallery",
        "laceleaf-table",
        "laceleaf-citation",
      ].map((t) => customElements.whenDefined(t)));

      const viewer = document.getElementById("viewer");
      viewer.src = window.DATA.scan;
      viewer.highlights = [{ x0: 0.1, y0: 0.18, x1: 0.45, y1: 0.24 }];

      const tx = document.getElementById("tx");
      tx.segments = Array.from({ length: 12 }, (_, i) => ({ t0: i, t1: i + 1, text: `Line ${i}` }));

      const gal = document.getElementById("gal");
      gal.items = [{ key: "a", src: window.DATA.scan, label: "Doc A", badge: "p.1" }];
      gal.querySelector(".laceleaf-gallery-item").classList.add("custom-card");

      const galTpl = document.getElementById("gal-tpl");
      galTpl.items = [
        { key: "t1", label: "Clip 1", flagged: true },
        { key: "t2", label: "Clip 2", flagged: false },
      ];

      const strip = document.getElementById("strip");
      strip.items = [{ key: "a", src: window.DATA.scan, label: "Doc A" }];

      const tbl = document.getElementById("tbl");
      tbl.rows = [{ id: "1", name: "Keep" }, { id: "2", name: "Hide" }];
      tbl.filter = (r) => r.id === "1";

      const cite = document.getElementById("cite");
      cite.citation = { kind: "text_span", status: "located", file: "a.txt", quote: "Keep" };

      await new Promise((resolve) => {
        const check = () => {
          if (viewer.dataset.state === "loaded") resolve();
          else setTimeout(check, 20);
        };
        check();
      });
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const res = await page.evaluate(() => {
    const viewer = document.getElementById("viewer");
    const img = viewer.querySelector(".laceleaf-page-image");
    const box = viewer.querySelector(".laceleaf-page-box");
    const ir = img.getBoundingClientRect();
    const br = box.getBoundingClientRect();

    const rows = [...document.querySelectorAll("#tbl .tt-row")];
    const hiddenProbe = document.createElement("div");
    hiddenProbe.className = "flag-pill";
    hiddenProbe.hidden = true;
    document.getElementById("tbl").append(hiddenProbe);
    const hiddenProbeDisplay = getComputedStyle(hiddenProbe).display;
    hiddenProbe.remove();
    const txList = document.querySelector("#tx .laceleaf-transcript-segments");
    const tcItem = document.querySelector("#cite .tc-item");
    const galItem = document.querySelector("#gal .laceleaf-gallery-item");
    const tplTiles = [...document.querySelectorAll("#gal-tpl .laceleaf-gallery-item")];

    return {
      boxPos: getComputedStyle(box).position,
      rx0: (br.left - ir.left) / ir.width,
      ry0: (br.top - ir.top) / ir.height,
      audioMediaDisplay: getComputedStyle(document.querySelector("#player .tp-media")).display,
      txOverflowY: getComputedStyle(txList).overflowY,
      txBorderTop: getComputedStyle(txList).borderTopWidth,
      galGridDisplay: getComputedStyle(document.querySelector("#gal .laceleaf-gallery-list")).display,
      stripDisplay: getComputedStyle(document.querySelector("#strip .laceleaf-gallery-list")).display,
      galCustomPadding: getComputedStyle(galItem).paddingTop,
      galCustomRadius: getComputedStyle(galItem).borderRadius,
      galCustomBg: getComputedStyle(galItem).backgroundColor,
      tplCursor: getComputedStyle(tplTiles[0]).cursor,
      tplBorderTop: getComputedStyle(tplTiles[0]).borderTopWidth,
      tplShownFlag: getComputedStyle(tplTiles[0].querySelector(".flag-pill")).display,
      tplHiddenFlag: getComputedStyle(tplTiles[1].querySelector(".flag-pill")).display,
      shownKeys: rows.map((r) => r.dataset.key),
      keptRowVisible: rows[0] ? getComputedStyle(rows[0]).display !== "none" : false,
      hiddenProbeDisplay,
      tcItemBg: getComputedStyle(tcItem).backgroundColor,
    };
  });

  // Structural mechanics all work with laceleaf-base.css alone.
  assert.equal(res.boxPos, "absolute");
  assert.ok(Math.abs(res.rx0 - 0.1) < 0.01);
  assert.ok(Math.abs(res.ry0 - 0.18) < 0.01);
  assert.equal(res.audioMediaDisplay, "none");
  assert.equal(res.txOverflowY, "auto");
  assert.equal(res.galGridDisplay, "grid");
  assert.equal(res.stripDisplay, "flex");
  assert.deepEqual(res.shownKeys, ["1"]);
  assert.equal(res.keptRowVisible, true);
  assert.equal(res.hiddenProbeDisplay, "none");
  assert.equal(res.tplCursor, "pointer");
  assert.equal(res.tplShownFlag, "flex");
  assert.equal(res.tplHiddenFlag, "none");

  // Zero default visual chrome imposed by laceleaf-base.css; author utility styles win cleanly.
  assert.equal(res.txBorderTop, "0px");
  assert.equal(res.tplBorderTop, "0px");
  assert.equal(res.tcItemBg, "rgba(0, 0, 0, 0)");
  assert.equal(res.galCustomPadding, "14px");
  assert.equal(res.galCustomRadius, "12px");
  assert.equal(res.galCustomBg, "rgb(250, 248, 245)");
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-base.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
def test_per_element_highlight_color_derives_fill_at_box_and_honors_explicit_override(tmp_path: Path) -> None:
    """Setting --laceleaf-highlight / --laceleaf-highlight-active on one viewer derives its fill locally,
    while explicit --laceleaf-highlight-bg / --laceleaf-highlight-active-bg overrides still win (#15097)."""
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    data = {"scan": _white_scan_data_uri()}
    extra_style = """
    #v2 {
      --laceleaf-highlight: rgb(0, 0, 255);
      --laceleaf-highlight-active: rgb(0, 128, 0);
    }
    #v3 {
      --laceleaf-highlight: rgb(0, 0, 255);
      --laceleaf-highlight-bg: rgba(255, 0, 0, 0.4);
      --laceleaf-highlight-active: rgb(0, 128, 0);
      --laceleaf-highlight-active-bg: rgba(128, 0, 128, 0.5);
    }
    #tv2 {
      --laceleaf-highlight: rgb(0, 0, 255);
      --laceleaf-highlight-active: rgb(0, 128, 0);
    }
    #cite2 {
      --laceleaf-highlight: rgb(0, 0, 255);
    }
    .col { width: 240px; display: inline-block; vertical-align: top; }
    """
    body = """
    <div class="col"><laceleaf-page-viewer id="v1"></laceleaf-page-viewer></div>
    <div class="col"><laceleaf-page-viewer id="v2"></laceleaf-page-viewer></div>
    <div class="col"><laceleaf-page-viewer id="v3"></laceleaf-page-viewer></div>
    <laceleaf-text-view id="tv1"></laceleaf-text-view>
    <laceleaf-text-view id="tv2"></laceleaf-text-view>
    <laceleaf-citation id="cite1"></laceleaf-citation>
    <laceleaf-citation id="cite2"></laceleaf-citation>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await Promise.all([
        "laceleaf-page-viewer",
        "laceleaf-text-view",
        "laceleaf-citation",
      ].map((t) => customElements.whenDefined(t)));

      const boxes = [
        { x0: 0.1, y0: 0.18, x1: 0.45, y1: 0.24 },
        { x0: 0.1, y0: 0.38, x1: 0.35, y1: 0.44 },
      ];
      for (const id of ["v1", "v2", "v3"]) {
        const v = document.getElementById(id);
        v.src = window.DATA.scan;
        v.highlights = boxes;
        v.active = 0;
      }
      for (const id of ["tv1", "tv2"]) {
        const tv = document.getElementById(id);
        tv.text = "alpha beta gamma";
        tv.spans = [
          { start: 0, end: 5 },
          { start: 6, end: 10 },
          { start: 8, end: 16 },
        ];
        tv.active = 0;
      }
      for (const id of ["cite1", "cite2"]) {
        const c = document.getElementById(id);
        c.citation = { kind: "text_span", status: "located", file: "a.txt", text: "alpha beta", quote: "beta" };
      }

      await new Promise((resolve) => {
        const check = () => {
          if (["v1", "v2", "v3"].every((id) => document.getElementById(id).dataset.state === "loaded")) resolve();
          else setTimeout(check, 20);
        };
        check();
      });
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const res = await page.evaluate(() => {
    const readViewer = (id) => {
      const boxes = [...document.querySelectorAll(`#${id} .laceleaf-page-box`)];
      return {
        activeBorder: getComputedStyle(boxes[0]).borderTopColor,
        activeBg: getComputedStyle(boxes[0]).backgroundColor,
        idleBorder: getComputedStyle(boxes[1]).borderTopColor,
        idleBg: getComputedStyle(boxes[1]).backgroundColor,
      };
    };
    const readTv = (id) => {
      const marks = [...document.querySelectorAll(`#${id} mark.laceleaf-span`)];
      return {
        activeBg: getComputedStyle(marks.find((m) => m.hasAttribute("data-active"))).backgroundColor,
        idleBg: getComputedStyle(marks.find((m) => !m.hasAttribute("data-active") && !m.hasAttribute("data-overlap"))).backgroundColor,
        overlapBg: getComputedStyle(marks.find((m) => m.hasAttribute("data-overlap"))).backgroundColor,
      };
    };
    const expectedMix = (expr) => {
      const probe = document.createElement("div");
      probe.style.backgroundColor = expr;
      document.body.append(probe);
      const val = getComputedStyle(probe).backgroundColor;
      probe.remove();
      return val;
    };
    return {
      v1: readViewer("v1"),
      v2: readViewer("v2"),
      v3: readViewer("v3"),
      tv1: readTv("tv1"),
      tv2: readTv("tv2"),
      cite1Bg: getComputedStyle(document.querySelector("#cite1 mark")).backgroundColor,
      cite2Bg: getComputedStyle(document.querySelector("#cite2 mark")).backgroundColor,
      expectedBlue25: expectedMix("color-mix(in srgb, rgb(0, 0, 255) 25%, transparent)"),
      expectedGreen25: expectedMix("color-mix(in srgb, rgb(0, 128, 0) 25%, transparent)"),
    };
  });

  // Per-viewer --laceleaf-highlight / --laceleaf-highlight-active derives fill locally (not frozen on :root).
  assert.notEqual(res.v2.idleBg, res.v1.idleBg);
  assert.notEqual(res.v2.activeBg, res.v1.activeBg);
  assert.equal(res.v2.idleBorder, "rgb(0, 0, 255)");
  assert.equal(res.v2.activeBorder, "rgb(0, 128, 0)");
  assert.equal(res.v2.idleBg, res.expectedBlue25);
  assert.equal(res.v2.activeBg, res.expectedGreen25);

  // Explicit --laceleaf-highlight-bg / --laceleaf-highlight-active-bg overrides still win.
  assert.equal(res.v3.idleBg, "rgba(255, 0, 0, 0.4)");
  assert.equal(res.v3.activeBg, "rgba(128, 0, 128, 0.5)");

  // Same local derivation holds for <laceleaf-text-view> (idle, overlap, active) and <laceleaf-citation>.
  assert.notEqual(res.tv2.idleBg, res.tv1.idleBg);
  assert.notEqual(res.tv2.activeBg, res.tv1.activeBg);
  assert.notEqual(res.tv2.overlapBg, res.tv1.overlapBg);
  assert.notEqual(res.tv2.overlapBg, "rgba(0, 0, 0, 0)");
  assert.notEqual(res.cite2Bg, res.cite1Bg);
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)
