"""Headless Chromium tests for #15190 (3 small single-app polish fixes):
1. <laceleaf-page-viewer> copies box.id and box.kind onto .laceleaf-page-box as data-id / data-kind.
2. <laceleaf-text-view dir="rtl"> respects explicit host dir even when line 1 starts with an LTR token.
3. <laceleaf-gallery layout="strip"> with a <template> sizes chips to content (flex: 0 0 auto) while
   default <button> strip tiles keep flex: 0 0 132px.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from ui_browser import needs_browser, run_browser, serve

import laceleaf


def _white_scan_data_uri() -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="500" viewBox="0 0 400 500">'
        '<rect width="400" height="500" fill="#ffffff"/>'
        "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _html(stylesheet: str, body: str, data: object) -> str:
    payload = json.dumps(data).replace("</", "<\\/")
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f'<link rel="stylesheet" href="{stylesheet}"></head><body>'
        f"<script>window.DATA = {payload};</script>{body}</body></html>"
    )


@needs_browser
def test_page_viewer_box_data_attrs_text_view_dir_and_strip_template_sizing(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    data = {"scan": _white_scan_data_uri()}
    body = """
    <laceleaf-page-viewer id="viewer" style="width: 300px"></laceleaf-page-viewer>
    <laceleaf-text-view id="tv-auto"></laceleaf-text-view>
    <laceleaf-text-view id="tv-rtl" dir="rtl" style="width: 320px"></laceleaf-text-view>
    <laceleaf-gallery id="gal-default" layout="strip" style="width: 500px"></laceleaf-gallery>
    <laceleaf-gallery id="gal-tpl" layout="strip" style="width: 500px">
      <template><div class="chip" style="padding: 4px 10px; white-space: nowrap;"><span data-text="label"></span></div></template>
    </laceleaf-gallery>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await Promise.all([
        "laceleaf-page-viewer",
        "laceleaf-text-view",
        "laceleaf-gallery",
      ].map((t) => customElements.whenDefined(t)));

      const viewer = document.getElementById("viewer");
      viewer.src = window.DATA.scan;
      viewer.highlights = [
        { x0: 0.1, y0: 0.1, x1: 0.4, y1: 0.16, id: "vendor-1", kind: "vendor", label: "Apex" },
        { x0: 0.1, y0: 0.2, x1: 0.3, y1: 0.26, id: "amt-1", kind: "amount", label: "$142,500" },
      ];

      const tvAuto = document.getElementById("tv-auto");
      tvAuto.text = "تأخير التخليص الجمركي";
      const tvRtl = document.getElementById("tv-rtl");
      // Starts with Latin ASCII ("PDF:") before Arabic text; explicit dir="rtl" must force RTL alignment.
      tvRtl.text = "PDF: تأخير التخليص";
      tvRtl.spans = [{ start: 5, end: 10 }];

      const galDef = document.getElementById("gal-default");
      galDef.items = [{ key: "d1", src: window.DATA.scan, label: "Page 1" }];

      const galTpl = document.getElementById("gal-tpl");
      galTpl.items = [
        { key: "c1", label: "manifest_p1_2024_customs_port_authority.pdf" },
        { key: "c2", label: "a.pdf" },
      ];

      await new Promise((resolve) => {
        const check = () => {
          if (viewer.dataset.state === "loaded") resolve();
          else setTimeout(check, 20);
        };
        check();
      });
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const res = await page.evaluate(() => {
    const boxes = [...document.querySelectorAll("#viewer .laceleaf-page-box")].map((b) => ({
      id: b.dataset.id ?? null,
      kind: b.dataset.kind ?? null,
    }));

    const autoBody = document.querySelector("#tv-auto .laceleaf-text-body");
    const autoLine = autoBody.querySelector(".cm-line");
    const rtlBody = document.querySelector("#tv-rtl .laceleaf-text-body");
    const rtlLine = rtlBody.querySelector(".cm-line");
    const rtlMark = rtlBody.querySelector("mark.laceleaf-span");
    const rtlBox = rtlBody.getBoundingClientRect();
    const markBox = rtlMark.getBoundingClientRect();

    // Also test dynamically removing dir="rtl" restores auto/plaintext
    const tvRtl = document.getElementById("tv-rtl");
    const dirBeforeRemove = rtlBody.getAttribute("dir");
    const bidiBeforeRemove = getComputedStyle(rtlLine).unicodeBidi;
    const rtlComputedDir = getComputedStyle(rtlBody).direction;
    tvRtl.removeAttribute("dir");
    const dirAfterRemove = rtlBody.getAttribute("dir");
    const bidiAfterRemove = getComputedStyle(rtlLine).unicodeBidi;

    const defTile = document.querySelector("#gal-default .laceleaf-gallery-item");
    const tplTiles = [...document.querySelectorAll("#gal-tpl .laceleaf-gallery-item")];

    return {
      boxes,
      autoDir: autoBody.getAttribute("dir"),
      autoBidi: getComputedStyle(autoLine).unicodeBidi,
      dirBeforeRemove,
      bidiBeforeRemove,
      rtlComputedDir,
      // Under RTL on a 320px box, a short 18-char line starts near the RIGHT edge (markBox.right > rtlBox.left + 200).
      markRightOffsetFromLeft: markBox.right - rtlBox.left,
      dirAfterRemove,
      bidiAfterRemove,
      defFlexBasis: getComputedStyle(defTile).flexBasis,
      tplFlexBasis: getComputedStyle(tplTiles[0]).flexBasis,
      tplWideW: tplTiles[0].getBoundingClientRect().width,
      tplShortW: tplTiles[1].getBoundingClientRect().width,
    };
  });

  // 1. Page viewer box data-id / data-kind
  assert.deepEqual(res.boxes, [
    { id: "vendor-1", kind: "vendor" },
    { id: "amt-1", kind: "amount" },
  ]);

  // 2. Text view explicit host dir="rtl" overrides dir="auto" + plaintext
  assert.equal(res.autoDir, "auto");
  assert.equal(res.autoBidi, "plaintext");
  assert.equal(res.dirBeforeRemove, "rtl");
  assert.equal(res.bidiBeforeRemove, "isolate");
  assert.equal(res.rtlComputedDir, "rtl");
  assert.ok(res.markRightOffsetFromLeft > 180, `expected RTL text aligned toward right edge, got ${res.markRightOffsetFromLeft}`);
  assert.equal(res.dirAfterRemove, "auto");
  assert.equal(res.bidiAfterRemove, "plaintext");

  // 3. Strip gallery default <button> keeps 132px; templated chip sizes to content (flex-basis: auto)
  assert.equal(res.defFlexBasis, "132px");
  assert.equal(res.tplFlexBasis, "auto");
  assert.ok(res.tplWideW > 200, `expected wide chip to size past 132px, got ${res.tplWideW}`);
  assert.ok(res.tplShortW < 100, `expected short chip to stay under 100px, got ${res.tplShortW}`);
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-base.css", body, data)) as url:
        run_browser(script, url, data, tmp_path)
