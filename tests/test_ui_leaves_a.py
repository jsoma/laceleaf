"""Standalone headless Chromium checks for <laceleaf-transcript>, <laceleaf-text-view>, and <laceleaf-gallery>."""
from __future__ import annotations

import base64
import functools
import http.server
import json
import os
import shutil
import struct
import subprocess
import threading
import zlib
from pathlib import Path

import pytest

NODE = "/usr/bin/node"
STATIC = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"

needs_browser = pytest.mark.skipif(
    not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()),
    reason="node, playwright-core, or chromium not available",
)


def _tiny_png(r: int, g: int, b: int) -> bytes:
    """Create a valid 4x4 RGB PNG without external dependencies."""
    width, height = 4, 4
    raw = b"".join(b"\x00" + bytes([r, g, b]) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


BROWSER_SCRIPT = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const page = await browser.newPage({ viewport: { width: 960, height: 760 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true);

    // 0. A transcript inside a fixed-height box, with no size of its own, scrolls its own list to the playing line
    const boxed = await page.evaluate(() => {
      const box = document.querySelector("#box");
      const tx = document.querySelector("#tx-boxed");
      tx.time = 20.5;
      return { box: box.scrollTop, list: tx.querySelector(".laceleaf-transcript-segments").scrollTop };
    });
    assert.equal(boxed.box, 0, "the surrounding box should not scroll");
    assert.ok(boxed.list > 0, `the transcript list should scroll to the playing line, got ${boxed.list}`);

    // 1. <laceleaf-transcript>: renders lines, follows time, respects manual scroll, emits segment-select
    const txCheck = await page.evaluate(async () => {
      const tx = document.querySelector("#tx");
      const list = tx.querySelector(".laceleaf-transcript-segments");
      const items = [...tx.querySelectorAll(".laceleaf-segment")];
      const disabledCount = items.filter((el) => el.getAttribute("aria-disabled") === "true").length;

      // Follow playback time to a lower segment -> auto-scrolls list
      tx.time = 20.5;
      const activeAfterTime = tx.active;
      const activeText = tx.activeSegment?.text;
      const scrollAfterFollow = list.scrollTop;
      const activeAttr = items[20].hasAttribute("data-active");

      // Reader scrolls manually back to top -> subsequent time update highlights without yanking scrollTop
      list.dispatchEvent(new WheelEvent("wheel", { deltaY: -400 }));
      list.scrollTop = 0;
      list.dispatchEvent(new Event("scroll"));
      tx.time = 22.5;
      const activeAfterHold = tx.active;
      const scrollAfterHold = list.scrollTop;

      // Clicking a segment emits segment-select and updates active
      const seen = [];
      const onSelect = (e) => seen.push(e.detail);
      tx.addEventListener("segment-select", onSelect);
      items[2].click();

      // Cancelable segment-select preserves active
      const cancelOnce = (e) => e.preventDefault();
      tx.addEventListener("segment-select", cancelOnce, { once: true });
      items[4].click();
      const activeAfterCancel = tx.active;

      // Keyboard ArrowDown + Enter from item 2 -> selects item 3
      items[2].focus();
      items[2].dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
      const focusedAfterArrow = document.activeElement?.dataset?.index;
      document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      const activeAfterEnter = tx.active;

      // Dragging a text selection does not emit segment-select
      const countBeforeDrag = seen.length;
      const textNode = items[1].querySelector(".laceleaf-segment-text").firstChild;
      const range = document.createRange();
      range.setStart(textNode, 0);
      range.setEnd(textNode, 4);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      items[1].click();
      sel.removeAllRanges();
      const countAfterDrag = seen.length;

      return {
        total: items.length,
        disabledCount,
        activeAfterTime,
        activeText,
        scrollAfterFollow,
        activeAttr,
        activeAfterHold,
        scrollAfterHold,
        firstDetail: seen[0],
        activeAfterCancel,
        focusedAfterArrow,
        activeAfterEnter,
        countBeforeDrag,
        countAfterDrag,
      };
    });

    assert.equal(txCheck.total, 26);
    assert.equal(txCheck.disabledCount, 1);
    assert.equal(txCheck.activeAfterTime, 20);
    assert.equal(txCheck.activeText, "Line 20 discussing budget.");
    assert.equal(txCheck.activeAttr, true);
    assert.ok(txCheck.scrollAfterFollow > 0, `expected transcript to scroll, got ${txCheck.scrollAfterFollow}`);
    assert.equal(txCheck.activeAfterHold, 22);
    assert.equal(txCheck.scrollAfterHold, 0, "manual scroll hold must not fight the reader");
    assert.equal(txCheck.firstDetail.index, 2);
    assert.equal(txCheck.firstDetail.t0, 2);
    assert.equal(txCheck.firstDetail.t1, 3);
    assert.equal(txCheck.firstDetail.segment.speaker, "Chair");
    assert.equal(txCheck.activeAfterCancel, 2);
    assert.equal(txCheck.focusedAfterArrow, "3");
    assert.equal(txCheck.activeAfterEnter, 3);
    assert.equal(txCheck.countAfterDrag, txCheck.countBeforeDrag);

    // 1b. Overlapping speech: [0, 10] with interjection [3, 5] checked at t=1, t=4, t=7, and gap t=11
    const overlapCheck = await page.evaluate(() => {
      const tx = document.querySelector("#tx-overlap");
      tx.time = 1;
      const at1 = tx.active;
      tx.time = 4;
      const at4 = tx.active;
      tx.time = 7;
      const at7 = tx.active;
      tx.time = 11;
      const at11 = tx.active;
      return { at1, at4, at7, at11 };
    });
    assert.deepEqual(overlapCheck, { at1: 0, at4: 1, at7: 0, at11: null });

    // 2. <laceleaf-text-view>: Python code-point offsets after emoji, overlap innermost selection, windowing, span-select
    const tvCheck = await page.evaluate(() => {
      const tv = document.querySelector("#tv");
      const marks = [...tv.querySelectorAll("mark.laceleaf-span")];
      const texts = marks.map((m) => m.textContent);
      const overlapMark = marks.find((m) => m.hasAttribute("data-overlap"));

      const seen = [];
      tv.addEventListener("span-select", (e) => seen.push(e.detail));
      overlapMark.click();
      const activeAfterOverlap = tv.active;

      // Cancelable span-select keeps active unchanged
      tv.addEventListener("span-select", (e) => e.preventDefault(), { once: true });
      marks[0].click();
      const activeAfterCancel = tv.active;

      // Windowed view
      const tvWin = document.querySelector("#tv-win");
      const winBody = tvWin.querySelector(".laceleaf-text-body");
      const winMarks = [...tvWin.querySelectorAll("mark.laceleaf-span")].map((m) => m.textContent);

      return {
        texts,
        overlapSpans: overlapMark?.dataset.spans,
        overlapIndex: overlapMark?.dataset.index,
        overlapId: overlapMark?.dataset.id,
        firstDetail: seen[0],
        activeAfterOverlap,
        activeAfterCancel,
        winText: winBody.textContent,
        winCutBefore: winBody.hasAttribute("data-cut-before"),
        winCutAfter: winBody.hasAttribute("data-cut-after"),
        winMarks,
      };
    });

    // "🎉 Budget 💰 amendment review" -> spans: [2, 8] "Budget", [11, 27] "amendment review", [11, 20] "amendment"
    assert.deepEqual(tvCheck.texts, ["Budget", "amendment", " review"]);
    assert.equal(tvCheck.overlapSpans, "1 2");
    assert.equal(tvCheck.overlapIndex, "2");
    assert.equal(tvCheck.overlapId, "occ-2");
    assert.equal(tvCheck.firstDetail.index, 2);
    assert.equal(tvCheck.firstDetail.span.label, "inner");
    assert.equal(tvCheck.activeAfterOverlap, 2);
    assert.equal(tvCheck.activeAfterCancel, 2);
    assert.equal(tvCheck.winText, "Budget 💰 amendment");
    assert.equal(tvCheck.winCutBefore, true);
    assert.equal(tvCheck.winCutAfter, true);
    assert.deepEqual(tvCheck.winMarks, ["Budget", "amendment"]);

    const remote = await page.evaluate(async () => {
      const tv = document.querySelector("#tv-win");
      const old = window.fetch;
      const calls = [];
      try {
        const story = Array.from("😀" + "a".repeat(20009) + "🌞Hi😀!");
        window.fetch = async (url) => {
          const start = Number(new URL(url, location.href).searchParams.get("start"));
          calls.push(start);
          return Response.json({start, total: story.length, text: story.slice(start, start + 20000).join("")});
        };
        await tv.open({relation:"books", column:"story", unit_ref:"books:1.0"},
                      {spans:[{start:20011, end:20014}]});
        await tv.showSpan(0);
        const marked = tv.querySelector("mark").textContent;
        tv.text = "local";
        await Promise.resolve();
        return [calls, marked, tv.textContent];
      } finally { window.fetch = old; }
    });
    assert.deepEqual(remote, [[0, 19511], "Hi😀", "local"]);

    // 3. <laceleaf-gallery>: grid and strip layouts, square corners, selection event, keyboard nav, error state
    await page.waitForSelector('#gal-grid .laceleaf-gallery-item[data-key="g1"][data-state="loaded"]');
    await page.waitForSelector('#gal-strip .laceleaf-gallery-item[data-key="s1"][data-state="loaded"]');
    await page.waitForSelector('#gal-grid .laceleaf-gallery-item[data-key="bad"][data-state="error"]');
    const galCheck = await page.evaluate(() => {
      const grid = document.querySelector("#gal-grid");
      const strip = document.querySelector("#gal-strip");
      const gridStyle = getComputedStyle(grid.querySelector(".laceleaf-gallery-list"));
      const stripStyle = getComputedStyle(strip.querySelector(".laceleaf-gallery-list"));
      const tileStyle = getComputedStyle(grid.querySelector(".laceleaf-gallery-item"));

      const seen = [];
      grid.addEventListener("item-select", (e) => seen.push(e.detail));
      const tiles = [...grid.querySelectorAll(".laceleaf-gallery-item")];
      tiles[1].click();
      const selectedAfterClick = grid.selected;
      const ariaPressed = tiles[1].getAttribute("aria-pressed");

      // Cancelable item-select keeps selected unchanged
      grid.addEventListener("item-select", (e) => e.preventDefault(), { once: true });
      tiles[0].click();
      const selectedAfterCancel = grid.selected;

      // Keyboard ArrowLeft + Enter -> selects tiles[0]
      tiles[1].focus();
      tiles[1].dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
      document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
      const selectedAfterKey = grid.selected;

      return {
        gridDisplay: gridStyle.display,
        stripDisplay: stripStyle.display,
        stripLayout: strip.dataset.layout,
        borderRadius: tileStyle.borderRadius,
        firstDetail: seen[0],
        selectedAfterClick,
        ariaPressed,
        selectedAfterCancel,
        selectedAfterKey,
        badgeText: tiles[0].querySelector(".laceleaf-gallery-badge")?.textContent,
      };
    });

    assert.equal(galCheck.gridDisplay, "grid");
    assert.equal(galCheck.stripDisplay, "flex");
    assert.equal(galCheck.stripLayout, "strip");
    assert.equal(galCheck.borderRadius, "0px");
    assert.equal(galCheck.firstDetail.key, "g2");
    assert.equal(galCheck.firstDetail.index, 1);
    assert.equal(galCheck.firstDetail.item.label, "Page 2");
    assert.equal(galCheck.selectedAfterClick, "g2");
    assert.equal(galCheck.ariaPressed, "true");
    assert.equal(galCheck.selectedAfterCancel, "g2");
    assert.equal(galCheck.selectedAfterKey, "g1");
    assert.equal(galCheck.badgeText, "p.1");

    assert.deepEqual(errors, [], `pageerrors: ${errors.join("; ")}`);
    console.log("ok");
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


PAGE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <link rel="stylesheet" href="laceleaf-ui.css">
  <style>
    #tx .laceleaf-transcript-segments, #tx-overlap .laceleaf-transcript-segments { max-height: 120px; }
    #box { height: 120px; overflow: auto; }
  </style>
</head>
<body>
  <laceleaf-transcript id="tx"></laceleaf-transcript>
  <laceleaf-transcript id="tx-overlap"></laceleaf-transcript>
  <div id="box"><laceleaf-transcript id="tx-boxed"></laceleaf-transcript></div>
  <laceleaf-text-view id="tv"></laceleaf-text-view>
  <laceleaf-text-view id="tv-win"></laceleaf-text-view>
  <laceleaf-gallery id="gal-grid" layout="grid"></laceleaf-gallery>
  <laceleaf-gallery id="gal-strip" layout="strip"></laceleaf-gallery>
<script>const DATA = __DATA__;</script>
<script type="module">
import "./index.js";

const tx = document.querySelector("#tx");
const segments = [];
for (let i = 0; i < 25; i += 1) {
  segments.push({
    id: `seg-${i}`,
    t0: i,
    t1: i + 1,
    speaker: i % 2 === 0 ? "Chair" : "Clerk",
    text: `Line ${i} discussing budget.`,
  });
}
segments.push({ text: "Unaligned note without timestamps" });
tx.segments = segments;

document.querySelector("#tx-boxed").segments = segments;
const txOverlap = document.querySelector("#tx-overlap");
txOverlap.segments = [
  { t0: 0, t1: 10, speaker: "Chair", text: "Continuing remarks through ten seconds." },
  { t0: 3, t1: 5, speaker: "Clerk", text: "Brief interjection." },
];

const tv = document.querySelector("#tv");
tv.text = "🎉 Budget 💰 amendment review";
tv.spans = [
  { start: 2, end: 8, label: "first", kind: "term" },
  { start: 11, end: 27, label: "outer", id: "occ-1" },
  { start: 11, end: 20, label: "inner", id: "occ-2" },
];

const tvWin = document.querySelector("#tv-win");
tvWin.text = "🎉 Budget 💰 amendment review";
tvWin.window = { start: 2, end: 20 };
tvWin.spans = [
  { start: 2, end: 8, label: "first" },
  { start: 11, end: 20, label: "second" },
];

const galGrid = document.querySelector("#gal-grid");
galGrid.items = [
  { key: "g1", src: "thumb1.png", label: "Page 1", sublabel: "agenda.pdf", badge: "p.1" },
  { key: "g2", src: DATA.dataUri, label: "Page 2", badge: "p.2" },
  { key: "bad", src: "missing.png", label: "Missing" },
];

const galStrip = document.querySelector("#gal-strip");
galStrip.items = [
  { key: "s1", src: "thumb1.png", label: "0:05", badge: "0:05" },
  { key: "s2", src: DATA.dataUri, label: "0:15", badge: "0:15" },
];

window.__ready = true;
</script>
</body>
</html>
"""


@needs_browser
def test_transcript_text_view_and_gallery_work_standalone(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    for asset in STATIC.iterdir():
        if asset.is_file() and not asset.name.startswith("."):
            shutil.copyfile(asset, site / asset.name)

    png1 = _tiny_png(40, 120, 200)
    png2 = _tiny_png(200, 120, 40)
    (site / "thumb1.png").write_bytes(png1)
    data = {"dataUri": "data:image/png;base64," + base64.b64encode(png2).decode("ascii")}
    (site / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")

    seen_paths: list[str] = []

    class _TrackingHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            super().do_GET()

        def log_message(self, *args: object) -> None:
            pass

    handler = functools.partial(_TrackingHandler, directory=str(site))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        script_path = tmp_path / "run.cjs"
        script_path.write_text(BROWSER_SCRIPT, encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(Path.home()),
            "PLAYWRIGHT": str(PLAYWRIGHT),
            "CHROME": str(CHROME),
            "URL": f"http://127.0.0.1:{server.server_address[1]}/index.html",
        }
        proc = subprocess.run([NODE, str(script_path)], capture_output=True, text=True, timeout=60, env=env, check=False)
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert proc.stdout.strip() == "ok"
    finally:
        server.shutdown()
        server.server_close()

    laceleaf_hits = [p for p in seen_paths if p.startswith("/laceleaf/")]
    assert laceleaf_hits == [], f"standalone elements must not hit /laceleaf/* routes: {laceleaf_hits}"
    assert "/thumb1.png" in seen_paths
