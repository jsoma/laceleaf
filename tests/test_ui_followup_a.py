"""Headless Chromium tests for Laceleaf UI Follow-up Lane A (#15127):
- Bug #1: laceleaf-player _laneClick/_wheel work when .tp-bands is hidden (no NaN seek).
- Bug #2 (initial scaled mount): laceleaf-player _drawWave preserves CSS layout-resolution canvas backing
  store when mounted inside CSS transform: scale(<1) (transform-only zoom transitions on a paused
  waveform are deferred because ResizeObserver, including device-pixel-content-box, does not fire on
  ancestor transform changes and polling would be disproportionate).
- Bug #4: laceleaf-text-view uses CodeMirror 6 viewport virtualization on >64KB text (rendering only visible lines and mounting far-end spans on scroll/jump).
- Bug #5: laceleaf-entry Tab-completion dispatches a bubbling input event.
- Base CSS: laceleaf-entry .te-input has min-width: 0 in laceleaf-base.css (while laceleaf-ui.css keeps 16em).
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

from ui_browser import needs_browser, run_browser, serve

import laceleaf


def _silent_wav_bytes(seconds: int = 60, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(rate)
        w.writeframes(b"\x80" * (seconds * rate))
    return buf.getvalue()


def _html(stylesheet: str, extra_style: str, body: str, data: object) -> str:
    payload = json.dumps(data).replace("</", "<\\/")
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f'<link rel="stylesheet" href="{stylesheet}">'
        f"<style>{extra_style}</style></head><body>"
        f"<script>window.DATA = {payload};</script>{body}</body></html>"
    )


@needs_browser
def test_player_hidden_bands_seek_and_scaled_canvas_backing_store(tmp_path: Path) -> None:
    """Clicking or wheel-zooming a player with hidden .tp-bands still seeks/zooms cleanly,
    and mounting inside CSS transform: scale(0.75) keeps full CSS-layout canvas width (#15127)."""
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(_silent_wav_bytes(60))
    b.add_files("audio", [wav])
    ref = b["audio"].rows()[0]["unit_ref"]
    data = {"src": f"/laceleaf/file/{ref}"}
    extra_style = """
    #p-nobands { width: 400px; }
    #p-nobands .tp-bands { display: none; }
    #scaled-stage { transform: scale(0.75); transform-origin: 0 0; width: 320px; }
    #p-scaled { width: 320px; }
    """
    body = """
    <laceleaf-player id="p-nobands" audio></laceleaf-player>
    <div id="scaled-stage"><laceleaf-player id="p-scaled" audio></laceleaf-player></div>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await customElements.whenDefined("laceleaf-player");
      const peaks = { peaks: Array.from({ length: 100 }, (_, i) => (i % 10) / 10), duration: 60 };
      const p1 = document.getElementById("p-nobands");
      const p2 = document.getElementById("p-scaled");
      p1.peaks = peaks;
      p2.peaks = peaks;
      p1.src = window.DATA.src;
      p2.src = window.DATA.src;
      await Promise.all([p1, p2].map((p) => new Promise((resolve) => {
        const done = () => { if (p.duration > 0) resolve(); };
        p.media.addEventListener("loadedmetadata", done, { once: true });
        done();
      })));
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  // 1. Click midpoint of .tp-lane when .tp-bands is display:none -> must seek near 5s, not NaN.
  const laneRect = await page.evaluate(() => {
    const r = document.querySelector("#p-nobands .tp-lane").getBoundingClientRect();
    return { left: r.left, top: r.top, width: r.width, height: r.height };
  });
  await page.mouse.click(laneRect.left + laneRect.width * 0.5, laneRect.top + laneRect.height * 0.5);
  await page.waitForTimeout(50);

  // Also test wheel zoom over .tp-lane with .tp-bands hidden -> view must stay finite and narrow.
  await page.mouse.move(laneRect.left + laneRect.width * 0.5, laneRect.top + laneRect.height * 0.5);
  await page.mouse.wheel(0, -120);
  await page.waitForTimeout(50);

  const res = await page.evaluate(() => {
    const p1 = document.getElementById("p-nobands");
    const p2 = document.getElementById("p-scaled");
    const c2 = p2.querySelector(".tp-wave");
    return {
      p1Time: p1.time,
      p1View: p1.view,
      c2ClientW: c2.clientWidth,
      c2ClientH: c2.clientHeight,
      c2CanvasW: c2.width,
      c2CanvasH: c2.height,
      dpr: window.devicePixelRatio || 1,
    };
  });

  assert.ok(Number.isFinite(res.p1Time), `expected finite time, got ${res.p1Time}`);
  assert.ok(Math.abs(res.p1Time - 30.0) < 0.6, `expected seek near 30.0s, got ${res.p1Time}`);
  assert.ok(Number.isFinite(res.p1View.t0) && Number.isFinite(res.p1View.t1));
  assert.ok(res.p1View.t1 - res.p1View.t0 < 60, `expected wheel zoom to narrow view, got ${JSON.stringify(res.p1View)}`);

  // 2. Under scale(0.75), canvas backing store must stay at least CSS layout width * dpr (not shrunk by 0.75).
  assert.ok(res.c2ClientW >= 300, `expected layout width >= 300, got ${res.c2ClientW}`);
  assert.ok(
    res.c2CanvasW >= Math.round(res.c2ClientW * res.dpr),
    `expected canvas.width (${res.c2CanvasW}) >= layout width*dpr (${Math.round(res.c2ClientW * res.dpr)})`,
  );
  assert.ok(
    res.c2CanvasH >= Math.round(res.c2ClientH * res.dpr),
    `expected canvas.height (${res.c2CanvasH}) >= layout height*dpr (${Math.round(res.c2ClientH * res.dpr)})`,
  );
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
def test_text_view_cm6_virtualization_entry_tab_input_and_base_min_width(tmp_path: Path) -> None:
    """laceleaf-text-view mounts CodeMirror 6, virtualizes >64KB text so rendered .cm-line count << total lines,
    and renders a far-end span on scroll/jump; laceleaf-entry Tab-completion dispatches input; laceleaf-base.css lets
    .te-input shrink to min-width: 0."""
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    line = "line of text for chunking test\n"
    total_lines = 2500
    tail_marker = "TAIL_SPAN_TARGET"
    big_text = (line * (total_lines - 10)) + f"final section {tail_marker} end\n" + (line * 9)  # > 64 KB
    tail_start = big_text.index(tail_marker)
    tail_end = tail_start + len(tail_marker)
    data = {
        "big": big_text,
        "totalLines": total_lines,
        "tailStart": tail_start,
        "tailEnd": tail_end,
        "tailMarker": tail_marker,
    }
    extra_style = """
    #tv-big { height: 240px; overflow: auto; }
    #narrow-search { width: 120px; display: flex; }
    #narrow-search laceleaf-entry { width: 100%; min-width: 0; }
    """
    body = """
    <laceleaf-text-view id="tv-short"></laceleaf-text-view>
    <laceleaf-text-view id="tv-big"></laceleaf-text-view>
    <div id="narrow-search"><laceleaf-entry id="ent" placeholder="Search"></laceleaf-entry></div>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await Promise.all(["laceleaf-text-view", "laceleaf-entry"].map((t) => customElements.whenDefined(t)));

      const tvShort = document.getElementById("tv-short");
      tvShort.text = "Authorized wire transfer via Meridian.";
      tvShort.spans = [{ start: 11, end: 37, label: "wire" }];

      const tvBig = document.getElementById("tv-big");
      tvBig.text = window.DATA.big;
      tvBig.spans = [
        { start: 0, end: 12, label: "head" },
        { start: window.DATA.tailStart, end: window.DATA.tailEnd, label: "tail" },
      ];

      const ent = document.getElementById("ent");
      ent.suggestions = ["Harborview Marine", "Harbor Pier"];

      await new Promise((r) => queueMicrotask(() => requestAnimationFrame(() => requestAnimationFrame(r))));
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const initial = await page.evaluate(() => {
    const shortBody = document.querySelector("#tv-short .laceleaf-text-body");
    const bigBody = document.querySelector("#tv-big .laceleaf-text-body");

    const ent = document.getElementById("ent");
    let hostInputs = 0;
    let inputEvents = 0;
    let seenVal = "";
    ent.addEventListener("input", () => { hostInputs += 1; seenVal = ent.value; });
    ent.input.addEventListener("input", () => { inputEvents += 1; });

    ent.input.focus();
    ent.value = "Harborv";
    ent.input.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));

    const entInputStyle = getComputedStyle(ent.input);
    const entInputRect = ent.input.getBoundingClientRect();

    return {
      shortHasCm: Boolean(shortBody.querySelector(".cm-editor")),
      bigHasCm: Boolean(bigBody.querySelector(".cm-editor")),
      bigRenderedLines: bigBody.querySelectorAll(".cm-line").length,
      tailMarkBeforeJump: Boolean(bigBody.querySelector('mark.laceleaf-span[data-spans~="1"]')),
      afterTabValue: ent.value,
      hostInputs,
      inputEvents,
      seenVal,
      entMinWidth: entInputStyle.minWidth,
      entRectW: entInputRect.width,
    };
  });

  // CodeMirror 6 mounted and virtualizes >64KB document (DOM .cm-line count << total line count).
  assert.equal(initial.shortHasCm, true);
  assert.equal(initial.bigHasCm, true);
  assert.ok(initial.bigRenderedLines > 0, `expected rendered .cm-line elements, got ${initial.bigRenderedLines}`);
  assert.ok(
    initial.bigRenderedLines < DATA.totalLines / 5,
    `expected CM6 virtualization to keep DOM lines << ${DATA.totalLines}, got ${initial.bigRenderedLines}`,
  );
  assert.equal(initial.tailMarkBeforeJump, false, "tail span should be virtualized off-screen before jump");

  // Jumping to the span near the end scrolls CM6 and renders its <mark> with data-active.
  const jumpOk = await page.evaluate(() => document.getElementById("tv-big").showSpan(1));
  assert.equal(jumpOk, true);
  await page.waitForSelector('#tv-big mark.laceleaf-span[data-spans~="1"][data-active]');
  const afterJump = await page.evaluate(() => {
    const big = document.getElementById("tv-big");
    const mark = big.querySelector('mark.laceleaf-span[data-spans~="1"]');
    return {
      text: mark?.textContent,
      active: mark?.hasAttribute("data-active"),
      pressed: mark?.getAttribute("aria-pressed"),
      scrollTop: big.scrollTop,
    };
  });
  assert.equal(afterJump.text, DATA.tailMarker);
  assert.equal(afterJump.active, true);
  assert.equal(afterJump.pressed, "true");
  assert.ok(afterJump.scrollTop > 0, `expected container to scroll down, got scrollTop=${afterJump.scrollTop}`);

  // Bug #5: Tab completion updates value and dispatches a bubbling input event.
  assert.equal(initial.afterTabValue, "Harborview Marine");
  assert.equal(initial.seenVal, "Harborview Marine");
  assert.equal(initial.hostInputs, 1);
  assert.equal(initial.inputEvents, 1);

  // Base CSS: laceleaf-entry .te-input shrinks inside a 120px wrapper (min-width: 0, not 16em).
  assert.equal(initial.entMinWidth, "0px");
  assert.ok(initial.entRectW <= 122, `expected compact entry input <= 122px, got ${initial.entRectW}`);
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-base.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
def test_text_view_cm6_keyboard_selection_crlf_and_reconnect(tmp_path: Path) -> None:
    """Verify CM6 <laceleaf-text-view> keyboard activation, drag-selection guard, CRLF offset fidelity,
    clean style inheritance, and disconnect/reconnect lifecycle."""
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    data: dict[str, object] = {}
    body = """
    <laceleaf-text-view id="tv"></laceleaf-text-view>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await customElements.whenDefined("laceleaf-text-view");
      const tv = document.getElementById("tv");
      tv.text = "alpha\\r\\nbeta gamma";
      tv.spans = [
        { start: 0, end: 5, label: "first" },
        { start: 7, end: 11, label: "second" },
      ];
      await new Promise((r) => queueMicrotask(() => requestAnimationFrame(r)));
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const res = await page.evaluate(() => {
    const tv = document.getElementById("tv");
    const marks = [...tv.querySelectorAll("mark.laceleaf-span")];
    const markTexts = marks.map((m) => m.textContent);
    const tabIndices = marks.map((m) => m.getAttribute("tabindex"));

    // Keyboard Enter and Space emit span-select and update active synchronously
    const events = [];
    tv.addEventListener("span-select", (e) => events.push(e.detail.index));
    marks[1].focus();
    marks[1].dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    const activeAfterEnter = tv.active;
    const pressedAfterEnter = tv.querySelector('mark.laceleaf-span[data-spans~="1"]')?.getAttribute("aria-pressed");

    marks[0].focus();
    marks[0].dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true }));
    const activeAfterSpace = tv.active;

    // Non-collapsed text selection skips span-select on click
    const countBeforeSelect = events.length;
    const textNode = tv.querySelector('mark.laceleaf-span[data-spans~="1"]').firstChild;
    const range = document.createRange();
    range.setStart(textNode, 0);
    range.setEnd(textNode, 3);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    tv.querySelector('mark.laceleaf-span[data-spans~="1"]').click();
    sel.removeAllRanges();
    const countAfterSelect = events.length;

    // CM6 inherits host font/transparent bg and strips default editor padding
    const scrollerFont = getComputedStyle(tv.querySelector(".cm-scroller")).fontFamily;
    const contentPaddingTop = getComputedStyle(tv.querySelector(".cm-content")).paddingTop;
    const linePaddingLeft = getComputedStyle(tv.querySelector(".cm-line")).paddingLeft;
    const hostFont = getComputedStyle(tv).fontFamily;

    // Disconnect destroys EditorView; reconnect recreates it cleanly with preserved state
    const parent = tv.parentElement;
    tv.remove();
    const cmAfterDisconnect = tv.querySelector(".cm-editor");
    parent.append(tv);
    const cmAfterReconnect = Boolean(tv.querySelector(".cm-editor"));
    const marksAfterReconnect = [...tv.querySelectorAll("mark.laceleaf-span")].map((m) => ({
      text: m.textContent,
      active: m.hasAttribute("data-active"),
    }));

    return {
      markTexts,
      tabIndices,
      events,
      activeAfterEnter,
      pressedAfterEnter,
      activeAfterSpace,
      countBeforeSelect,
      countAfterSelect,
      scrollerFont,
      hostFont,
      contentPaddingTop,
      linePaddingLeft,
      cmAfterDisconnect: Boolean(cmAfterDisconnect),
      cmAfterReconnect,
      marksAfterReconnect,
      scrollMissing: tv.scrollToSpan(99),
    };
  });

  assert.deepEqual(res.markTexts, ["alpha", "beta"]);
  assert.deepEqual(res.tabIndices, ["0", "0"]);
  assert.deepEqual(res.events, [1, 0]);
  assert.equal(res.activeAfterEnter, 1);
  assert.equal(res.pressedAfterEnter, "true");
  assert.equal(res.activeAfterSpace, 0);
  assert.equal(res.countAfterSelect, res.countBeforeSelect);
  assert.equal(res.scrollerFont, res.hostFont);
  assert.equal(res.contentPaddingTop, "0px");
  assert.equal(res.linePaddingLeft, "0px");
  assert.equal(res.cmAfterDisconnect, false);
  assert.equal(res.cmAfterReconnect, true);
  assert.deepEqual(res.marksAfterReconnect, [
    { text: "alpha", active: true },
    { text: "beta", active: false },
  ]);
  assert.equal(res.scrollMissing, false);
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", "", body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
def test_text_view_cm6_nearest_scroll_newline_tabstops_and_click_focus(tmp_path: Path) -> None:
    """Regression tests for CM6 <laceleaf-text-view>:
    1. scrollToSpan(0, { block: "nearest" }) does not re-center an already-visible span after rAF.
    2. Newline-leading multi-line span gets exactly 1 tabindex="0" mark, and a newline-only overlap
       segment still leaves the overlapping span with a tabindex="0" mark on its visible text.
    3. Clicking a mark focuses it so Tab navigation continues from that span.
    """
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    lines = [f"line {i:02d} content for scroll check" for i in range(40)]
    scroll_text = "\n".join(lines)
    target_line = lines[5]
    span0_start = scroll_text.index(target_line)
    span0_end = span0_start + len(target_line)
    data = {
        "scrollText": scroll_text,
        "span0Start": span0_start,
        "span0End": span0_end,
    }
    extra_style = """
    #tv-scroll { height: 220px; overflow: auto; }
    """
    body = """
    <laceleaf-text-view id="tv-scroll"></laceleaf-text-view>
    <laceleaf-text-view id="tv-nl-multi"></laceleaf-text-view>
    <laceleaf-text-view id="tv-nl-overlap"></laceleaf-text-view>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await customElements.whenDefined("laceleaf-text-view");

      const tvScroll = document.getElementById("tv-scroll");
      tvScroll.text = window.DATA.scrollText;
      tvScroll.spans = [{ start: window.DATA.span0Start, end: window.DATA.span0End, label: "line5" }];

      // Newline-leading multi-line span: "\\nhello\\nworld"
      const tvNlMulti = document.getElementById("tv-nl-multi");
      tvNlMulti.text = "lead\\nhello\\nworld\\ntail";
      tvNlMulti.spans = [{ start: 4, end: 16, label: "nl-multi" }];

      // Newline-only overlap segment: span 0 covers "x\\n", span 1 covers "\\nyyy"
      const tvNlOverlap = document.getElementById("tv-nl-overlap");
      tvNlOverlap.text = "x\\nyyy";
      tvNlOverlap.spans = [
        { start: 0, end: 2, label: "first" },
        { start: 1, end: 5, label: "second" },
      ];

      await new Promise((r) => queueMicrotask(() => requestAnimationFrame(() => requestAnimationFrame(r))));
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const res = await page.evaluate(async () => {
    const tvScroll = document.getElementById("tv-scroll");
    // Position scroll so line 5 (span 0) is already visible near the top (NOT centered).
    const mark0 = tvScroll.querySelector('mark.laceleaf-span[data-spans~="0"]');
    const tvRect = tvScroll.getBoundingClientRect();
    const mRect = mark0.getBoundingClientRect();
    // Scroll slightly so mark0 sits ~20px below the top of tvScroll (visible, off-center).
    tvScroll.scrollTop = Math.max(0, (mRect.top - tvRect.top) - 20);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const scrollBefore = tvScroll.scrollTop;

    const ok = tvScroll.scrollToSpan(0, { block: "nearest", behavior: "instant" });
    // Wait two rAFs to verify CM6's rAF measure does not overwrite and re-center it.
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const scrollAfter = tvScroll.scrollTop;

    // Click mark0 and check it receives focus for keyboard Tab continuation.
    mark0.click();
    const activeEl = document.activeElement;
    const focusedIsMark0 = Boolean(
      activeEl && activeEl.matches("mark.laceleaf-span") && activeEl.dataset.index === "0" && tvScroll.contains(activeEl),
    );

    // Check newline-leading multi-line span tab stops
    const nlMultiMarks = [...document.querySelectorAll("#tv-nl-multi mark.laceleaf-span")];
    const nlMultiTabStops = nlMultiMarks.filter((m) => m.getAttribute("tabindex") === "0");

    // Check newline-only overlap segment leaves span 1 with a tab stop on "yyy"
    const nlOverlapSpan1TabStops = [
      ...document.querySelectorAll('#tv-nl-overlap mark.laceleaf-span[data-spans~="1"][tabindex="0"]'),
    ];

    return {
      ok,
      scrollBefore,
      scrollAfter,
      focusedIsMark0,
      nlMultiMarkTexts: nlMultiMarks.map((m) => m.textContent),
      nlMultiTabStopTexts: nlMultiTabStops.map((m) => m.textContent),
      nlOverlapSpan1TabTexts: nlOverlapSpan1TabStops.map((m) => m.textContent),
    };
  });

  assert.equal(res.ok, true);
  assert.ok(res.scrollBefore > 0, `expected non-zero initial scrollTop, got ${res.scrollBefore}`);
  assert.ok(
    Math.abs(res.scrollAfter - res.scrollBefore) <= 1,
    `scrollToSpan(block="nearest") must not re-center an already-visible span: before=${res.scrollBefore} after=${res.scrollAfter}`,
  );
  assert.equal(res.focusedIsMark0, true, "clicking a mark should focus it for Tab continuation");
  assert.deepEqual(res.nlMultiMarkTexts, ["hello", "world"]);
  assert.deepEqual(res.nlMultiTabStopTexts, ["hello"]);
  assert.deepEqual(res.nlOverlapSpan1TabTexts, ["yyy"]);
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
def test_text_view_cm6_copy_search_readonly_and_tab_virtualized(tmp_path: Path) -> None:
    """Regression tests for CM6 <laceleaf-text-view> (#18606):
    1. Ctrl+A + Ctrl+C copies the full 91k-char virtualized document (including line 2900).
    2. Read-only blocks key mutations while keeping spellcheck=false and aria-readonly=true.
    3. Ctrl+F opens CM6 search panel ("Find", no Replace), finds off-screen FARMARKER on line 2900,
       and scrolls it into view.
    4. Tab jumps from span on line 0 to virtualized span on line 2900 (and Shift+Tab jumps back),
       while Tab on the last span exits <laceleaf-text-view> normally.
    """
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    lines = [f"line {i} of the document text" for i in range(3000)]
    lines[2900] = "FARMARKER is here"
    text = "\n".join(lines)
    far_start = text.index("FARMARKER")
    far_end = far_start + len("FARMARKER")
    data = {
        "text": text,
        "totalChars": len(text),
        "farStart": far_start,
        "farEnd": far_end,
    }
    extra_style = """
    #tv { height: 300px; overflow: auto; display: block; }
    """
    body = """
    <button id="before" type="button">Before</button>
    <laceleaf-text-view id="tv"></laceleaf-text-view>
    <button id="after" type="button">After</button>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await customElements.whenDefined("laceleaf-text-view");
      const tv = document.getElementById("tv");
      tv.text = window.DATA.text;
      tv.spans = [
        { start: 0, end: 6, label: "top" },
        { start: window.DATA.farStart, end: window.DATA.farEnd, label: "far" },
      ];
      await new Promise((r) => queueMicrotask(() => requestAnimationFrame(() => requestAnimationFrame(r))));
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);

  // 1. Ctrl+A + Ctrl+C copies the full virtualized document, not just the rendered slice.
  await page.click("#tv", { position: { x: 60, y: 40 } });
  await page.keyboard.press("Control+A");
  await page.keyboard.press("Control+C");
  await page.waitForTimeout(150);
  const clip = await page.evaluate(() => navigator.clipboard.readText());
  assert.equal(clip.length, DATA.totalChars, `expected full ${DATA.totalChars} chars copied, got ${clip.length}`);
  assert.equal(clip.includes("FARMARKER"), true, "clipboard must contain off-screen line 2900 marker");

  // 2. Read-only blocks key mutations and sets spellcheck=false + aria-readonly=true.
  await page.click("#tv", { position: { x: 60, y: 40 } });
  await page.keyboard.press("KeyA");
  await page.keyboard.press("Backspace");
  await page.keyboard.press("Delete");
  await page.keyboard.press("Enter");
  const roCheck = await page.evaluate(() => {
    const tv = document.getElementById("tv");
    const content = tv.querySelector(".cm-content");
    return {
      spellcheck: content.getAttribute("spellcheck"),
      ariaReadonly: content.getAttribute("aria-readonly"),
      docLength: tv._view.state.doc.length,
      firstLine: tv._view.state.doc.line(1).text,
    };
  });
  assert.equal(roCheck.spellcheck, "false");
  assert.equal(roCheck.ariaReadonly, "true");
  assert.equal(roCheck.docLength, DATA.totalChars);
  assert.equal(roCheck.firstLine, "line 0 of the document text");

  // 3. Tab navigates from line 0 span to off-screen line 2900 span (never visited/mounted),
  // Tab again exits to #after, and Shift+Tab returns from line 2900 span to line 0 span.
  await page.waitForSelector('#tv mark.laceleaf-span[data-index="0"]');
  const farMountedBeforeTab = await page.evaluate(() =>
    Boolean(document.querySelector('#tv mark.laceleaf-span[data-index="1"]')),
  );
  assert.equal(farMountedBeforeTab, false, "line 2900 span should be unmounted before Tab");

  await page.click('#tv mark.laceleaf-span[data-index="0"]');
  const focused0 = await page.evaluate(() => document.activeElement?.dataset?.index);
  assert.equal(focused0, "0");

  await page.keyboard.press("Tab");
  await page.waitForFunction(() =>
    document.activeElement?.matches?.('mark.laceleaf-span[data-index="1"]'),
  );
  const afterTabFar = await page.evaluate(() => ({
    text: document.activeElement?.textContent,
    scrollTop: document.getElementById("tv").scrollTop,
  }));
  assert.equal(afterTabFar.text, "FARMARKER");
  assert.ok(afterTabFar.scrollTop > 1000, `expected Tab to scroll down to line 2900, got ${afterTabFar.scrollTop}`);

  // Tab from the last span exits <laceleaf-text-view> naturally to #after.
  await page.keyboard.press("Tab");
  const afterExitId = await page.evaluate(() => document.activeElement?.id);
  assert.equal(afterExitId, "after", `expected Tab from last span to exit to #after, got ${afterExitId}`);

  // Shift+Tab from line 2900 span returns focus to line 0 span.
  await page.evaluate(() => {
    document.querySelector('#tv mark.laceleaf-span[data-index="1"]').focus({ preventScroll: true });
  });
  await page.keyboard.press("Shift+Tab");
  await page.waitForFunction(() =>
    document.activeElement?.matches?.('mark.laceleaf-span[data-index="0"]'),
  );
  const afterShiftTab = await page.evaluate(() => ({
    text: document.activeElement?.textContent,
    scrollTop: document.getElementById("tv").scrollTop,
  }));
  assert.equal(afterShiftTab.text, "line 0");
  assert.ok(afterShiftTab.scrollTop < 200, `expected Shift+Tab to scroll back near top, got ${afterShiftTab.scrollTop}`);

  // 4. Ctrl+F opens CM6 search panel, finds FARMARKER on line 2900, and scrolls it into view.
  await page.click("#tv", { position: { x: 60, y: 40 } });
  await page.keyboard.press("Control+F");
  await page.waitForSelector('#tv .cm-search input[name="search"]');
  const searchMeta = await page.evaluate(() => {
    const input = document.querySelector('#tv .cm-search input[name="search"]');
    const replace = document.querySelector('#tv .cm-search input[name="replace"]');
    return {
      placeholder: input?.placeholder,
      ariaLabel: input?.getAttribute("aria-label"),
      hasReplace: Boolean(replace),
    };
  });
  assert.equal(searchMeta.placeholder, "Find");
  assert.equal(searchMeta.ariaLabel, "Find");
  assert.equal(searchMeta.hasReplace, false, "read-only view must not render Replace input");

  await page.click('#tv .cm-search input[name="search"]');
  await page.keyboard.type("FARMARKER");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => {
    const tv = document.getElementById("tv");
    return tv.querySelector(".cm-content")?.textContent?.includes("FARMARKER");
  });
  const afterFind = await page.evaluate(() => {
    const tv = document.getElementById("tv");
    const match = tv.querySelector(".cm-searchMatch-selected") || tv.querySelector('mark.laceleaf-span[data-spans~="1"]');
    const tvRect = tv.getBoundingClientRect();
    const mRect = match?.getBoundingClientRect();
    return {
      scrollTop: tv.scrollTop,
      matchText: match?.textContent,
      inView: Boolean(mRect && mRect.bottom > tvRect.top && mRect.top < tvRect.bottom),
    };
  });
  assert.ok(afterFind.scrollTop > 1000, `expected scrollTop to jump near line 2900, got ${afterFind.scrollTop}`);
  assert.equal(afterFind.matchText, "FARMARKER");
  assert.equal(afterFind.inView, true, "found match must be visible inside #tv viewport");
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
def test_text_view_cm6_remote_reparent_disconnect_and_find_label(tmp_path: Path) -> None:
    """Regression tests for remote <laceleaf-text-view> lifecycle (#18606 + #18607):
    1. Synchronously reparenting tv during open() (page 1) and during Next (page 2) does not abort the load.
    2. Remote paginated mode labels CM6 search input "Find on this page" (and local mode restores "Find").
    3. Permanent tv.remove() during a pending fetch aborts the request and resolves false.
    4. Disconnect followed synchronously by a newer open() does not abort the newer request.
    5. Setting tv.text = "..." aborts an in-flight remote fetch immediately.
    """
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    data: dict[str, object] = {}
    body = """
    <div id="box-a"><laceleaf-text-view id="tv"></laceleaf-text-view></div>
    <div id="box-b"></div>
    <div id="box-c"></div>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await customElements.whenDefined("laceleaf-text-view");
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  const res = await page.evaluate(async () => {
    const tv = document.getElementById("tv");
    const boxA = document.getElementById("box-a");
    const boxB = document.getElementById("box-b");
    const boxC = document.getElementById("box-c");
    const src = { relation: "docs", column: "body", unit_ref: "docs:1.0" };
    const total = 50500;

    const oldFetch = window.fetch;
    const pending = [];
    window.fetch = (url, opts = {}) => {
      const start = Number(new URL(url, location.href).searchParams.get("start"));
      const signal = opts.signal;
      return new Promise((resolve, reject) => {
        const entry = { start, signal, resolve, reject };
        signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
        pending.push(entry);
      });
    };

    try {
      // 1. Reparent synchronously during page-1 open() -> must NOT abort.
      const p1 = tv.open(src);
      boxB.append(tv);
      await Promise.resolve();
      const req1 = pending.shift();
      const abortedAfterReparent1 = req1.signal.aborted;
      const page1Text = "A".repeat(20000);
      req1.resolve(Response.json({ start: 0, total, text: page1Text }));
      const ok1 = await p1;
      const nav1 = tv.querySelector("nav")?.textContent || "";

      // 2. Remote paginated mode labels search box "Find on this page".
      const content1 = tv.querySelector(".cm-content");
      content1.focus();
      content1.dispatchEvent(new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true }));
      const remoteFindInput = tv.querySelector('.cm-search input[name="search"]');
      const remotePlaceholder = remoteFindInput?.placeholder;
      const remoteAriaLabel = remoteFindInput?.getAttribute("aria-label");
      remoteFindInput?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));

      // 3. Reparent synchronously during page-2 Next click -> must NOT abort.
      const nextBtn = [...tv.querySelectorAll("nav button")].find((b) => b.textContent === "Next");
      nextBtn.click();
      boxC.append(tv);
      await Promise.resolve();
      const req2 = pending.shift();
      const abortedAfterReparent2 = req2.signal.aborted;
      const req2Start = req2.start;
      req2.resolve(Response.json({ start: 20000, total, text: "B".repeat(20000) }));
      await new Promise((r) => setTimeout(r, 30));
      const nav2 = tv.querySelector("nav")?.textContent || "";

      // 4. Permanent remove() during pending fetch -> aborts on microtask and resolves false.
      const p3 = tv.open(src);
      const req3 = pending.shift();
      tv.remove();
      await Promise.resolve();
      const abortedAfterRemove = req3.signal.aborted;
      const ok3 = await p3;
      const statusAfterRemove = tv._status;

      // 5. Disconnect followed synchronously by a newer open() -> stale microtask must NOT abort newer request.
      boxA.append(tv);
      const p4a = tv.open(src);
      const req4a = pending.shift();
      tv.remove();
      boxA.append(tv);
      const p4b = tv.open(src);
      const req4b = pending.shift();
      await Promise.resolve();
      const aborted4a = req4a.signal.aborted;
      const aborted4b = req4b.signal.aborted;
      req4b.resolve(Response.json({ start: 0, total, text: "C".repeat(20000) }));
      const ok4a = await p4a;
      const ok4b = await p4b;

      // 6. Explicit .text = "local" aborts pending remote fetch immediately and restores "Find".
      const p5 = tv.open(src);
      const req5 = pending.shift();
      tv.text = "local text";
      const abortedSyncOnText = req5.signal.aborted;
      const ok5 = await p5;
      await new Promise((r) => queueMicrotask(() => requestAnimationFrame(r)));
      const contentLocal = tv.querySelector(".cm-content");
      contentLocal.focus();
      contentLocal.dispatchEvent(new KeyboardEvent("keydown", { key: "f", ctrlKey: true, bubbles: true, cancelable: true }));
      const localPlaceholder = tv.querySelector('.cm-search input[name="search"]')?.placeholder;

      return {
        abortedAfterReparent1,
        ok1,
        nav1,
        remotePlaceholder,
        remoteAriaLabel,
        abortedAfterReparent2,
        req2Start,
        nav2,
        abortedAfterRemove,
        ok3,
        statusAfterRemove,
        aborted4a,
        aborted4b,
        ok4a,
        ok4b,
        abortedSyncOnText,
        ok5,
        localPlaceholder,
      };
    } finally {
      window.fetch = oldFetch;
    }
  });

  assert.equal(res.abortedAfterReparent1, false);
  assert.equal(res.ok1, true);
  assert.ok(res.nav1.includes("1–20000 of 50500"), `expected page 1 nav, got ${res.nav1}`);
  assert.equal(res.remotePlaceholder, "Find on this page");
  assert.equal(res.remoteAriaLabel, "Find on this page");
  assert.equal(res.abortedAfterReparent2, false);
  assert.equal(res.req2Start, 20000);
  assert.ok(res.nav2.includes("20001–40000 of 50500"), `expected page 2 nav, got ${res.nav2}`);
  assert.equal(res.abortedAfterRemove, true);
  assert.equal(res.ok3, false);
  assert.equal(res.statusAfterRemove, "");
  assert.equal(res.aborted4a, true);
  assert.equal(res.aborted4b, false);
  assert.equal(res.ok4a, false);
  assert.equal(res.ok4b, true);
  assert.equal(res.abortedSyncOnText, true);
  assert.equal(res.ok5, false);
  assert.equal(res.localPlaceholder, "Find");
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", "", body, data)) as url:
        run_browser(script, url, data, tmp_path)
