"""Headless Chromium tests for <laceleaf-player> compact mode, full-duration empty-rows view,
--laceleaf-wave-played progress colouring, and public redraw() under CSS transform: scale() (#15174).
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import pytest
from ui_browser import needs_browser, run_browser, serve

import laceleaf


def _silent_wav_bytes(seconds: int = 240, rate: int = 8000) -> bytes:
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
def test_player_compact_mode_full_view_played_wave_and_redraw(tmp_path: Path) -> None:
    """Verify compact single-row layout, full-duration view without rows, --laceleaf-wave-played, and redraw()."""
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    wav = tmp_path / "long.wav"
    wav.write_bytes(_silent_wav_bytes(240))
    b.add_files("audio", [wav])
    ref = b["audio"].rows()[0]["unit_ref"]
    data = {"src": f"/laceleaf/file/{ref}"}
    extra_style = """
    #p-compact {
      width: 560px;
      --laceleaf-wave: rgb(148, 163, 184);
      --laceleaf-wave-played: rgb(14, 165, 233);
    }
    #p-full-norows { width: 560px; }
    #scaled-stage { transform: scale(0.75); transform-origin: 0 0; width: 320px; margin-top: 20px; }
    #p-scaled { width: 320px; }
    """
    body = """
    <laceleaf-player id="p-compact" compact audio></laceleaf-player>
    <laceleaf-player id="p-full-norows" audio></laceleaf-player>
    <laceleaf-player id="p-pre-view" compact audio></laceleaf-player>
    <laceleaf-player id="p-pre-rows-view" compact audio></laceleaf-player>
    <laceleaf-player id="p-late-rows" compact audio></laceleaf-player>
    <div id="scaled-stage"><laceleaf-player id="p-scaled" compact audio></laceleaf-player></div>
    <script type="module">
      import "/laceleaf/ui/index.js";
      await customElements.whenDefined("laceleaf-player");
      // Constant full-height peaks so pixel colour checks at canvas vertical midpoint are deterministic.
      const peaks = { peaks: Array.from({ length: 240 }, () => 1.0), duration: 240 };

      const pc = document.getElementById("p-compact");
      pc.peaks = peaks;
      pc.markers = [{ t: 120, label: "Mid" }];
      pc.src = window.DATA.src;

      const pf = document.getElementById("p-full-norows");
      pf.peaks = peaks;
      pf.src = window.DATA.src;

      // Caller sets src and an explicit excerpt view synchronously before loadedmetadata (#15200).
      const ppv = document.getElementById("p-pre-view");
      ppv.peaks = peaks;
      ppv.src = window.DATA.src;
      ppv.view = { t0: 20, t1: 40 };

      // Caller sets src, short rows (0..5), and an explicit excerpt view (20..40) synchronously before loadedmetadata (#15206).
      const pprv = document.getElementById("p-pre-rows-view");
      pprv.peaks = peaks;
      pprv.src = window.DATA.src;
      pprv.rows = [{ id: "intro", t0: 0, t1: 5, label: "Intro" }];
      pprv.view = { t0: 20, t1: 40 };

      const plr = document.getElementById("p-late-rows");
      plr.peaks = peaks;
      plr.src = window.DATA.src;

      const ps = document.getElementById("p-scaled");
      ps.peaks = peaks;
      ps.src = window.DATA.src;

      await Promise.all([pc, pf, ppv, pprv, plr, ps].map((p) => new Promise((resolve) => {
        const done = () => { if (p.duration >= 239) resolve(); };
        p.media.addEventListener("loadedmetadata", done, { once: true });
        done();
      })));
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      window.__ready = true;
    </script>
    """
    script = r"""
main(async (page) => {
  // 1. Compact single-row geometry + hidden multi-lane parts + marker click + lane click seek
  const layout = await page.evaluate(() => {
    const pc = document.getElementById("p-compact");
    const pf = document.getElementById("p-full-norows");
    const playR = pc.querySelector(".tp-play").getBoundingClientRect();
    const laneR = pc.querySelector(".tp-lane").getBoundingClientRect();
    const timeR = pc.querySelector(".tp-time").getBoundingClientRect();
    const waveR = pc.querySelector(".tp-wave").getBoundingClientRect();
    const hidden = [".tp-map", ".tp-ticks", ".tp-prev", ".tp-next", ".tp-loop", ".tp-rate", ".tp-bands"]
      .map((s) => [s, getComputedStyle(pc.querySelector(s)).display]);
    return {
      compactProp: pc.compact,
      hostDisplay: getComputedStyle(pc).display,
      playRight: playR.right,
      laneLeft: laneR.left,
      laneRight: laneR.right,
      timeLeft: timeR.left,
      rowSpread: Math.max(playR.top, laneR.top, timeR.top) - Math.min(playR.top, laneR.top, timeR.top),
      laneH: laneR.height,
      waveH: waveR.height,
      hidden: Object.fromEntries(hidden),
      markerCount: pc.querySelectorAll(".tp-marker").length,
      compactView: pc.view,
      fullNoRowsView: pf.view,
    };
  });

  assert.equal(layout.compactProp, true);
  assert.equal(layout.hostDisplay, "flex");
  assert.ok(layout.playRight <= layout.laneLeft + 1, "play button should sit left of waveform lane");
  assert.ok(layout.laneRight <= layout.timeLeft + 1, "waveform lane should sit left of time readout");
  assert.ok(layout.rowSpread < 20, `expected single row, vertical spread was ${layout.rowSpread}`);
  assert.ok(layout.laneH <= 44, `expected compact lane height <= 44px, got ${layout.laneH}`);
  assert.ok(layout.waveH >= layout.laneH - 8, `wave (${layout.waveH}) should fill compact lane (${layout.laneH})`);
  for (const [sel, disp] of Object.entries(layout.hidden)) {
    assert.equal(disp, "none", `expected ${sel} hidden in compact mode without rows, got ${disp}`);
  }
  assert.equal(layout.markerCount, 1);

  // 2. Full-duration default view applies to compact mode (no overview map), while full mode keeps 180s DEFAULT_VIEW
  assert.ok(Math.abs(layout.compactView.t1 - 240) < 1, `expected full 240s view in compact mode, got ${JSON.stringify(layout.compactView)}`);
  assert.ok(Math.abs(layout.fullNoRowsView.t1 - 180) < 1, `expected 180s DEFAULT_VIEW in full mode even without rows, got ${JSON.stringify(layout.fullNoRowsView)}`);

  // 3. Clicking compact lane seeks cleanly & --laceleaf-wave-played paints left of playhead blue, right slate
  const laneBox = await page.evaluate(() => {
    const r = document.querySelector("#p-compact .tp-lane").getBoundingClientRect();
    return { left: r.left, top: r.top, width: r.width, height: r.height };
  });
  await page.mouse.click(laneBox.left + laneBox.width * 0.5, laneBox.top + laneBox.height * 0.5);
  await page.waitForTimeout(40);

  const waveColors = await page.evaluate(() => {
    const pc = document.getElementById("p-compact");
    const c = pc.querySelector(".tp-wave");
    const g = c.getContext("2d");
    const sample = (frac) => [...g.getImageData(Math.floor(c.width * frac), Math.floor(c.height / 2), 1, 1).data];
    const at50 = { t: pc.time, p25: sample(0.25), p75: sample(0.75) };
    pc.seek(192); // 80%
    const at80 = { t: pc.time, p75: sample(0.75), p95: sample(0.95) };
    return { at50, at80 };
  });

  assert.ok(Math.abs(waveColors.at50.t - 120) < 3, `expected click seek near 120s, got ${waveColors.at50.t}`);
  assert.deepEqual(waveColors.at50.p25.slice(0, 3), [14, 165, 233], `25% should be played blue, got ${waveColors.at50.p25}`);
  assert.deepEqual(waveColors.at50.p75.slice(0, 3), [148, 163, 184], `75% should be unplayed slate, got ${waveColors.at50.p75}`);
  assert.deepEqual(waveColors.at80.p75.slice(0, 3), [14, 165, 233], `75% after seek(192) should turn played blue, got ${waveColors.at80.p75}`);
  assert.deepEqual(waveColors.at80.p95.slice(0, 3), [148, 163, 184], `95% after seek(192) should stay slate, got ${waveColors.at80.p95}`);

  // 4. Public player.redraw() re-rasterizes crisp bitmap after ancestor CSS transform: scale(0.75) -> scale(1.25)
  const scaleRes = await page.evaluate(async () => {
    const stage = document.getElementById("scaled-stage");
    const ps = document.getElementById("p-scaled");
    const c = ps.querySelector(".tp-wave");
    const dpr = window.devicePixelRatio || 1;
    const beforeW = c.width;
    const beforeClientW = c.clientWidth;
    stage.style.transform = "scale(1.25)";
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const rectWAt125 = c.getBoundingClientRect().width;
    ps.redraw();
    const afterRedrawW = c.width;
    return { dpr, beforeW, beforeClientW, rectWAt125, afterRedrawW };
  });

  assert.ok(scaleRes.beforeW >= Math.round(scaleRes.beforeClientW * scaleRes.dpr));
  assert.ok(scaleRes.rectWAt125 > scaleRes.beforeClientW * 1.15);
  assert.ok(
    scaleRes.afterRedrawW >= Math.round(scaleRes.rectWAt125 * scaleRes.dpr) - 1,
    `expected redraw() canvas width (${scaleRes.afterRedrawW}) >= displayed width*dpr (${Math.round(scaleRes.rectWAt125 * scaleRes.dpr)})`,
  );

  // 5. Toggling compact property dynamically updates attribute and default view
  const toggled = await page.evaluate(() => {
    const pc = document.getElementById("p-compact");
    pc.compact = false;
    const offDisplay = getComputedStyle(pc).display;
    const offView = pc.view;
    pc.compact = true;
    const onDisplay = getComputedStyle(pc).display;
    const onView = pc.view;
    return { offDisplay, offView, onDisplay, onView };
  });
  assert.equal(toggled.offDisplay, "grid");
  assert.ok(Math.abs(toggled.offView.t1 - 180) < 1, `toggling compact off should restore 180s default view, got ${JSON.stringify(toggled.offView)}`);
  assert.equal(toggled.onDisplay, "flex");
  assert.ok(Math.abs(toggled.onView.t1 - 240) < 1, `toggling compact on should restore full 240s view, got ${JSON.stringify(toggled.onView)}`);
  // 6. Load-order invariants (#15200): synchronous view survives loadedmetadata, and late rows refresh implicit default
  const loadOrder = await page.evaluate(() => {
    const ppv = document.getElementById("p-pre-view");
    const preViewAfterLoad = ppv.view;
    // Adding rows on a player with an explicit view keeps the caller's excerpt.
    ppv.rows = [{ id: "r1", t0: 0, t1: 40, label: "Intro" }];
    const preViewAfterRows = ppv.view;

    const pprv = document.getElementById("p-pre-rows-view");
    const preRowsViewAfterLoad = pprv.view;

    const plr = document.getElementById("p-late-rows");
    const lateBeforeRows = plr.view;
    plr.rows = [{ id: "r1", t0: 0, t1: 40, label: "Intro" }];
    const lateWithRows = plr.view;
    plr.rows = [];
    const lateClearedRows = plr.view;
    return { preViewAfterLoad, preViewAfterRows, preRowsViewAfterLoad, lateBeforeRows, lateWithRows, lateClearedRows };
  });
  assert.deepEqual(loadOrder.preViewAfterLoad, { t0: 20, t1: 40 });
  assert.deepEqual(loadOrder.preViewAfterRows, { t0: 20, t1: 40 });
  assert.deepEqual(loadOrder.preRowsViewAfterLoad, { t0: 20, t1: 40 });
  assert.ok(Math.abs(loadOrder.lateBeforeRows.t1 - 240) < 1);
  assert.ok(Math.abs(loadOrder.lateWithRows.t1 - 180) < 1);
  assert.ok(Math.abs(loadOrder.lateClearedRows.t1 - 240) < 1);
});
"""
    with serve(b, _html("/laceleaf/ui/laceleaf-ui.css", extra_style, body, data)) as url:
        run_browser(script, url, data, tmp_path)


@needs_browser
@pytest.mark.parametrize("stylesheet", ["laceleaf-ui.css", "laceleaf-base.css"])
def test_player_stacked_puts_video_above_the_timeline(tmp_path: Path, stylesheet: str) -> None:
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    body = """
    <div style="container-type: size; width: 560px; height: 500px">
      <laceleaf-player id="stacked" stacked style="height: 480px"></laceleaf-player>
      <laceleaf-player id="side"></laceleaf-player>
      <laceleaf-player id="audio" stacked audio></laceleaf-player>
    </div>
    <script type="module">import "/laceleaf/ui/index.js"; window.__ready = true;</script>
    """
    script = r"""
main(async (page) => {
  await page.waitForFunction(() => window.__ready && document.querySelector("#side .tp-video"));
  const layout = (id) => page.$eval(`#${id}`, (p) => {
    const media = p.querySelector(".tp-media"), video = p.querySelector(".tp-video");
    return {
      columns: getComputedStyle(p).gridTemplateColumns.split(" ").length,
      mapToLane: Math.round(p.querySelector(".tp-lane").getBoundingClientRect().top - p.querySelector(".tp-map").getBoundingClientRect().bottom),
      row: getComputedStyle(media).gridRowStart,
      fit: getComputedStyle(video).objectFit,
      maxHeight: getComputedStyle(video).maxHeight,
      prop: p.stacked,
    };
  });
  const { mapToLane, ...stacked } = await layout("stacked");
  assert.deepEqual(stacked, { columns: 1, row: "auto", fit: "contain", maxHeight: "300px", prop: true });
  // A tall player keeps the lane under the overview map; the slack goes below the lane.
  assert.ok(mapToLane >= 0 && mapToLane < 20, `map-to-lane gap ${mapToLane}px`);
  const side = await layout("side");
  assert.equal(side.columns, 2);
  assert.equal(side.prop, false);
  assert.notEqual(side.maxHeight, "300px");
  assert.notEqual((await layout("audio")).maxHeight, "300px");
  await page.$eval("#side", (p) => { p.stacked = true; });
  assert.equal((await layout("side")).columns, 1);
});
"""
    with serve(b, _html(f"/laceleaf/ui/{stylesheet}", "", body, {})) as url:
        run_browser(script, url, {}, tmp_path)
