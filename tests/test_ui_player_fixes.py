"""Headless Chromium tests for <laceleaf-player> time-change, dynamic audio/video switch, and short-lane waveform."""
from __future__ import annotations

import functools
import http.server
import math
import os
import shutil
import struct
import subprocess
import threading
import wave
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


def _write_wav(path: Path, seconds: float = 2.0, rate: int = 8000) -> None:
    n = int(seconds * rate)
    samples = [int(16000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack(f"<{n}h", *samples))


BROWSER_SCRIPT = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--autoplay-policy=no-user-gesture-required"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 960, height: 760 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true);
    await page.waitForFunction(() => document.querySelector("#p-main").duration > 1.5);
    // 0. A listener on a paused player learns the duration once metadata loads, before any seek or play
    await page.waitForFunction(() => window.__mainDurations.some((d) => d > 1.5), null, { timeout: 3000 });

    // 1. Public time-change event drives <laceleaf-transcript> on seek and playback without touching .media
    const timeCheck = await page.evaluate(async () => {
      const p = document.querySelector("#p-main");
      const tx = document.querySelector("#tx");
      const seen = [];
      p.addEventListener("time-change", (e) => {
        seen.push(e.detail);
        tx.time = e.detail.t;
      });
      p.seek(1.2);
      const afterSeek = { active: tx.active, lastT: seen[seen.length - 1]?.t, dur: seen[seen.length - 1]?.duration };

      // Real playback advances time-change without touching p.media
      const countBeforePlay = seen.length;
      p.seek(0.05);
      await p.play();
      await new Promise((r) => setTimeout(r, 250));
      p.pause();
      const afterPlayEvents = seen.slice(countBeforePlay);
      const maxT = Math.max(...afterPlayEvents.map((d) => d.t));
      return {
        afterSeek,
        playEventCount: afterPlayEvents.length,
        maxT,
        txActiveAfterPlay: tx.active,
      };
    });
    assert.equal(timeCheck.afterSeek.active, 1);
    assert.ok(Math.abs(timeCheck.afterSeek.lastT - 1.2) < 0.05, JSON.stringify(timeCheck));
    assert.ok(timeCheck.afterSeek.dur > 1.5, JSON.stringify(timeCheck));
    assert.ok(timeCheck.playEventCount >= 2, `expected live time-change events during playback, got ${timeCheck.playEventCount}`);
    assert.ok(timeCheck.maxT > 0.1, `expected advancing t during playback, got ${timeCheck.maxT}`);
    assert.equal(timeCheck.txActiveAfterPlay, 0);

    // 2. Switching between audio and video after mount updates the underlying media tag and keeps src/rate/time
    const switchCheck = await page.evaluate(async () => {
      const p = document.querySelector("#p-main");
      const initialTag = p.querySelector(".tp-video").tagName.toLowerCase();
      p.rate = 1.5;
      p.seek(0.9);
      p.audio = false; // switch from <audio> -> <video>
      await new Promise((r) => {
        if (p.querySelector(".tp-video").readyState >= 1) return r();
        p.querySelector(".tp-video").addEventListener("loadedmetadata", r, { once: true });
      });
      const videoTag = p.querySelector(".tp-video").tagName.toLowerCase();
      const videoBoxVisible = getComputedStyle(p.querySelector(".tp-media")).display !== "none";
      const rateAfterVideo = p.rate;
      const timeAfterVideo = p.time;

      // Switch back to audio via attribute and verify seek still emits time-change on the new <audio> element
      p.setAttribute("audio", "");
      await new Promise((r) => {
        if (p.querySelector(".tp-video").readyState >= 1) return r();
        p.querySelector(".tp-video").addEventListener("loadedmetadata", r, { once: true });
      });
      const backTag = p.querySelector(".tp-video").tagName.toLowerCase();
      const audioBoxHidden = getComputedStyle(p.querySelector(".tp-media")).display === "none";
      let heardAfterSwitch = null;
      p.addEventListener("time-change", (e) => { heardAfterSwitch = e.detail.t; }, { once: true });
      p.seek(1.4);
      return {
        initialTag,
        videoTag,
        videoBoxVisible,
        rateAfterVideo,
        timeAfterVideo,
        backTag,
        audioBoxHidden,
        heardAfterSwitch,
      };
    });
    assert.equal(switchCheck.initialTag, "audio");
    assert.equal(switchCheck.videoTag, "video");
    assert.equal(switchCheck.videoBoxVisible, true);
    assert.equal(switchCheck.rateAfterVideo, 1.5);
    assert.ok(Math.abs(switchCheck.timeAfterVideo - 0.9) < 0.05, JSON.stringify(switchCheck));
    assert.equal(switchCheck.backTag, "audio");
    assert.equal(switchCheck.audioBoxHidden, true);
    assert.ok(Math.abs(switchCheck.heardAfterSwitch - 1.4) < 0.05, JSON.stringify(switchCheck));

    const opened = await page.evaluate(() => {
      const p = document.createElement("laceleaf-player");
      document.body.append(p);
      const urls = [];
      p._fetchPeaks = (url) => urls.push(url);
      p.open({src:"one.wav", audio:true, peaksSrc:"one.json"});
      p.open({src:"two.mp4", peaksSrc:"two.json"});
      const result = [urls, p.media.preload, p.media.getAttribute("src")];
      p.remove();
      return result;
    });
    assert.deepEqual(opened, [["one.json", "two.json"], "metadata", "two.mp4"]);

    // 3. Short lanes (--tp-lane-height: 44px) still draw a visible waveform both with and without rows
    const waveCheck = await page.evaluate(() => {
      const inspect = (sel) => {
        const p = document.querySelector(sel);
        const c = p.querySelector(".tp-wave");
        const rect = c.getBoundingClientRect();
        const pixels = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
        let nonZero = 0;
        for (let i = 3; i < pixels.length; i += 4) if (pixels[i] > 0) nonZero++;
        return { rectH: rect.height, canvasH: c.height, nonZero };
      };
      return {
        shortWithRows: inspect("#p-short-rows"),
        shortNoRows: inspect("#p-short-empty"),
      };
    });
    assert.ok(waveCheck.shortWithRows.rectH >= 15, JSON.stringify(waveCheck));
    assert.ok(waveCheck.shortWithRows.canvasH >= 15, JSON.stringify(waveCheck));
    assert.ok(waveCheck.shortWithRows.nonZero > 50, JSON.stringify(waveCheck));
    assert.ok(waveCheck.shortNoRows.rectH >= 15, JSON.stringify(waveCheck));
    assert.ok(waveCheck.shortNoRows.nonZero > 50, JSON.stringify(waveCheck));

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
    laceleaf-player { width: 640px; margin-bottom: 12px; }
    #p-short-rows, #p-short-empty { --tp-lane-height: 44px; }
  </style>
  <script>
    window.__mainDurations = [];
    document.addEventListener("time-change", (e) => {
      if (e.target.id === "p-main") window.__mainDurations.push(e.detail.duration);
    });
  </script>
</head>
<body>
  <laceleaf-player id="p-main" audio src="clip.wav"></laceleaf-player>
  <laceleaf-transcript id="tx"></laceleaf-transcript>
  <laceleaf-player id="p-short-rows" audio src="clip.wav"></laceleaf-player>
  <laceleaf-player id="p-short-empty" audio src="clip.wav"></laceleaf-player>
<script type="module">
import "./index.js";

const peaks = [0.2, 0.9, 0.5, 0.85, 0.3, 0.95, 0.4, 0.8, 0.6, 0.9, 0.35, 0.75];
const rows = [
  { id: "s1", t0: 0.0, t1: 1.0, label: "Chair", speaker: "Chair", text: "Opening line." },
  { id: "s2", t0: 1.0, t1: 2.0, label: "Clerk", speaker: "Clerk", text: "Second line." },
];

const pMain = document.querySelector("#p-main");
pMain.peaks = peaks;
pMain.rows = rows;

const tx = document.querySelector("#tx");
tx.segments = rows;

const pShortRows = document.querySelector("#p-short-rows");
pShortRows.peaks = peaks;
pShortRows.rows = rows;

const pShortEmpty = document.querySelector("#p-short-empty");
pShortEmpty.peaks = peaks;

window.__ready = true;
</script>
</body>
</html>
"""


@needs_browser
def test_player_time_change_audio_switch_and_short_lane_waveform(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    for asset in STATIC.iterdir():
        if asset.is_file() and not asset.name.startswith("."):
            shutil.copyfile(asset, site / asset.name)
    _write_wav(site / "clip.wav", seconds=2.0)
    (site / "index.html").write_text(PAGE, encoding="utf-8")

    class _RangeHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/clip.wav":
                raw = (site / "clip.wav").read_bytes()
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, _, end_s = rng[6:].partition("-")
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else len(raw) - 1
                    chunk = raw[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(raw)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            super().do_GET()

        def log_message(self, *args: object) -> None:
            pass

    handler = functools.partial(_RangeHandler, directory=str(site))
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
