"""Shared harness for the headless-Chromium UI tests: serve a page plus the real `/laceleaf/*` routes, run a script."""
from __future__ import annotations

import contextlib
import http.server
import json
import os
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

import laceleaf
from laceleaf import ui

NODE = "/usr/bin/node"
ASSETS = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"

needs_node = pytest.mark.skipif(not Path(NODE).exists(), reason="node not installed")
needs_browser = pytest.mark.skipif(
    not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()),
    reason="node, playwright-core or chromium not available",
)

# Prepended to every browser script: `page` is open on URL with errors collected; DATA is the payload.
PRELUDE = r"""
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT);
const DATA = JSON.parse(require("node:fs").readFileSync(process.env.DATA, "utf8"));
// `allow`: a RegExp for console errors the test expects (for example a 404 it provokes on purpose).
async function main(body, { allow = null } = {}) {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 800 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error" && !(allow && allow.test(m.text()))) errors.push(m.text()); });
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 10000 }).catch((e) => {
      throw new Error(`page never became ready: ${JSON.stringify(errors)}`);
    });
    await body(page);
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT, fullPage: true });
    assert.deepEqual(errors, []);
    console.log("ok");
  } finally {
    await browser.close();
  }
}
"""


def run_node(script: str) -> None:
    """Run an ES-module snippet in plain Node (no DOM); it must print `ok`."""
    proc = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def page_html(body: str, data: object) -> str:
    """An HTML page loading the bundled CSS and `index.js` from the `/laceleaf/ui` route, with `window.DATA` set."""
    payload = json.dumps(data).replace("</", "<\\/")
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<link rel="stylesheet" href="/laceleaf/ui/laceleaf-ui.css"></head><body>'
        f"<script>window.DATA = {payload};</script>{body}</body></html>"
    )


@contextlib.contextmanager
def serve(bucket: laceleaf.Bucket, html: str) -> Iterator[str]:
    """Serve `html` at `/` and the bucket's `/laceleaf/*` routes; yields the page URL."""
    body = html.encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if ui.handle_http(self, bucket):
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()


def run_browser(script: str, url: str, data: object, tmp_path: Path, *, shot: str = "") -> None:
    """Run `PRELUDE + script` (which calls `main(async (page) => ...)`) in headless Chromium against `url`.

    Set `LACELEAF_UI_SHOT_DIR` to also save a full-page screenshot named `shot`."""
    script_path = tmp_path / "run.cjs"
    script_path.write_text(PRELUDE + script, encoding="utf-8")
    data_path = tmp_path / "data.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    shot_dir = os.environ.get("LACELEAF_UI_SHOT_DIR", "")
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(Path.home()),
        "PLAYWRIGHT": str(PLAYWRIGHT),
        "CHROME": str(CHROME),
        "URL": url,
        "DATA": str(data_path),
        "SHOT": str(Path(shot_dir) / shot) if shot_dir and shot else "",
    }
    proc = subprocess.run([NODE, str(script_path)], capture_output=True, text=True, timeout=90, env=env, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip().endswith("ok")
