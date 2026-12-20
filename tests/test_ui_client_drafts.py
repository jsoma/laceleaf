"""Node 22 and headless Chromium tests for `laceleaf-patch@2` client-side local drafts."""
from __future__ import annotations

import contextlib
import functools
import http.server
import json
import os
import subprocess
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import laceleaf
import pytest
from conftest import make_pdf
from laceleaf import ui

ASSETS_DIR = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets"
NODE = os.environ.get("NODE_BIN", "/usr/bin/node")
PLAYWRIGHT = Path(os.environ.get("PW_CORE_DIR") or (Path(__file__).resolve().parents[1] / "node_modules" / "playwright-core"))
CHROME = Path(
    os.environ.get(
        "PW_CHROMIUM_BIN",
        str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"),
    )
)
DUCKDB_CDN = "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.32.0/+esm"

needs_node = pytest.mark.skipif(not Path(NODE).exists(), reason="node not available")
needs_browser = pytest.mark.skipif(
    not (Path(NODE).exists() and PLAYWRIGHT.exists() and CHROME.exists()),
    reason="node, playwright-core, or chromium not available",
)

GOLDEN_PATCH_V2 = {
    "format": "laceleaf-patch@2",
    "base_edition": "field-copy",
    "reviewer": "Sam",
    "created_at": "2026-12-20T12:00:00Z",
    "edits": [
        {
            "table": "labels",
            "key": ["page", "code"],
            "rows": [{"page": 7, "code": "007", "label": "Café"}],
            "partial": False,
            "delete_keys": [[7, "old"]],
            "expected_unit_refs": [[[7, "007"], None], [[7, "old"], "labels:1.0"]],
            "reviewer": "Sam",
            "edited_at": "2026-12-20T11:59:00Z",
            "extra": {"keep": True},
        }
    ],
    "reviews": [
        {
            "layer": "ex",
            "target": "src:3.0",
            "verdict": "correct",
            "aspect": "",
            "note": "No names",
            "reviewer": "Sam",
            "sample": None,
            "reviewed_at": "2026-12-20T11:58:00Z",
            "expected_results_sig": "",
            "extra": {"keep": True},
        }
    ],
}


@laceleaf.tool(columns={"vendor": "cite"})
def find_vendor(page):
    text = page.text()
    if "Flock" in text:
        return {"vendor": page.cite("Flock Safety")}
    if "Axon" in text:
        return {"vendor": page.cite("Axon Enterprise")}
    if "Motorola" in text:
        return {"vendor": page.cite("Motorola Solutions")}
    return []


def _run_node(script: str, extra_env: dict[str, str] | None = None) -> dict:
    env = {
        **os.environ,
        "PATCH_MOD": (ASSETS_DIR / "laceleaf-patch.js").as_uri(),
        "CLIENT_MOD": (ASSETS_DIR / "laceleaf-client.js").as_uri(),
        "INDEX_MOD": (ASSETS_DIR / "index.js").as_uri(),
        **(extra_env or {}),
    }
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    return json.loads(lines[-1])


@contextlib.contextmanager
def _serve(handler: type[http.server.BaseHTTPRequestHandler]) -> Iterator[str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _cdn_reachable() -> bool:
    try:
        with urllib.request.urlopen(urllib.request.Request(DUCKDB_CDN, method="HEAD"), timeout=8) as res:
            return res.status == 200
    except OSError:
        return False


def test_patch_asset_is_bundled_and_listed() -> None:
    assert "laceleaf-patch.js" in ui.asset_names()
    assert ui.ui_url("laceleaf-patch.js") == "/laceleaf/ui/laceleaf-patch.js"


@needs_node
def test_normalize_patch_validation_and_unknown_key_preservation() -> None:
    script = r"""
    const mod = await import(process.env.PATCH_MOD);
    const clientMod = await import(process.env.CLIENT_MOD);
    const { PATCH_FORMAT, REVIEW_VERDICTS, normalizePatch, normalizeEditEntry, normalizeReviewEntry } = mod;

    const normalized = normalizePatch({
      format: PATCH_FORMAT,
      base_edition: "ed-123",
      reviewer: "alice",
      created_at: "2026-05-01T12:00:00.000Z",
      future_top: { version: 3 },
      edits: [
        {
          table: "people",
          key: "id",
          rows: [{ id: 1, name: "Alice" }],
          expected_unit_refs: { "1": "people:1.0" },
          confidence: 0.95,
        },
        {
          table: "labels",
          key: ["page", "code"],
          rows: [{ page: 7, code: "007", label: "Café" }],
          partial: true,
          delete_keys: [[7, "old"]],
          expected_unit_refs: [[[7, "007"], null], [[7, "old"], "labels:1.0"]],
          reviewer: "bob",
          edited_at: "2026-05-01T12:04:00.000Z",
          extra: { keep: true },
        },
      ],
      reviews: [
        { layer: "extracted", target: "extracted:1.0", verdict: "correct", confidence: 0.9 },
        {
          layer: "extracted",
          target: "extracted:2.0",
          verdict: "incorrect",
          aspect: "vendor",
          note: "OCR typo",
          reviewer: "bob",
          sample: "s1",
          reviewed_at: "2026-05-01T12:05:00.000Z",
          expected_results_sig: "",
          extra: { keep: true },
        },
        {
          layer: "extracted",
          target: "extracted:3.0",
          verdict: "correct",
          expected_results_sig: "sig-abc",
        },
      ],
    });

    const minimal = normalizePatch({ format: PATCH_FORMAT });

    const captureErr = (fn) => {
      try { fn(); return null; } catch (e) { return String(e.message || e); }
    };

    const errors = {
      nonObject: captureErr(() => normalizePatch("bad")),
      rejectV1: captureErr(() => normalizePatch({ format: "laceleaf-patch@1", reviews: [] })),
      badFormat: captureErr(() => normalizePatch({ format: "laceleaf-patch@99", reviews: [] })),
      badVerdict: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "found:1.0", verdict: "maybe" }],
      })),
      oldVerdictOk: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "found:1.0", verdict: "ok" }],
      })),
      falsyAspectZero: captureErr(() => normalizeReviewEntry({
        layer: "found", target: "found:1.0", verdict: "correct", aspect: 0,
      })),
      falsyNoteFalse: captureErr(() => normalizeReviewEntry({
        layer: "found", target: "found:1.0", verdict: "correct", note: false,
      })),
      falsyReviewerZero: captureErr(() => normalizeReviewEntry({
        layer: "found", target: "found:1.0", verdict: "correct", reviewer: 0,
      })),
      badResultsSigZero: captureErr(() => normalizeReviewEntry({
        layer: "found", target: "found:1.0", verdict: "correct", expected_results_sig: 0,
      })),
      badResultsSigFalse: captureErr(() => normalizeReviewEntry({
        layer: "found", target: "found:1.0", verdict: "correct", expected_results_sig: false,
      })),
      missingLayer: captureErr(() => normalizeReviewEntry({ layer: "  ", target: "found:1.0", verdict: "correct" })),
      missingTarget: captureErr(() => normalizeReviewEntry({ layer: "found", target: "", verdict: "correct" })),
      badReviewsType: captureErr(() => normalizePatch({ format: PATCH_FORMAT, reviews: {} })),
      badEditsType: captureErr(() => normalizePatch({ format: PATCH_FORMAT, edits: {} })),
      editEmptyOps: captureErr(() => normalizeEditEntry({ table: "t", key: ["id"], rows: [], delete_keys: [] })),
      editBadPartial: captureErr(() => normalizeEditEntry({ table: "t", key: ["id"], rows: [{ id: 1 }], partial: "false" })),
      editMissingKeyCol: captureErr(() => normalizeEditEntry({ table: "t", key: ["id"], rows: [{ name: "x" }] })),
      editBadCompositeDelete: captureErr(() => normalizeEditEntry({ table: "t", key: ["a", "b"], delete_keys: [[1]] })),
      editDupExpectedRef: captureErr(() => normalizeEditEntry({
        table: "t",
        key: ["id"],
        rows: [{ id: 1 }],
        expected_unit_refs: [[1, "t:1.0"], [1, "t:2.0"]],
      })),
      editBadExpectedRefVal: captureErr(() => normalizeEditEntry({
        table: "t",
        key: ["id"],
        rows: [{ id: 1 }],
        expected_unit_refs: [[1, 42]],
      })),
    };

    console.log(JSON.stringify({
      format: PATCH_FORMAT,
      verdicts: REVIEW_VERDICTS,
      reexported:
        clientMod.PATCH_FORMAT === PATCH_FORMAT
        && typeof clientMod.normalizePatch === "function"
        && typeof clientMod.normalizeEditEntry === "function"
        && typeof clientMod.collapseTableEdits === "function",
      normalized,
      minimal,
      errors,
    }));
    """
    res = _run_node(script)
    assert res["format"] == "laceleaf-patch@2"
    assert res["verdicts"] == ["correct", "incorrect", "uncertain", "cleared"]
    assert res["reexported"] is True

    norm = res["normalized"]
    assert norm["base_edition"] == "ed-123"
    assert norm["reviewer"] == "alice"
    assert norm["future_top"] == {"version": 3}
    assert norm["edits"][0] == {
        "table": "people",
        "key": ["id"],
        "rows": [{"id": 1, "name": "Alice"}],
        "partial": False,
        "delete_keys": [],
        "expected_unit_refs": [["1", "people:1.0"]],
        "reviewer": "alice",
        "edited_at": "2026-05-01T12:00:00.000Z",
        "confidence": 0.95,
    }
    assert norm["edits"][1] == {
        "table": "labels",
        "key": ["page", "code"],
        "rows": [{"page": 7, "code": "007", "label": "Café"}],
        "partial": True,
        "delete_keys": [[7, "old"]],
        "expected_unit_refs": [[[7, "007"], None], [[7, "old"], "labels:1.0"]],
        "reviewer": "bob",
        "edited_at": "2026-05-01T12:04:00.000Z",
        "extra": {"keep": True},
    }
    assert norm["reviews"][0] == {
        "layer": "extracted",
        "target": "extracted:1.0",
        "verdict": "correct",
        "aspect": "",
        "note": "",
        "reviewer": "alice",
        "sample": None,
        "reviewed_at": "2026-05-01T12:00:00.000Z",
        "expected_results_sig": None,
        "confidence": 0.9,
    }
    assert norm["reviews"][1] == {
        "layer": "extracted",
        "target": "extracted:2.0",
        "verdict": "incorrect",
        "aspect": "vendor",
        "note": "OCR typo",
        "reviewer": "bob",
        "sample": "s1",
        "reviewed_at": "2026-05-01T12:05:00.000Z",
        "expected_results_sig": "",
        "extra": {"keep": True},
    }
    assert norm["reviews"][2]["expected_results_sig"] == "sig-abc"

    assert res["minimal"]["base_edition"] is None
    assert res["minimal"]["reviewer"] == ""
    assert res["minimal"]["edits"] == []
    assert res["minimal"]["reviews"] == []

    for key, msg in res["errors"].items():
        assert msg is not None and len(msg) > 0, f"expected error for {key}"
    assert "format" in res["errors"]["rejectV1"].lower()
    assert "format" in res["errors"]["badFormat"].lower()
    assert "target" in res["errors"]["missingTarget"].lower()


@needs_node
def test_golden_fixture_v2_lossless_round_trip() -> None:
    script = r"""
    const { normalizePatch, encodePatchUrl, decodePatchUrl, readPatchFromFile } = await import(process.env.PATCH_MOD);
    const golden = JSON.parse(process.env.GOLDEN_JSON);

    const normalized = normalizePatch(golden);
    const hashUrl = await encodePatchUrl(golden);
    const fromHash = await decodePatchUrl(hashUrl);
    const fromJsonString = await readPatchFromFile(JSON.stringify(golden));
    const fromBlob = await readPatchFromFile(new Blob([JSON.stringify(golden)], { type: "application/json" }));
    const fromHashFile = await readPatchFromFile(hashUrl);

    console.log(JSON.stringify({
      normalized,
      fromHash,
      fromJsonString,
      fromBlob,
      fromHashFile,
      hashUrl,
    }));
    """
    res = _run_node(script, {"GOLDEN_JSON": json.dumps(GOLDEN_PATCH_V2)})
    assert res["hashUrl"].startswith("#patch=")
    for field in ("normalized", "fromHash", "fromJsonString", "fromBlob", "fromHashFile"):
        assert res[field] == GOLDEN_PATCH_V2, f"mismatch in {field}"
        assert res[field]["edits"][0]["extra"] == {"keep": True}
        assert res[field]["reviews"][0]["extra"] == {"keep": True}
        assert res[field]["reviews"][0]["expected_results_sig"] == ""
        assert res[field]["edits"][0]["rows"][0]["page"] == 7
        assert res[field]["edits"][0]["rows"][0]["code"] == "007"
        assert res[field]["edits"][0]["rows"][0]["label"] == "Café"
        assert res[field]["edits"][0]["expected_unit_refs"] == [[[7, "007"], None], [[7, "old"], "labels:1.0"]]


@needs_node
def test_collapse_table_edits_all_transitions() -> None:
    script = r"""
    const { collapseTableEdits } = await import(process.env.PATCH_MOD);

    const log = [
      // 1. Insert new key 10 then partial update -> single net full upsert with [10, null]
      {
        table: "people",
        key: ["id"],
        rows: [{ id: 10, name: "New", role: "Intern" }],
        partial: false,
        delete_keys: [],
        base_unit_refs: [[10, null]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:00:00Z",
      },
      {
        table: "people",
        key: ["id"],
        rows: [{ id: 10, role: "Reporter" }],
        partial: true,
        delete_keys: [],
        base_unit_refs: [[10, null]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:01:00Z",
      },
      // 2. Insert new key 11 then delete -> net no-op (drops completely)
      {
        table: "people",
        key: ["id"],
        rows: [{ id: 11, name: "Temp" }],
        partial: false,
        delete_keys: [],
        base_unit_refs: [[11, null]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:02:00Z",
      },
      {
        table: "people",
        key: ["id"],
        rows: [],
        partial: false,
        delete_keys: [11],
        base_unit_refs: [[11, null]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:03:00Z",
      },
      // 3. Existing key 1 updated twice with partial -> single merged partial upsert with [1, "people:1.0"]
      {
        table: "people",
        key: ["id"],
        rows: [{ id: 1, name: "Alice V2" }],
        partial: true,
        delete_keys: [],
        base_unit_refs: [[1, "people:1.0"]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:04:00Z",
      },
      {
        table: "people",
        key: ["id"],
        rows: [{ id: 1, role: "Lead" }],
        partial: true,
        delete_keys: [],
        base_unit_refs: [[1, "people:1.0"]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:05:00Z",
      },
      // 4. Existing key 2 updated then deleted -> net delete with [2, "people:2.0"]
      {
        table: "people",
        key: ["id"],
        rows: [{ id: 2, name: "Bob V2" }],
        partial: true,
        delete_keys: [],
        base_unit_refs: [[2, "people:2.0"]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:06:00Z",
      },
      {
        table: "people",
        key: ["id"],
        rows: [],
        partial: false,
        delete_keys: [2],
        base_unit_refs: [[2, "people:2.0"]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:07:00Z",
      },
      // 5. Existing key 3 deleted then re-inserted (even with partial: true) -> net full upsert with [3, "people:3.0"]
      {
        table: "people",
        key: ["id"],
        rows: [],
        partial: false,
        delete_keys: [3],
        base_unit_refs: [[3, "people:3.0"]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:08:00Z",
      },
      {
        table: "people",
        key: ["id"],
        rows: [{ id: 3, name: "Carol Reborn", role: "Editor" }],
        partial: true,
        delete_keys: [],
        base_unit_refs: [[3, "people:3.0"]],
        reviewer: "alice",
        edited_at: "2026-12-20T10:09:00Z",
      },
      // 6. Composite key table edited earlier (should sort before people due to earlier edited_at)
      {
        table: "labels",
        key: ["page", "code"],
        rows: [{ page: 7, code: "007", label: "First" }, { page: 7, code: "tmp", label: "DropMe" }],
        partial: false,
        delete_keys: [],
        base_unit_refs: [[[7, "007"], null], [[7, "tmp"], null]],
        reviewer: "sam",
        edited_at: "2026-12-20T09:00:00Z",
      },
      {
        table: "labels",
        key: ["page", "code"],
        rows: [{ page: 7, code: "007", label: "Café" }],
        partial: true,
        delete_keys: [[7, "tmp"], [7, "old"]],
        base_unit_refs: [[[7, "007"], null], [[7, "tmp"], null], [[7, "old"], "labels:1.0"]],
        reviewer: "sam",
        edited_at: "2026-12-20T09:05:00Z",
      },
      // 7. Table whose only change is insert+delete -> completely omitted!
      {
        table: "ephemeral",
        key: ["k"],
        rows: [{ k: "x", v: 1 }],
        partial: false,
        base_unit_refs: [["x", null]],
        edited_at: "2026-12-20T08:00:00Z",
      },
      {
        table: "ephemeral",
        key: ["k"],
        delete_keys: ["x"],
        base_unit_refs: [["x", null]],
        edited_at: "2026-12-20T08:01:00Z",
      },
    ];

    console.log(JSON.stringify({ collapsed: collapseTableEdits(log) }));
    """
    res = _run_node(script)
    collapsed = res["collapsed"]
    # Order: labels (09:05) then people full+deletes (10:09) then people partial (10:09); ephemeral dropped!
    assert [e["table"] for e in collapsed] == ["labels", "people", "people"]

    labels = collapsed[0]
    assert labels["key"] == ["page", "code"]
    assert labels["partial"] is False
    assert labels["rows"] == [{"page": 7, "code": "007", "label": "Café"}]
    assert labels["delete_keys"] == [[7, "old"]]
    assert labels["expected_unit_refs"] == [[[7, "007"], None], [[7, "old"], "labels:1.0"]]

    people_full = collapsed[1]
    assert people_full["partial"] is False
    assert people_full["rows"] == [
        {"id": 10, "name": "New", "role": "Reporter"},
        {"id": 3, "name": "Carol Reborn", "role": "Editor"},
    ]
    assert people_full["delete_keys"] == [2]
    assert people_full["expected_unit_refs"] == [[10, None], [3, "people:3.0"], [2, "people:2.0"]]

    people_partial = collapsed[2]
    assert people_partial["partial"] is True
    assert people_partial["rows"] == [{"id": 1, "name": "Alice V2", "role": "Lead"}]
    assert people_partial["delete_keys"] == []
    assert people_partial["expected_unit_refs"] == [[1, "people:1.0"]]


@needs_node
def test_encode_decode_patch_url_and_payload_size() -> None:
    script = r"""
    const { PATCH_FORMAT, encodePatchUrl, decodePatchUrl, readPatchFromFile } = await import(process.env.PATCH_MOD);

    const unicodePatch = {
      format: PATCH_FORMAT,
      base_edition: "abc123",
      reviewer: "alice",
      created_at: "2026-05-01T12:00:00.000Z",
      edits: [
        {
          table: "people",
          key: ["id"],
          rows: [{ id: 1, name: "José Café — 日本語" }],
          partial: true,
          delete_keys: [],
          expected_unit_refs: [[1, "people:1.0"]],
          reviewer: "alice",
          edited_at: "2026-05-01T12:00:30.000Z",
        },
      ],
      reviews: [
        {
          layer: "found",
          target: "found:1.0",
          verdict: "correct",
          aspect: "vendor",
          note: "Verified café résumé — 日本語 ✅ 'quotes'",
          reviewer: "alice",
          sample: "audit-1",
          reviewed_at: "2026-05-01T12:01:00.000Z",
          expected_results_sig: null,
        },
      ],
    };

    const hashOnly = await encodePatchUrl(unicodePatch);
    const fullUrl = await encodePatchUrl(unicodePatch, { baseUrl: "https://example.org/viewer/?v=1#old" });
    const barePayload = hashOnly.slice("#patch=".length);

    const decodedHash = await decodePatchUrl(hashOnly);
    const decodedFull = await decodePatchUrl(fullUrl);
    const decodedMultiParam = await decodePatchUrl(`https://example.org/viewer/#tab=2&patch=${barePayload}&mode=diff`);
    const decodedParam = await decodePatchUrl(`patch=${barePayload}`);
    const decodedBare = await decodePatchUrl(barePayload);

    const fromBlobJson = await readPatchFromFile(new Blob([JSON.stringify(unicodePatch)], { type: "application/json" }));
    const fromBlobHash = await readPatchFromFile(new Blob([hashOnly], { type: "text/plain" }));

    const fifty = {
      format: PATCH_FORMAT,
      base_edition: "a".repeat(64),
      reviewer: "alice",
      created_at: "2026-05-01T12:00:00.000Z",
      edits: [],
      reviews: Array.from({ length: 50 }, (_, i) => ({
        layer: "extracted",
        target: `extracted:${i + 1}.0`,
        verdict: i % 5 === 0 ? "incorrect" : "correct",
        aspect: i % 2 === 0 ? "vendor" : "",
        note: i % 5 === 0 ? `Mismatch on page ${i + 1}` : "",
        reviewer: "alice",
        sample: null,
        reviewed_at: `2026-05-01T12:${String(i).padStart(2, "0")}:00.000Z`,
        expected_results_sig: null,
      })),
    };
    const rawFiftyBytes = new TextEncoder().encode(JSON.stringify(fifty)).byteLength;
    const fiftyHash = await encodePatchUrl(fifty);
    const fiftyDecoded = await decodePatchUrl(fiftyHash);

    const captureAsyncErr = async (fn) => {
      try { await fn(); return null; } catch (e) { return String(e.message || e); }
    };

    // Compress invalid UTF-8 bytes inside gzip to verify fatal UTF-8 decoding
    const cs = new CompressionStream("gzip");
    const w = cs.writable.getWriter();
    const r = cs.readable.getReader();
    const readBad = (async () => {
      const parts = [];
      let total = 0;
      while (true) {
        const { done, value } = await r.read();
        if (done) break;
        parts.push(value);
        total += value.byteLength;
      }
      const out = new Uint8Array(total);
      let off = 0;
      for (const p of parts) { out.set(p, off); off += p.byteLength; }
      return out;
    })();
    await Promise.all([readBad, (async () => { await w.write(new Uint8Array([0xff, 0xfe, 0xfd])); await w.close(); })()]);
    const badUtf8Gzip = await readBad;
    const badUtf8B64 = btoa(String.fromCharCode(...badUtf8Gzip)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");

    console.log(JSON.stringify({
      hashOnly,
      fullUrl,
      isUrlSafe: /^[A-Za-z0-9_-]+$/.test(barePayload),
      roundTripMatch:
        JSON.stringify(decodedHash) === JSON.stringify(unicodePatch)
        && JSON.stringify(decodedFull) === JSON.stringify(unicodePatch)
        && JSON.stringify(decodedMultiParam) === JSON.stringify(unicodePatch)
        && JSON.stringify(decodedParam) === JSON.stringify(unicodePatch)
        && JSON.stringify(decodedBare) === JSON.stringify(unicodePatch)
        && JSON.stringify(fromBlobJson) === JSON.stringify(unicodePatch)
        && JSON.stringify(fromBlobHash) === JSON.stringify(unicodePatch),
      rawFiftyBytes,
      fiftyHashLen: fiftyHash.length,
      fiftyCount: fiftyDecoded.reviews.length,
      missingFragmentErr: await captureAsyncErr(() => decodePatchUrl("https://example.org/viewer/")),
      badBase64Err: await captureAsyncErr(() => decodePatchUrl("#patch=!!!not-base64!!!")),
      corruptGzipErr: await captureAsyncErr(() => decodePatchUrl("#patch=AAAA")),
      badUtf8Err: await captureAsyncErr(() => decodePatchUrl(`#patch=${badUtf8B64}`)),
    }));
    """
    res = _run_node(script)
    assert res["hashOnly"].startswith("#patch=")
    assert res["fullUrl"].startswith("https://example.org/viewer/?v=1#patch=")
    assert "#old" not in res["fullUrl"]
    assert res["isUrlSafe"] is True
    assert res["roundTripMatch"] is True
    assert res["fiftyCount"] == 50
    assert res["fiftyHashLen"] < res["rawFiftyBytes"]
    assert res["fiftyHashLen"] < 3000
    assert res["missingFragmentErr"]
    assert res["badBase64Err"]
    assert res["corruptGzipErr"]
    assert res["badUtf8Err"]


@needs_node
def test_compare_patches_semantics() -> None:
    script = r"""
    const { PATCH_FORMAT, comparePatches } = await import(process.env.PATCH_MOD);

    const mine = {
      format: PATCH_FORMAT,
      base_edition: "ed-1",
      reviewer: "alice",
      created_at: "2026-05-01T12:00:00.000Z",
      reviews: [
        { layer: "found", target: "found:1.0", verdict: "incorrect", aspect: "vendor", note: "first look" },
        { layer: "found", target: "found:1.0", verdict: "correct", aspect: "vendor", note: "double checked" },
        { layer: "found", target: "found:2.0", verdict: "incorrect", aspect: "" },
        { layer: "found", target: "found:3.0", verdict: "uncertain", aspect: "amount" },
        { layer: "found", target: "found:5.0", verdict: "correct", aspect: "" },
        { layer: "found", target: "found:5.0", verdict: "cleared", aspect: "" },
      ],
    };

    const theirs = {
      format: PATCH_FORMAT,
      base_edition: "ed-1",
      reviewer: "bob",
      created_at: "2026-05-01T12:10:00.000Z",
      reviews: [
        { layer: "found", target: "found:1.0", verdict: "correct", aspect: "vendor" },
        { layer: "found", target: "found:2.0", verdict: "correct", aspect: "" },
        { layer: "found", target: "found:4.0", verdict: "incorrect", aspect: "" },
        { layer: "found", target: "found:5.0", verdict: "correct", aspect: "" },
      ],
    };

    console.log(JSON.stringify(comparePatches(mine, theirs)));
    """
    res = _run_node(script)
    assert res["summary"] == {"agree": 1, "disagree": 1, "only_mine": 1, "only_theirs": 2, "total": 5}
    assert res["agree"][0]["target"] == "found:1.0"
    assert res["agree"][0]["mine"]["verdict"] == "correct"
    assert res["agree"][0]["mine"]["note"] == "double checked"
    assert res["agree"][0]["theirs"]["verdict"] == "correct"
    assert res["disagree"][0]["target"] == "found:2.0"
    assert res["disagree"][0]["mine"]["verdict"] == "incorrect"
    assert res["disagree"][0]["theirs"]["verdict"] == "correct"
    assert res["only_mine"][0]["target"] == "found:3.0"
    assert res["only_mine"][0]["theirs"] is None
    assert [x["target"] for x in res["only_theirs"]] == ["found:4.0", "found:5.0"]
    assert all(x["mine"] is None for x in res["only_theirs"])


def _assert_node_drafts_results(res: dict, edition_1: str) -> None:
    assert res["roLocalDrafts"] is False
    assert res["roEditionIsManifest"] is True and res["roEditionId"] == edition_1
    assert res["roReviewErr"]["code"] == "read_only" and res["roSaveErr"]["code"] == "read_only"
    assert res["policyErr"]["code"] == "policy_violation"
    assert res["keylessErr"]["code"] == "invalid_argument"
    assert res["keyDiffersErr"]["code"] == "key_differs"
    assert res["missingKeyErr"]["code"] == "invalid_argument"

    assert res["kind"] == "published" and res["localDrafts"] is True
    assert res["editionIsManifest"] is True and res["editionId"] == edition_1
    assert res["s1"] == {"local": True, "inserted": 2, "updated": 0, "deleted": 0}
    assert res["s2"] == {"local": True, "inserted": 0, "updated": 1, "deleted": 0}
    assert res["s3"] == {"local": True, "inserted": 0, "updated": 0, "deleted": 1}
    assert res["editLogCount"] == 3
    assert res["r0"]["local"] is True and res["r0"]["review_id"] == 1
    assert res["r1"]["local"] is True and res["r1"]["review_id"] == 2
    assert res["r2"]["local"] is True and res["r2"]["review_id"] == 3
    assert res["r2"]["entry"]["expected_results_sig"] == ""
    assert res["draftLogCount"] == 5

    exported = res["exported"]
    assert exported["format"] == "laceleaf-patch@2"
    assert exported["base_edition"] == edition_1 and exported["reviewer"] == "alice"
    assert len(exported["edits"]) == 1
    assert exported["edits"][0]["table"] == "notes"
    assert exported["edits"][0]["rows"] == [{"id": 1, "text": "draft 1", "tag": "verified"}]
    assert exported["edits"][0]["delete_keys"] == []
    assert exported["edits"][0]["expected_unit_refs"] == [[1, None]]
    assert [(r["target"], r["verdict"], r["note"], r["expected_results_sig"]) for r in exported["reviews"]] == [
        ("found:1.0", "correct", "exact match", None),
        ("found:2.0", "incorrect", "wrong company", ""),
        ("found:9.0", "cleared", "withdrawn", None),
    ]
    assert res["downloadedFilename"] == "alice.json" and res["downloadedMatchesExport"] is True
    assert res["shareUrl"].startswith("https://example.org/app/#patch=")
    assert res["loadedSummary"] == {"agree": 1, "disagree": 1, "only_mine": 0, "only_theirs": 1, "total": 3}
    assert res["directSummary"] == res["loadedSummary"]
    assert res["watchCount"] == 10  # 3 saves + 5 reviews + 1 loadPeerPatch + 1 clearDrafts
    assert len(res["prior"]) == 1 and res["prior"][0]["editionId"] == edition_1
    assert len(res["prior"][0]["reviews"]) == 3 and len(res["prior"][0]["edits"]) == 1
    assert res["priorAfterClear"] == []
    assert res["afterClearReviewsCount"] == 0 and res["afterClearEditsCount"] == 0


@needs_node
def test_published_client_local_drafts_in_node(tmp_path: Path) -> None:
    pub = tmp_path / "pub"
    (pub / "manifests").mkdir(parents=True)
    edition_1 = "deadbeef" * 8
    edition_2 = "cafebabe" * 8
    manifest_body = {
        "version": 1,
        "relations": {
            "found": {"name": "found", "kind": "layer", "policy": "derived", "keys": [], "dependencies": []},
            "people": {"name": "people", "kind": "table", "policy": "keyed", "keys": ["id"], "dependencies": []},
            "keyless": {"name": "keyless", "kind": "table", "policy": "keyed", "keys": [], "dependencies": []},
        },
        "read": {},
        "web": {},
    }
    (pub / "latest").write_text(json.dumps({"version": 1, "manifest": edition_1}), encoding="utf-8")
    (pub / "manifests" / f"{edition_1}.json").write_text(json.dumps(manifest_body), encoding="utf-8")
    (pub / "manifests" / f"{edition_2}.json").write_text(json.dumps(manifest_body), encoding="utf-8")

    class Static(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

    script = r"""
    const { connect, encodePatchUrl, PATCH_FORMAT } = await import(process.env.CLIENT_MOD);
    const fs = await import("node:fs");

    // 1. Default published client (localDrafts falsy) must remain read-only for both review() and save()
    const roClient = await connect(process.env.PUB_URL);
    const captureAsyncErr = async (fn) => {
      try { await fn(); return null; }
      catch (e) { return { code: e.code ?? null, message: String(e.message || e) }; }
    };
    const roReviewErr = await captureAsyncErr(() => roClient.review("found", "found:1.0", "correct"));
    const roSaveErr = await captureAsyncErr(() => roClient.save("people", [{ id: 1, name: "Alice" }]));

    // 2. Shared custom storage adapter to test drafts + republish priorEditionDrafts() in Node
    const sharedStorage = new Map();
    const client = await connect(process.env.PUB_URL, {
      localDrafts: true,
      reviewer: "alice",
      storage: sharedStorage,
    });

    const watchEvents = [];
    const stopWatch = client.watch((rev) => watchEvents.push(rev));

    // Reject save on non-keyed derived layer, existing keyless table, wrong key, and missing key on brand-new table
    const policyErr = await captureAsyncErr(() => client.save("found", [{ id: 1 }]));
    const keylessErr = await captureAsyncErr(() => client.save("keyless", [{ id: 1 }], { key: "id" }));
    const keyDiffersErr = await captureAsyncErr(() => client.save("people", [{ other: 1 }], { key: "other" }));
    const missingKeyErr = await captureAsyncErr(() => client.save("brand_new", [{ id: 1 }]));

    // Save local edits on a brand-new table (insert, partial update, insert+delete no-op)
    const s1 = await client.save("notes", [{ id: 1, text: "draft 1" }, { id: 2, text: "temp" }], { key: "id" });
    const s2 = await client.save("notes", [{ id: 1, tag: "verified" }], { partial: true });
    const s3 = await client.save("notes", [], { deleteKeys: [2] });
    const editLog = await client.draftEdits();

    // Update verdict on found:1.0 (incorrect -> correct) to verify exportPatch collapses to 1 latest entry
    const r0 = await client.review("found", "found:1.0", "incorrect", { aspect: "vendor", note: "initial" });
    const r1 = await client.review("found", "found:1.0", "correct", { aspect: "vendor", note: "exact match" });
    const r2 = await client.review("found", "found:2.0", "incorrect", { note: "wrong company", expectedResultsSig: "" });
    await client.review("found", "found:9.0", "correct", { note: "temp" });
    await client.review("found", "found:9.0", "cleared", { note: "withdrawn" });

    const drafts = await client.draftReviews();
    const exported = await client.exportPatch();
    const downloaded = await client.downloadPatch({ filename: "alice.json" });
    const shareUrl = await client.sharePatchUrl({ baseUrl: "https://example.org/app/" });

    const bobPatch = {
      format: PATCH_FORMAT,
      base_edition: client.editionId,
      reviewer: "bob",
      created_at: "2026-05-01T12:30:00.000Z",
      reviews: [
        { layer: "found", target: "found:1.0", verdict: "correct", aspect: "vendor" },
        { layer: "found", target: "found:2.0", verdict: "correct" },
        { layer: "found", target: "found:3.0", verdict: "uncertain" },
      ],
    };
    const bobHash = await encodePatchUrl(bobPatch);
    const loadedPeer = await client.loadPeerPatch(bobHash);
    const directCmp = await client.compareWith(bobPatch);

    // Simulate republishing at the same URL before clearing edition 1 drafts
    fs.writeFileSync(process.env.LATEST_PATH, JSON.stringify({ version: 2, manifest: process.env.EDITION_2 }));
    const client2 = await connect(process.env.PUB_URL, {
      localDrafts: true,
      reviewer: "alice",
      storage: sharedStorage,
    });
    const prior = await client2.priorEditionDrafts();

    await client.clearDrafts();
    const afterClearReviews = await client.draftReviews();
    const afterClearEdits = await client.draftEdits();
    const priorAfterClear = await client2.priorEditionDrafts();
    stopWatch();

    console.log(JSON.stringify({
      roLocalDrafts: roClient.localDrafts,
      roEditionIsManifest: roClient.edition === roClient.manifest && typeof roClient.edition === "object",
      roEditionId: roClient.editionId,
      roReviewErr,
      roSaveErr,
      policyErr,
      keylessErr,
      keyDiffersErr,
      missingKeyErr,
      kind: client.kind,
      localDrafts: client.localDrafts,
      editionIsManifest: client.edition === client.manifest && typeof client.edition === "object",
      editionId: client.editionId,
      s1: { local: s1.local, inserted: s1.inserted, updated: s1.updated, deleted: s1.deleted },
      s2: { local: s2.local, inserted: s2.inserted, updated: s2.updated, deleted: s2.deleted },
      s3: { local: s3.local, inserted: s3.inserted, updated: s3.updated, deleted: s3.deleted },
      editLogCount: editLog.length,
      r0,
      r1,
      r2,
      draftLogCount: drafts.length,
      exported,
      downloadedFilename: downloaded.filename,
      downloadedMatchesExport: JSON.parse(downloaded.json).reviews.length === 3 && JSON.parse(downloaded.json).edits.length === 1,
      shareUrl,
      loadedSummary: loadedPeer.comparison.summary,
      directSummary: directCmp.summary,
      watchCount: watchEvents.length,
      prior,
      priorAfterClear,
      afterClearReviewsCount: afterClearReviews.length,
      afterClearEditsCount: afterClearEdits.length,
    }));
    """

    with _serve(functools.partial(Static, directory=str(pub))) as origin:  # type: ignore[arg-type]
        res = _run_node(
            script,
            {
                "PUB_URL": origin + "/",
                "LATEST_PATH": str(pub / "latest"),
                "EDITION_2": edition_2,
            },
        )

    _assert_node_drafts_results(res, edition_1)


BROWSER_E2E_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"></head>
<body>
<script type="module">
import { connect, encodePatchUrl, PATCH_FORMAT } from "./assets/laceleaf-client.js";
import * as uiIndex from "./assets/index.js";

window.__runPhase1 = async () => {
  const ro = await connect("./pub/");
  const client = await connect("./pub/", { localDrafts: true, reviewer: "alice" });
  await client.clearDrafts();
  const found = await client.query('SELECT unit_ref, page FROM "found" ORDER BY page');
  const refs = found.rows.map((r) => r[0]);

  const trickyNote = "confirmed 'Flock' \\ path \u0000 '); DROP TABLE \"found\"; --";
  await client.review("found", refs[0], "incorrect", { aspect: "vendor", note: "initial mistake" });
  const r1 = await client.review("found", refs[0], "correct", { aspect: "vendor", note: trickyNote });
  const r2 = await client.review("found", refs[1], "incorrect", { aspect: "vendor", note: "wrong vendor" });
  const drafts = await client.draftReviews();
  const sqlDrafts = await client.query(
    'SELECT layer, target, verdict, aspect, note, reviewer FROM "draft_reviews" ORDER BY target',
  );

  const bobNote = "peer 'note' \\ \u0000 '); SELECT 1; --";
  const bobPatch = {
    format: PATCH_FORMAT,
    base_edition: client.editionId,
    reviewer: "bob",
    created_at: "2026-05-01T14:00:00.000Z",
    reviews: [
      { layer: "found", target: refs[0], verdict: "correct", aspect: "vendor", note: bobNote },
      { layer: "found", target: refs[1], verdict: "correct", aspect: "vendor", note: "looks fine to bob" },
      { layer: "found", target: refs[2], verdict: "uncertain", aspect: "vendor", note: "needs check" },
    ],
  };
  const bobHash = await encodePatchUrl(bobPatch);

  return {
    kind: client.kind,
    localDrafts: client.localDrafts,
    indexExportsPatch: uiIndex.PATCH_FORMAT === PATCH_FORMAT && uiIndex.encodePatchUrl === encodePatchUrl,
    roEditionIsManifest: ro.edition === ro.manifest && typeof ro.edition === "object",
    roEditionId: ro.editionId,
    editionIsManifest: client.edition === client.manifest && typeof client.edition === "object",
    editionId: client.editionId,
    refs,
    trickyNote,
    bobNote,
    r1,
    r2,
    draftLogCount: drafts.length,
    sqlDrafts,
    bobHash,
  };
};

window.__runPhase2AfterReload = async () => {
  const client = await connect("./pub/", { localDrafts: true, reviewer: "alice" });
  const persisted = await client.draftReviews();

  const sqlPersisted = await client.query(
    'SELECT target, verdict, reviewer, note FROM "draft_reviews" ORDER BY target',
  );

  const loaded = await client.loadPeerPatch(location.hash);
  const cmp = await client.compareWith(location.hash);

  const joined = await client.query(`
    SELECT f.page, d.verdict AS alice_verdict, p.verdict AS bob_verdict,
           CASE
             WHEN d.verdict IS NOT NULL AND p.verdict IS NOT NULL AND d.verdict = p.verdict THEN 'agree'
             WHEN d.verdict IS NOT NULL AND p.verdict IS NOT NULL THEN 'disagree'
             WHEN d.verdict IS NOT NULL THEN 'only_mine'
             ELSE 'only_theirs'
           END AS status
    FROM "found" f
    LEFT JOIN "draft_reviews" d ON d.target = f.unit_ref AND d.layer = 'found'
    LEFT JOIN "peer_reviews" p ON p.target = f.unit_ref AND p.layer = 'found'
    ORDER BY f.page
  `);

  const peerNoteSql = await client.query(
    'SELECT note FROM "peer_reviews" WHERE reviewer = ? ORDER BY target LIMIT 1',
    ["bob"],
  );

  const carolPatch = {
    format: PATCH_FORMAT,
    base_edition: client.editionId,
    reviewer: "carol",
    created_at: "2026-05-01T14:05:00.000Z",
    reviews: [
      { layer: "found", target: loaded.patch.reviews[0].target, verdict: "correct", aspect: "vendor", note: "carol correct" },
    ],
  };
  await client.loadPeerPatch(carolPatch);
  const peerReviewersSql = await client.query(
    'SELECT DISTINCT reviewer FROM "peer_reviews" ORDER BY reviewer',
  );

  const exported = await client.exportPatch();
  await client.clearDrafts();
  const afterClearSql = await client.query('SELECT count(*) AS n FROM "draft_reviews"');

  return {
    editionIsManifest: client.edition === client.manifest && typeof client.edition === "object",
    editionId: client.editionId,
    persistedLogCount: persisted.length,
    sqlPersisted,
    loadedSummary: loaded.comparison.summary,
    cmpSummary: cmp.summary,
    joined,
    peerNote: peerNoteSql.rows[0][0],
    peerReviewers: peerReviewersSql.rows.map((r) => r[0]),
    exportedFormat: exported.format,
    exportedBaseEdition: exported.base_edition,
    exportedCount: exported.reviews.length,
    afterClearCount: afterClearSql.rows[0][0],
  };
};

window.__ready = true;
</script>
</body></html>
"""

BROWSER_E2E_RUNNER = r"""
const { chromium } = require(process.env.PLAYWRIGHT);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (e) => { errors.push(String(e)); console.error("PAGEERROR:", e); });
    page.on("console", (msg) => { if (msg.type() === "error") console.error("CONSOLE:", msg.text()); });

    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
    const phase1 = await page.evaluate(() => window.__runPhase1());

    const urlWithHash = process.env.URL + phase1.bobHash;
    await page.goto("about:blank");
    await page.goto(urlWithHash);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
    const phase2 = await page.evaluate(() => window.__runPhase2AfterReload());

    console.log(JSON.stringify({ phase1, phase2, errors }));
  } finally {
    await browser.close();
  }
})().catch((err) => { console.error(err); process.exit(1); });
"""


def _assert_e2e_results(p1: dict, p2: dict, expected_edition: str) -> None:
    assert p1["kind"] == "published"
    assert p1["localDrafts"] is True
    assert p1["indexExportsPatch"] is True
    assert p1["roEditionIsManifest"] is True and p1["roEditionId"] == expected_edition
    assert p1["editionIsManifest"] is True and p1["editionId"] == expected_edition
    assert len(p1["refs"]) == 3
    assert p1["r1"]["local"] is True and p1["r1"]["review_id"] == 2
    assert p1["r2"]["local"] is True and p1["r2"]["review_id"] == 3
    assert p1["draftLogCount"] == 3
    assert "\x00" in p1["trickyNote"] and "DROP TABLE" in p1["trickyNote"]
    assert p1["sqlDrafts"]["rows"] == [
        ["found", p1["refs"][0], "correct", "vendor", p1["trickyNote"], "alice"],
        ["found", p1["refs"][1], "incorrect", "vendor", "wrong vendor", "alice"],
    ]
    assert p1["bobHash"].startswith("#patch=")

    assert p2["editionIsManifest"] is True and p2["editionId"] == expected_edition
    assert p2["persistedLogCount"] == 3
    assert p2["sqlPersisted"]["rows"] == [
        [p1["refs"][0], "correct", "alice", p1["trickyNote"]],
        [p1["refs"][1], "incorrect", "alice", "wrong vendor"],
    ]
    assert p2["loadedSummary"] == {"agree": 1, "disagree": 1, "only_mine": 0, "only_theirs": 1, "total": 3}
    assert p2["cmpSummary"] == p2["loadedSummary"]
    assert p2["joined"]["rows"] == [
        [1, "correct", "correct", "agree"],
        [2, "incorrect", "correct", "disagree"],
        [3, None, "uncertain", "only_theirs"],
    ]
    assert "\x00" in p2["peerNote"] and p2["peerNote"] == p1["bobNote"]
    assert p2["peerReviewers"] == ["bob", "carol"]
    assert p2["exportedFormat"] == "laceleaf-patch@2"
    assert p2["exportedBaseEdition"] == expected_edition
    assert p2["exportedCount"] == 2
    assert p2["afterClearCount"] == 0


@needs_browser
def test_published_client_drafts_browser_e2e(tmp_path: Path) -> None:
    if not _cdn_reachable():
        pytest.skip(f"DuckDB-WASM CDN unreachable: {DUCKDB_CDN}")

    pdf = make_pdf(
        tmp_path / "contracts.pdf",
        [
            "Page 1: Flock Safety camera agreement.",
            "Page 2: Axon Enterprise body camera renewal.",
            "Page 3: Motorola Solutions radio upgrade.",
        ],
    )
    b = laceleaf.open(tmp_path / "bucket", create=True)
    try:
        b.add_files("docs", [pdf], root=tmp_path)
        b.run(find_vendor, over=b.pages("docs"), into="found")
        site = tmp_path / "site"
        pub_summary = b.publish((site / "pub").as_uri())
        expected_edition = pub_summary["edition"]
    finally:
        b.close()

    ui.copy_assets(site / "assets")
    (site / "index.html").write_text(BROWSER_E2E_PAGE, encoding="utf-8")

    class Static(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

    with _serve(functools.partial(Static, directory=str(site))) as origin:  # type: ignore[arg-type]
        env = {
            **os.environ,
            "PLAYWRIGHT": str(PLAYWRIGHT),
            "CHROME": str(CHROME),
            "URL": origin + "/index.html",
        }
        proc = subprocess.run(
            [NODE, "-e", BROWSER_E2E_RUNNER],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["errors"] == [], payload["errors"]
    _assert_e2e_results(payload["phase1"], payload["phase2"], expected_edition)


V2_EDITS_E2E_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"></head>
<body>
<script type="module">
import { connect, encodePatchUrl, decodePatchUrl, PATCH_FORMAT } from "./assets/laceleaf-client.js";

const captureErr = async (fn) => {
  try { await fn(); return null; }
  catch (e) { return { code: e.code ?? null, message: String(e.message || e) }; }
};

window.__runEditsPhase1 = async () => {
  const ro = await connect("./pub/");
  const roSaveErr = await captureErr(() => ro.save("people", [{ id: 1, name: "Blocked" }]));

  const client = await connect("./pub/", { localDrafts: true, reviewer: "alice" });
  await client.clearDrafts();

  // Policy & keyless checks on existing relations
  const derivedErr = await captureErr(() => client.save("items", [{ unit_ref: "x" }]));
  const viewErr = await captureErr(() => client.save("labeled_items", [{ page: 1 }]));
  const keylessErr = await captureErr(() => client.save("keyless", [{ id: 1, note: "bad" }], { key: "id" }));

  // Snapshot base state through dependent views before editing
  const basePeople = await client.query('SELECT id, name, role, unit_ref FROM "people" ORDER BY id');
  const baseLabeled = await client.query('SELECT page, person_name, role FROM "labeled_items" ORDER BY page');
  const baseSummary = await client.query('SELECT page, person_name, role FROM "labeled_summary" ORDER BY page');

  // Perform local table edits: partial update id=1, delete id=2, insert id=3, insert+delete id=99 (no-op)
  const s1 = await client.save("people", [{ id: 1, name: "Alice Updated" }], { partial: true });
  const s2 = await client.save("people", [{ id: 3, name: "Carol", role: "Editor", age: 35 }]);
  const s3 = await client.save("people", [], { deleteKeys: [2] });
  await client.save("people", [{ id: 99, name: "Transient", role: "Temp", age: 20 }]);
  await client.save("people", [], { deleteKeys: [99] });

  // Failed materialization must NOT persist to draftStore, leak into exportPatch, or corrupt existing drafts
  const badColTypeErr = await captureErr(() =>
    client.save("people", [{ id: 1, age: "not-an-int" }], { partial: true }),
  );
  const badKeyTypeErr = await captureErr(() =>
    client.save("people", [{ id: "not-an-int", name: "Broken", role: "Bad", age: 1 }]),
  );

  // Immediately verify table + direct dependent view + transitive dependent view still reflect valid drafts!
  const afterPeople = await client.query('SELECT id, name, role, age FROM "people" ORDER BY id');
  const afterLabeled = await client.query('SELECT page, person_name, role FROM "labeled_items" ORDER BY page');
  const afterSummary = await client.query('SELECT page, person_name, role FROM "labeled_summary" ORDER BY page');

  // Reopen a fresh client right now (same edition) to verify rejected edits never polluted IndexedDB
  const freshClient = await connect("./pub/", { localDrafts: true, reviewer: "alice" });
  const freshPeople = await freshClient.query('SELECT id, name, role, age FROM "people" ORDER BY id');
  const freshLabeled = await freshClient.query('SELECT page, person_name, role FROM "labeled_items" ORDER BY page');

  // Review a done unit, a nothing_found unit (expected_results_sig === ""), and an item row (null)
  const statusRows = await client.query('SELECT unit_ref, state, results_sig, page FROM "items_status" ORDER BY page');
  const doneUnit = statusRows.rows.find((r) => r[1] === "done");
  const emptyUnit = statusRows.rows.find((r) => r[1] === "nothing_found");
  const itemRowRef = (await client.query('SELECT unit_ref FROM "items" ORDER BY page LIMIT 1')).rows[0][0];

  const revDone = await client.review("items", doneUnit[0], "correct", { note: "good extraction" });
  const revEmpty = await client.review("items", emptyUnit[0], "correct", { note: "confirmed empty" });
  const revItem = await client.review("items", itemRowRef, "uncertain", { aspect: "vendor", note: "check spelling" });

  const exported = await client.exportPatch();
  const roundTripped = await decodePatchUrl(await encodePatchUrl(exported));

  return {
    editionId: client.editionId,
    roSaveErr,
    derivedErr,
    viewErr,
    keylessErr,
    badColTypeErr,
    badKeyTypeErr,
    basePeople: basePeople.rows,
    baseLabeled: baseLabeled.rows,
    baseSummary: baseSummary.rows,
    s1: { local: s1.local, inserted: s1.inserted, updated: s1.updated, deleted: s1.deleted },
    s2: { local: s2.local, inserted: s2.inserted, updated: s2.updated, deleted: s2.deleted },
    s3: { local: s3.local, inserted: s3.inserted, updated: s3.updated, deleted: s3.deleted },
    afterPeople: afterPeople.rows,
    afterLabeled: afterLabeled.rows,
    afterSummary: afterSummary.rows,
    freshPeople: freshPeople.rows,
    freshLabeled: freshLabeled.rows,
    doneUnit,
    emptyUnit,
    itemRowRef,
    revDoneSig: revDone.entry.expected_results_sig,
    revEmptySig: revEmpty.entry.expected_results_sig,
    revItemSig: revItem.entry.expected_results_sig,
    exported,
    roundTripMatches: JSON.stringify(roundTripped) === JSON.stringify(exported),
  };
};

window.__runEditsPhase2Reload = async () => {
  const client = await connect("./pub/", { localDrafts: true, reviewer: "alice" });
  // Query dependent view BEFORE any new save/review to prove open() materializes persisted edits + re-wires views
  const reloadedLabeled = await client.query('SELECT page, person_name, role FROM "labeled_items" ORDER BY page');
  const reloadedPeople = await client.query('SELECT id, name, role FROM "people" ORDER BY id');
  return {
    editionId: client.editionId,
    reloadedLabeled: reloadedLabeled.rows,
    reloadedPeople: reloadedPeople.rows,
  };
};

window.__runEditsPhase3RepublishAndClear = async () => {
  const client = await connect("./pub/", { localDrafts: true, reviewer: "alice" });
  const prior = await client.priorEditionDrafts();
  const ed2BasePeople = await client.query('SELECT id, name, role FROM "people" ORDER BY id');
  const ed2BaseLabeled = await client.query('SELECT page, person_name, role FROM "labeled_items" ORDER BY page');

  // Edit on edition 2, create new tables named "people__rows" and "people__touched" (regression: no backing collision),
  // verify re-wired views stay intact, then clearDrafts() and verify full restoration!
  await client.save("people", [{ id: 1, name: "Alice Ed2 Draft" }], { partial: true });
  await client.save("people__rows", [{ id: 9, note: "sidecar-rows" }], { key: "id" });
  await client.save("people__touched", [{ id: 10, note: "sidecar-touched" }], { key: "id" });
  const ed2EditedPeopleAfterCollision = await client.query('SELECT id, name, role FROM "people" ORDER BY id');
  const ed2SidecarRows = await client.query('SELECT id, note FROM "people__rows" ORDER BY id');
  const ed2SidecarTouched = await client.query('SELECT id, note FROM "people__touched" ORDER BY id');
  const ed2EditedLabeled = await client.query('SELECT page, person_name, role FROM "labeled_items" ORDER BY page');
  const ed2EditedSummary = await client.query('SELECT page, person_name, role FROM "labeled_summary" ORDER BY page');

  await client.clearDrafts();
  const ed2RestoredPeople = await client.query('SELECT id, name, role FROM "people" ORDER BY id');
  const ed2RestoredLabeled = await client.query('SELECT page, person_name, role FROM "labeled_items" ORDER BY page');
  const ed2RestoredSummary = await client.query('SELECT page, person_name, role FROM "labeled_summary" ORDER BY page');

  return {
    editionId: client.editionId,
    prior,
    ed2BasePeople: ed2BasePeople.rows,
    ed2BaseLabeled: ed2BaseLabeled.rows,
    ed2EditedPeopleAfterCollision: ed2EditedPeopleAfterCollision.rows,
    ed2SidecarRows: ed2SidecarRows.rows,
    ed2SidecarTouched: ed2SidecarTouched.rows,
    ed2EditedLabeled: ed2EditedLabeled.rows,
    ed2EditedSummary: ed2EditedSummary.rows,
    ed2RestoredPeople: ed2RestoredPeople.rows,
    ed2RestoredLabeled: ed2RestoredLabeled.rows,
    ed2RestoredSummary: ed2RestoredSummary.rows,
  };
};

window.__ready = true;
</script>
</body></html>
"""

V2_EDITS_E2E_RUNNER = r"""
const { chromium } = require(process.env.PLAYWRIGHT);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (e) => { errors.push(String(e)); console.error("PAGEERROR:", e); });
    page.on("console", (msg) => { if (msg.type() === "error") console.error("CONSOLE:", msg.text()); });

    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
    const phase1 = await page.evaluate(() => window.__runEditsPhase1());

    // Reload same edition to prove IndexedDB edits + dependent views survive reload
    await page.goto("about:blank");
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
    const phase2 = await page.evaluate(() => window.__runEditsPhase2Reload());

    // Trigger Python server to republish a new edition at the exact same /pub/ URL
    const repRes = await page.evaluate(async () => {
      const r = await fetch("/__republish", { method: "POST" });
      return r.json();
    });

    await page.goto("about:blank");
    await page.goto(process.env.URL);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 30000 });
    const phase3 = await page.evaluate(() => window.__runEditsPhase3RepublishAndClear());

    console.log(JSON.stringify({ phase1, phase2, repRes, phase3, errors }));
  } finally {
    await browser.close();
  }
})().catch((err) => { console.error(err); process.exit(1); });
"""


def _assert_edits_e2e_results(p1: dict, p2: dict, p3: dict, ed1: str, ed2: str) -> None:
    assert ed2 != ed1
    assert p1["editionId"] == ed1
    assert p1["roSaveErr"]["code"] == "read_only"
    assert p1["derivedErr"]["code"] == "policy_violation"
    assert p1["viewErr"]["code"] == "policy_violation"
    assert p1["keylessErr"]["code"] == "invalid_argument"
    assert p1["badColTypeErr"] is not None and p1["badColTypeErr"]["message"]
    assert p1["badKeyTypeErr"] is not None and p1["badKeyTypeErr"]["message"]

    assert p1["baseLabeled"] == [[1, "Alice", "Reporter"], [2, "Bob", "Analyst"]]
    assert p1["baseSummary"] == [[1, "Alice", "Reporter"], [2, "Bob", "Analyst"]]
    assert p1["s1"] == {"local": True, "inserted": 0, "updated": 1, "deleted": 0}
    assert p1["s2"] == {"local": True, "inserted": 1, "updated": 0, "deleted": 0}
    assert p1["s3"] == {"local": True, "inserted": 0, "updated": 0, "deleted": 1}

    assert p1["afterPeople"] == [[1, "Alice Updated", "Reporter", 31], [3, "Carol", "Editor", 35]]
    assert p1["afterLabeled"] == [[1, "Alice Updated", "Reporter"], [2, None, None]]
    assert p1["afterSummary"] == [[1, "Alice Updated", "Reporter"], [2, None, None]]
    assert p1["freshPeople"] == p1["afterPeople"]
    assert p1["freshLabeled"] == p1["afterLabeled"]

    assert p1["doneUnit"][2] and p1["revDoneSig"] == p1["doneUnit"][2]
    assert p1["revEmptySig"] == ""
    assert p1["revItemSig"] is None

    exported = p1["exported"]
    assert exported["format"] == "laceleaf-patch@2" and exported["base_edition"] == ed1
    assert p1["roundTripMatches"] is True

    base_ref_by_id = {row[0]: row[3] for row in p1["basePeople"]}
    assert [e["partial"] for e in exported["edits"]] == [False, True]
    assert exported["edits"][0]["table"] == "people"
    assert exported["edits"][0]["rows"] == [{"id": 3, "name": "Carol", "role": "Editor", "age": 35}]
    assert exported["edits"][0]["delete_keys"] == [2]
    assert exported["edits"][0]["expected_unit_refs"] == [[3, None], [2, base_ref_by_id[2]]]
    assert exported["edits"][1]["table"] == "people"
    assert exported["edits"][1]["rows"] == [{"id": 1, "name": "Alice Updated"}]
    assert exported["edits"][1]["delete_keys"] == []
    assert exported["edits"][1]["expected_unit_refs"] == [[1, base_ref_by_id[1]]]
    assert [r["expected_results_sig"] for r in exported["reviews"]] == [p1["doneUnit"][2], "", None]

    assert p2["editionId"] == ed1
    assert p2["reloadedPeople"] == [[1, "Alice Updated", "Reporter"], [3, "Carol", "Editor"]]
    assert p2["reloadedLabeled"] == [[1, "Alice Updated", "Reporter"], [2, None, None]]
    _assert_edits_e2e_phase3(p3, ed1, ed2)


def _assert_edits_e2e_phase3(p3: dict, ed1: str, ed2: str) -> None:
    assert p3["editionId"] == ed2
    assert len(p3["prior"]) == 1 and p3["prior"][0]["editionId"] == ed1
    assert len(p3["prior"][0]["edits"]) == 2 and len(p3["prior"][0]["reviews"]) == 3
    assert p3["ed2BasePeople"] == [[1, "Alice", "Reporter"], [2, "Bob", "Analyst"], [4, "Dave", "Desk"]]
    assert p3["ed2BaseLabeled"] == [[1, "Alice", "Reporter"], [2, "Bob", "Analyst"]]
    assert p3["ed2EditedPeopleAfterCollision"] == [[1, "Alice Ed2 Draft", "Reporter"], [2, "Bob", "Analyst"], [4, "Dave", "Desk"]]
    assert p3["ed2SidecarRows"] == [[9, "sidecar-rows"]]
    assert p3["ed2SidecarTouched"] == [[10, "sidecar-touched"]]
    assert p3["ed2EditedLabeled"] == [[1, "Alice Ed2 Draft", "Reporter"], [2, "Bob", "Analyst"]]
    assert p3["ed2EditedSummary"] == [[1, "Alice Ed2 Draft", "Reporter"], [2, "Bob", "Analyst"]]
    assert p3["ed2RestoredPeople"] == p3["ed2BasePeople"]
    assert p3["ed2RestoredLabeled"] == p3["ed2BaseLabeled"]
    assert p3["ed2RestoredSummary"] == p3["ed2BaseLabeled"]


@needs_browser
def test_published_client_table_edits_views_and_republish_e2e(tmp_path: Path) -> None:
    if not _cdn_reachable():
        pytest.skip(f"DuckDB-WASM CDN unreachable: {DUCKDB_CDN}")

    pdf = make_pdf(
        tmp_path / "memo.pdf",
        [
            "Page 1: Flock Safety camera agreement.",
            "Page 2: Axon Enterprise body camera renewal.",
            "Page 3: Blank cover sheet with no company mentioned.",
        ],
    )
    site = tmp_path / "site"
    b = laceleaf.open(tmp_path / "bucket", create=True)
    b.add_table(
        "people",
        [
            {"id": 1, "name": "Alice", "role": "Reporter", "age": 31},
            {"id": 2, "name": "Bob", "role": "Analyst", "age": 42},
        ],
        key="id",
    )
    b.add_table("keyless", [{"id": 1, "note": "a"}])
    b.add_files("docs", [pdf], root=tmp_path)
    b.run(find_vendor, over=b.pages("docs"), into="items")
    b.save_view(
        "labeled_items",
        "SELECT i.page, i.vendor, p.name AS person_name, p.role FROM items i LEFT JOIN people p ON p.id = i.page",
    )
    b.save_view(
        "labeled_summary",
        "SELECT page, person_name, role FROM labeled_items",
    )
    ed1 = b.publish((site / "pub").as_uri())["edition"]
    ed2_box: list[str] = []

    ui.copy_assets(site / "assets")
    (site / "index.html").write_text(V2_EDITS_E2E_PAGE, encoding="utf-8")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            if self.path == "/__republish":
                b.add_table("people", [{"id": 4, "name": "Dave", "role": "Desk", "age": 50}], key="id")
                ed2 = b.publish((site / "pub").as_uri())["edition"]
                ed2_box.append(ed2)
                body = json.dumps({"edition": ed2}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

    try:
        with _serve(functools.partial(Handler, directory=str(site))) as origin:  # type: ignore[arg-type]
            env = {
                **os.environ,
                "PLAYWRIGHT": str(PLAYWRIGHT),
                "CHROME": str(CHROME),
                "URL": origin + "/index.html",
            }
            proc = subprocess.run(
                [NODE, "-e", V2_EDITS_E2E_RUNNER],
                capture_output=True,
                text=True,
                env=env,
                timeout=180,
                check=False,
            )
            assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        b.close()

    assert payload["errors"] == [], payload["errors"]
    _assert_edits_e2e_results(payload["phase1"], payload["phase2"], payload["phase3"], ed1, ed2_box[0])
