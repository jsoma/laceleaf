"""Node 22 and headless Chromium tests for Slice 4 client-side `laceleaf-patch@1` local drafts."""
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

import pytest
from conftest import make_pdf

import laceleaf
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


@laceleaf.tool(columns={"vendor": "cite"})
def find_vendor(page):
    text = page.text()
    if "Flock" in text:
        return {"vendor": page.cite("Flock Safety")}
    if "Axon" in text:
        return {"vendor": page.cite("Axon Enterprise")}
    if "Motorola" in text:
        return {"vendor": page.cite("Motorola Solutions")}
    return None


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
def test_normalize_patch_validation() -> None:
    script = r"""
    const mod = await import(process.env.PATCH_MOD);
    const clientMod = await import(process.env.CLIENT_MOD);
    const { PATCH_FORMAT, REVIEW_VERDICTS, normalizePatch } = mod;

    const normalized = normalizePatch({
      format: PATCH_FORMAT,
      base_edition: "ed-123",
      reviewer: "alice",
      created_at: "2026-05-01T12:00:00.000Z",
      edits: [{ table: "items", key: 1, patch: { name: "fixed" } }],
      reviews: [
        { layer: "extracted", target: "extracted:1.0", verdict: "correct" },
        {
          layer: "extracted",
          target: "extracted:2.0",
          verdict: "incorrect",
          aspect: "vendor",
          note: "OCR typo",
          reviewer: "bob",
          sample: "s1",
          reviewed_at: "2026-05-01T12:05:00.000Z",
        },
      ],
    });

    const minimal = normalizePatch({ format: PATCH_FORMAT });

    const captureErr = (fn) => {
      try { fn(); return null; } catch (e) { return String(e.message || e); }
    };

    const errors = {
      nonObject: captureErr(() => normalizePatch("bad")),
      badFormat: captureErr(() => normalizePatch({ format: "laceleaf-patch@99", reviews: [] })),
      badVerdict: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "found:1.0", verdict: "maybe" }],
      })),
      oldVerdictOk: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "found:1.0", verdict: "ok" }],
      })),
      oldVerdictWrong: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "found:1.0", verdict: "wrong" }],
      })),
      oldVerdictUnsure: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "found:1.0", verdict: "unsure" }],
      })),
      oldVerdictRetracted: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "found:1.0", verdict: "retracted" }],
      })),
      missingLayer: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "  ", target: "found:1.0", verdict: "correct" }],
      })),
      missingTarget: captureErr(() => normalizePatch({
        format: PATCH_FORMAT,
        reviews: [{ layer: "found", target: "", verdict: "correct" }],
      })),
      badReviewsType: captureErr(() => normalizePatch({ format: PATCH_FORMAT, reviews: {} })),
    };

    console.log(JSON.stringify({
      format: PATCH_FORMAT,
      verdicts: REVIEW_VERDICTS,
      reexported: clientMod.PATCH_FORMAT === PATCH_FORMAT && typeof clientMod.normalizePatch === "function",
      normalized,
      minimal,
      errors,
    }));
    """
    res = _run_node(script)
    assert res["format"] == "laceleaf-patch@1"
    assert res["verdicts"] == ["correct", "incorrect", "uncertain", "cleared"]
    assert res["reexported"] is True

    norm = res["normalized"]
    assert norm["base_edition"] == "ed-123"
    assert norm["reviewer"] == "alice"
    assert norm["edits"] == [{"table": "items", "key": 1, "patch": {"name": "fixed"}}]
    assert norm["reviews"][0] == {
        "layer": "extracted",
        "target": "extracted:1.0",
        "verdict": "correct",
        "aspect": "",
        "note": "",
        "reviewer": "alice",
        "sample": None,
        "reviewed_at": "2026-05-01T12:00:00.000Z",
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
    }

    assert res["minimal"]["base_edition"] is None
    assert res["minimal"]["reviewer"] == ""
    assert res["minimal"]["reviews"] == []

    for key, msg in res["errors"].items():
        assert msg is not None and len(msg) > 0, f"expected error for {key}"
    for key in ("badVerdict", "oldVerdictOk", "oldVerdictWrong", "oldVerdictUnsure", "oldVerdictRetracted"):
        assert "verdict" in res["errors"][key].lower()
    assert "format" in res["errors"]["badFormat"].lower()
    assert "target" in res["errors"]["missingTarget"].lower()


@needs_node
def test_encode_decode_patch_url_and_payload_size() -> None:
    script = r"""
    const { PATCH_FORMAT, encodePatchUrl, decodePatchUrl, readPatchFromFile } = await import(process.env.PATCH_MOD);

    const unicodePatch = {
      format: PATCH_FORMAT,
      base_edition: "abc123",
      reviewer: "alice",
      created_at: "2026-05-01T12:00:00.000Z",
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
      reviews: Array.from({ length: 50 }, (_, i) => ({
        layer: "extracted",
        target: `extracted:${i + 1}.0`,
        verdict: i % 5 === 0 ? "incorrect" : "correct",
        aspect: i % 2 === 0 ? "vendor" : "",
        note: i % 5 === 0 ? `Mismatch on page ${i + 1}` : "",
        reviewer: "alice",
        sample: null,
        reviewed_at: `2026-05-01T12:${String(i).padStart(2, "0")}:00.000Z`,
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
        // Initially incorrect, then updated to correct -> latest verdict wins ("correct")
        { layer: "found", target: "found:1.0", verdict: "incorrect", aspect: "vendor", note: "first look" },
        { layer: "found", target: "found:1.0", verdict: "correct", aspect: "vendor", note: "double checked" },
        // Disagreement with Bob
        { layer: "found", target: "found:2.0", verdict: "incorrect", aspect: "" },
        // Only Alice
        { layer: "found", target: "found:3.0", verdict: "uncertain", aspect: "amount" },
        // Cleared by Alice (should disappear from active verdicts)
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


@needs_node
def test_published_client_local_drafts_in_node(tmp_path: Path) -> None:
    pub = tmp_path / "pub"
    (pub / "manifests").mkdir(parents=True)
    edition_id = "deadbeef" * 8
    (pub / "latest").write_text(json.dumps({"version": 1, "manifest": edition_id}), encoding="utf-8")
    (pub / "manifests" / f"{edition_id}.json").write_text(
        json.dumps({"version": 1, "relations": {}, "read": {}, "web": {}}),
        encoding="utf-8",
    )

    class Static(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

    script = r"""
    const { connect, encodePatchUrl, PATCH_FORMAT } = await import(process.env.CLIENT_MOD);

    // 1. Default published client (localDrafts falsy) must remain read-only and keep edition === manifest
    const roClient = await connect(process.env.PUB_URL);
    let roErr = null;
    try {
      await roClient.review("found", "found:1.0", "correct");
    } catch (e) {
      roErr = { code: e.code ?? null, message: String(e.message || e) };
    }

    // 2. Published client with localDrafts: true and in-memory storage
    const client = await connect(process.env.PUB_URL, {
      localDrafts: true,
      reviewer: "alice",
      storage: "memory",
    });

    const watchEvents = [];
    const stopWatch = client.watch((rev) => watchEvents.push(rev));

    // Update verdict on found:1.0 (incorrect -> correct) to verify exportPatch collapses to 1 latest entry
    const r0 = await client.review("found", "found:1.0", "incorrect", { aspect: "vendor", note: "initial" });
    const r1 = await client.review("found", "found:1.0", "correct", { aspect: "vendor", note: "exact match" });
    const r2 = await client.review("found", "found:2.0", "incorrect", { note: "wrong company" });
    // Clear found:9.0 (correct -> cleared) to verify exportPatch preserves the single cleared entry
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

    await client.clearDrafts();
    const afterClear = await client.draftReviews();
    stopWatch();

    console.log(JSON.stringify({
      roLocalDrafts: roClient.localDrafts,
      roEditionIsManifest: roClient.edition === roClient.manifest && typeof roClient.edition === "object",
      roEditionId: roClient.editionId,
      roErr,
      kind: client.kind,
      localDrafts: client.localDrafts,
      editionIsManifest: client.edition === client.manifest && typeof client.edition === "object",
      editionId: client.editionId,
      r0,
      r1,
      r2,
      draftLogCount: drafts.length,
      exported,
      downloadedFilename: downloaded.filename,
      downloadedMatchesExport: JSON.parse(downloaded.json).reviews.length === 3,
      shareUrl,
      loadedSummary: loadedPeer.comparison.summary,
      directSummary: directCmp.summary,
      watchCount: watchEvents.length,
      afterClearCount: afterClear.length,
    }));
    """

    with _serve(functools.partial(Static, directory=str(pub))) as origin:  # type: ignore[arg-type]
        res = _run_node(script, {"PUB_URL": origin + "/"})

    assert res["roLocalDrafts"] is False
    assert res["roEditionIsManifest"] is True
    assert res["roEditionId"] == edition_id
    assert res["roErr"]["code"] == "read_only"
    assert "read-only" in res["roErr"]["message"]

    assert res["kind"] == "published"
    assert res["localDrafts"] is True
    assert res["editionIsManifest"] is True
    assert res["editionId"] == edition_id
    assert res["r0"]["local"] is True and res["r0"]["review_id"] == 1
    assert res["r1"]["local"] is True and res["r1"]["review_id"] == 2
    assert res["r2"]["local"] is True and res["r2"]["review_id"] == 3
    assert res["draftLogCount"] == 5
    assert res["exported"]["format"] == "laceleaf-patch@1"
    assert res["exported"]["base_edition"] == edition_id
    assert res["exported"]["reviewer"] == "alice"
    # Collapsed from 5 append-log entries to 3: found:1.0 (correct), found:2.0 (incorrect), found:9.0 (cleared)
    assert [(r["target"], r["verdict"], r["note"]) for r in res["exported"]["reviews"]] == [
        ("found:1.0", "correct", "exact match"),
        ("found:2.0", "incorrect", "wrong company"),
        ("found:9.0", "cleared", "withdrawn"),
    ]
    assert res["downloadedFilename"] == "alice.json"
    assert res["downloadedMatchesExport"] is True
    assert res["shareUrl"].startswith("https://example.org/app/#patch=")
    assert res["loadedSummary"] == {"agree": 1, "disagree": 1, "only_mine": 0, "only_theirs": 1, "total": 3}
    assert res["directSummary"] == res["loadedSummary"]
    assert res["watchCount"] == 7  # 5 reviews + 1 loadPeerPatch + 1 clearDrafts
    assert res["afterClearCount"] == 0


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
  // First mark incorrect then update to correct to verify draft_reviews collapses to 1 row
  await client.review("found", refs[0], "incorrect", { aspect: "vendor", note: "initial mistake" });
  const r1 = await client.review("found", refs[0], "correct", { aspect: "vendor", note: trickyNote });
  const r2 = await client.review("found", refs[1], "incorrect", { aspect: "vendor", note: "wrong vendor" });
  const drafts = await client.draftReviews();
  const sqlDrafts = await client.query(
    'SELECT layer, target, verdict, aspect, note, reviewer FROM "draft_reviews" ORDER BY target',
  );

  // Build Bob's peer patch (1 agree, 1 disagree, 1 Bob-only, including NUL + SQLi note) and encode as #patch=...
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

  // Query draft_reviews BEFORE any new mutations to prove lazy registration inside open() loads IndexedDB drafts!
  const sqlPersisted = await client.query(
    'SELECT target, verdict, reviewer, note FROM "draft_reviews" ORDER BY target',
  );

  // Load Bob's peer patch straight from location.hash (#patch=...) without explicit name (defaults to patch.reviewer)
  const loaded = await client.loadPeerPatch(location.hash);
  const cmp = await client.compareWith(location.hash);

  // Join published "found" layer with both "draft_reviews" and "peer_reviews" in real DuckDB-WASM!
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

  // Loading a second peer without explicit name must keep both Bob and Carol in peer_reviews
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

    // Reload the page with Bob's #patch=... hash in the URL to verify IndexedDB persistence + hash loading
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
    # draft_reviews collapses the updated refs[0] review to 1 row and preserves NUL + quotes + SQLi text verbatim
    assert p1["sqlDrafts"]["rows"] == [
        ["found", p1["refs"][0], "correct", "vendor", p1["trickyNote"], "alice"],
        ["found", p1["refs"][1], "incorrect", "vendor", "wrong vendor", "alice"],
    ]
    assert p1["bobHash"].startswith("#patch=")

    # Phase 2: full reload proved IndexedDB persisted drafts and DuckDB-WASM registered draft_reviews + peer_reviews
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
    assert p2["exportedFormat"] == "laceleaf-patch@1"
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
