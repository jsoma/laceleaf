"""Tests for `/laceleaf/page-text/<unit_ref>` and selectable text layer in `<laceleaf-page-viewer>`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from conftest import make_pdf, pdf_bytes, scan_pdf
from PIL import Image
from ui_browser import ASSETS, needs_browser, needs_node, page_html, run_browser, run_node, serve

import laceleaf
import laceleaf_tools
from laceleaf.ui import dispatch, page_text_url, page_url


def _hdrs(resp: Any) -> dict[str, str]:
    return {k.lower(): v for k, v in resp.headers}


def _make_multiline_pdf(path: Path, page_lines: list[list[str]]) -> Path:
    contents: list[bytes] = []
    for lines in page_lines:
        ops: list[str] = []
        y = 700
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /F1 14 Tf 72 {y} Td ({escaped}) Tj ET")
            y -= 28
        contents.append("\n".join(ops).encode("latin-1"))
    path.write_bytes(pdf_bytes(contents))
    return path


def test_page_text_url_builder() -> None:
    assert page_text_url("files:1.0", page=2) == "/laceleaf/page-text/files%3A1.0?page=2"
    assert page_text_url({"unit_ref": "files:1.0", "page": 3}, prefix="/custom/") == (
        "/custom/page-text/files%3A1.0?page=3"
    )
    assert page_text_url("files:2.0", prefix="/") == "/page-text/files%3A2.0"

    with pytest.raises(laceleaf.LaceleafError):
        page_text_url("", page=1)
    with pytest.raises(laceleaf.LaceleafError):
        page_text_url("files:1.0", page=0)


def test_page_text_embedded_pdf_raw_fallback_and_read_pages(tmp_path: Path, b: laceleaf.Bucket) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pdf = _make_multiline_pdf(
        src / "agenda.pdf",
        [
            ["Contract award summary", "Harbor dredge project"],
            ["Vendor Clark Dietz approved", "Total amount 128400"],
        ],
    )
    b.add_files("files", [pdf], root=src, copy=True)
    (pdf_ref,) = [r["unit_ref"] for r in b["files"].rows()]

    # Before read_pages: the words come straight from the PDF.
    resp = dispatch(b, "GET", f"/laceleaf/page-text/{quote(pdf_ref, safe='')}", "page=2")
    assert resp is not None and resp.status == 200
    h = _hdrs(resp)
    assert h["cache-control"] == "no-store"
    assert h["content-type"] == "application/json; charset=utf-8"
    body = json.loads(resp.to_bytes())
    assert body["source"] == "embedded"
    assert body["rotation"] == 0
    texts = [w["text"] for w in body["words"]]
    assert "Clark" in texts and "Dietz" in texts and "128400" in texts
    for w in body["words"]:
        assert 0.0 <= w["x0"] < w["x1"] <= 1.0
        assert 0.0 <= w["y0"] < w["y1"] <= 1.0

    # HEAD returns matching headers and empty body.
    head = dispatch(b, "HEAD", f"/laceleaf/page-text/{quote(pdf_ref, safe='')}", "page=2")
    assert head is not None and head.status == 200
    assert head.to_bytes() == b""
    assert _hdrs(head)["content-length"] == h["content-length"]
    assert _hdrs(head)["cache-control"] == "no-store"

    # After read_pages: serves stored page_text_embedded words; derived unit_ref works without ?page=.
    laceleaf_tools.read_pages(b, "files", ocr=None)
    hit = b["page_text"].filter("page = 2").rows()[0]
    derived_ref = hit["unit_ref"]
    r_derived = dispatch(b, "GET", f"/laceleaf/page-text/{quote(derived_ref, safe='')}")
    assert r_derived is not None and r_derived.status == 200
    body2 = json.loads(r_derived.to_bytes())
    assert body2["source"] == "embedded"
    assert body2["rotation"] == 0
    assert [w["text"] for w in body2["words"]] == texts

    # Mismatched ?page= on a derived page ref -> 400.
    bad_page = dispatch(b, "GET", f"/laceleaf/page-text/{quote(derived_ref, safe='')}", "page=1")
    assert bad_page is not None and bad_page.status == 400
    assert json.loads(bad_page.to_bytes())["error"]["code"] == "invalid_argument"


def test_page_text_ocr_words_lines_fallback_and_images(tmp_path: Path, b: laceleaf.Bucket) -> None:
    src = tmp_path / "src"
    src.mkdir()
    scanned = scan_pdf(src / "scan.pdf", 2)
    img = src / "photo.png"
    Image.new("RGB", (200, 120), color=(240, 240, 240)).save(img)
    b.add_files("files", [scanned, img], root=src, copy=True)
    rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}
    scan_ref = rows["scan.pdf"]
    img_ref = rows["photo.png"]

    # Before OCR: blank/scanned PDF and plain image both return source="none", words=[] (never 500).
    for path, query in (
        (f"/laceleaf/page-text/{quote(scan_ref, safe='')}", "page=1"),
        (f"/laceleaf/page-text/{quote(img_ref, safe='')}", ""),
    ):
        resp = dispatch(b, "GET", path, query)
        assert resp is not None and resp.status == 200
        assert _hdrs(resp)["cache-control"] == "no-store"
        assert json.loads(resp.to_bytes()) == {"words": [], "source": "none", "rotation": 0}

    # Register a fake OCR engine returning word boxes on page 1, line-only boxes on page 2, and words on image.
    eng_words = "test_spike3_ocr_words"
    eng_lines = "test_spike3_ocr_lines"

    def _fake_words(_image: Image.Image) -> list[dict[str, Any]]:
        return [
            {
                "text": "Scanned Alpha Beta",
                "x0": 0.1,
                "y0": 0.1,
                "x1": 0.7,
                "y1": 0.16,
                "words": [
                    {"text": "Scanned", "x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.16},
                    {"text": "Alpha", "x0": 0.34, "y0": 0.1, "x1": 0.5, "y1": 0.16},
                    {"text": "Beta", "x0": 0.54, "y0": 0.1, "x1": 0.7, "y1": 0.16},
                ],
            },
            {
                "text": "Second Line",
                "x0": 0.1,
                "y0": 0.22,
                "x1": 0.5,
                "y1": 0.28,
                "words": [
                    {"text": "Second", "x0": 0.1, "y0": 0.22, "x1": 0.3, "y1": 0.28},
                    {"text": "Line", "x0": 0.34, "y0": 0.22, "x1": 0.5, "y1": 0.28},
                ],
            },
        ]

    def _fake_lines_only(_image: Image.Image) -> list[dict[str, Any]]:
        return [{"text": "Fallback line only", "x0": 0.1, "y0": 0.3, "x1": 0.8, "y1": 0.38}]

    laceleaf_tools.register_ocr_engine(eng_words, _fake_words, version="1")
    laceleaf_tools.register_ocr_engine(eng_lines, _fake_lines_only, version="1")
    try:
        laceleaf_tools.read_pages(b, "files", ocr=eng_words)

        # Newly run OCR appears immediately on the next GET (Cache-Control: no-store).
        r1 = dispatch(b, "GET", f"/laceleaf/page-text/{quote(scan_ref, safe='')}", "page=1")
        assert r1 is not None and r1.status == 200
        d1 = json.loads(r1.to_bytes())
        assert d1["source"] == "ocr"
        assert d1["rotation"] == 0
        assert [w["text"] for w in d1["words"]] == ["Scanned", "Alpha", "Beta", "Second", "Line"]

        # Standalone image OCR is served from page_text_images_ocr.
        r_img = dispatch(b, "GET", f"/laceleaf/page-text/{quote(img_ref, safe='')}")
        assert r_img is not None and r_img.status == 200
        d_img = json.loads(r_img.to_bytes())
        assert d_img["source"] == "ocr"
        assert [w["text"] for w in d_img["words"]] == ["Scanned", "Alpha", "Beta", "Second", "Line"]

        # Line-only OCR engine (empty `words`, non-empty `lines`) falls back to `lines`.
        b.run(
            laceleaf_tools.ocr_pages(engine=eng_lines, force=True),
            over=b.pages("files").filter("page = 2"),
            into="lines_only_ocr",
        )
        line_ref = b["lines_only_ocr"].rows()[0]["unit_ref"]
        r_lines = dispatch(b, "GET", f"/laceleaf/page-text/{quote(line_ref, safe='')}")
        assert r_lines is not None and r_lines.status == 200
        d_lines = json.loads(r_lines.to_bytes())
        assert d_lines["source"] == "ocr"
        assert [w["text"] for w in d_lines["words"]] == ["Fallback line only"]
    finally:
        laceleaf_tools.unregister_ocr_engine(eng_words)
        laceleaf_tools.unregister_ocr_engine(eng_lines)


def test_page_text_hybrid_embedded_plus_ocr_and_rotation(tmp_path: Path, b: laceleaf.Bucket) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pdf = _make_multiline_pdf(src / "hybrid.pdf", [["Native header text"]])
    b.add_files("files", [pdf], root=src, copy=True)
    (pdf_ref,) = [r["unit_ref"] for r in b["files"].rows()]
    page_unit = f"{pdf_ref.rpartition('.')[0]}p1.{pdf_ref.rpartition('.')[2]}"

    # Simulate an embedded+ocr:* row with rotation=90 in a keyed OCR table.
    from laceleaf_tools.pdfs.ocr import LINES_COLUMN_TYPE

    b.add_table(
        "page_text_ocr",
        [
            {
                "id": 1,
                "input_unit_ref": page_unit,
                "method": "embedded+ocr:rapidocr",
                "rotation": 90,
                "lines": [
                    {"text": "Native header text", "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.15},
                    {"text": "Image stamp", "x0": 0.2, "y0": 0.5, "x1": 0.4, "y1": 0.6},
                ],
                "words": [
                    {"text": "Image", "x0": 0.2, "y0": 0.5, "x1": 0.3, "y1": 0.6},
                    {"text": "stamp", "x0": 0.31, "y0": 0.5, "x1": 0.4, "y1": 0.6},
                ],
            }
        ],
        key="id",
        types={"lines": LINES_COLUMN_TYPE, "words": LINES_COLUMN_TYPE},
    )
    resp = dispatch(b, "GET", f"/laceleaf/page-text/{quote(pdf_ref, safe='')}", "page=1")
    assert resp is not None and resp.status == 200
    body = json.loads(resp.to_bytes())
    assert body["source"] == "ocr"
    assert body["rotation"] == 90
    words = [w["text"] for w in body["words"]]
    assert "Native" in words and "header" in words and "Image" in words and "stamp" in words


def test_page_text_before_read_pages_and_errors(
    tmp_path: Path, b: laceleaf.Bucket
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pdf = make_pdf(src / "doc.pdf", ["Fallback words here"])
    txt = src / "note.txt"
    txt.write_text("plain text", encoding="utf-8")
    img = src / "img.png"
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img)
    b.add_files("files", [pdf, txt, img], root=src, copy=True)
    rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}

    resp = dispatch(b, "GET", f"/laceleaf/page-text/{quote(rows['doc.pdf'], safe='')}", "page=1")
    assert resp is not None and resp.status == 200
    body = json.loads(resp.to_bytes())
    assert body["source"] == "embedded"
    assert [w["text"] for w in body["words"]] == ["Fallback", "words", "here"]

    # Invalid refs, missing/out-of-range page, page on image, non-page file.
    assert dispatch(b, "GET", "/laceleaf/page-text/").status == 404  # type: ignore[union-attr]
    assert dispatch(b, "GET", "/laceleaf/page-text/files%3A999", "page=1").status == 404  # type: ignore[union-attr]
    for bad_q in ("", "page=0", "page=abc", "page=99"):
        bad = dispatch(b, "GET", f"/laceleaf/page-text/{quote(rows['doc.pdf'], safe='')}", bad_q)
        assert bad is not None and bad.status == 400
        assert json.loads(bad.to_bytes())["error"]["code"] == "invalid_argument"
    assert dispatch(b, "GET", f"/laceleaf/page-text/{quote(rows['img.png'], safe='')}", "page=1").status == 400  # type: ignore[union-attr]
    assert dispatch(b, "GET", f"/laceleaf/page-text/{quote(rows['note.txt'], safe='')}", "page=1").status == 400  # type: ignore[union-attr]

    # Unlinked copy=False PDF -> 410 gone.
    linked_dir = tmp_path / "linked"
    linked_dir.mkdir()
    linked_pdf = make_pdf(linked_dir / "gone.pdf", ["Temporary"])
    b.add_files("linked", [linked_pdf], root=linked_dir, copy=False)
    linked_ref = b["linked"].rows()[0]["unit_ref"]
    linked_pdf.unlink()
    gone = dispatch(b, "GET", f"/laceleaf/page-text/{quote(linked_ref, safe='')}", "page=1")
    assert gone is not None and gone.status == 410
    assert json.loads(gone.to_bytes())["error"]["code"] == "gone"


@needs_node
def test_node_esm_text_layer_helpers_without_dom() -> None:
    viewer = (ASSETS / "laceleaf-page-viewer.js").as_uri()
    run_node(f"""
import assert from "node:assert/strict";
const v = await import({json.dumps(viewer)});
assert.equal(v.pageTextUrl("/laceleaf/page/files%3A1.0?page=2&dpi=150"), "/laceleaf/page-text/files%3A1.0?page=2");
assert.equal(v.pageTextUrl("/laceleaf/page/files%3A2.0?dpi=150"), "/laceleaf/page-text/files%3A2.0");
assert.equal(v.pageTextUrl("/custom/page/files%3A1.0?page=1&dpi=300", "/custom/"), "/custom/page-text/files%3A1.0?page=1");
assert.equal(v.pageTextUrl("/page/files%3A1.0?page=4&dpi=150", ""), "/page-text/files%3A1.0?page=4");
assert.equal(v.pageTextUrl("page.png"), null);
assert.equal(v.pageTextUrl("data:image/png;base64,AAA"), null);

const lines = v.groupWordLines([
  {{ text: "world", x0: 0.3, y0: 0.10, x1: 0.45, y1: 0.14 }},
  {{ text: "Line2", x0: 0.1, y0: 0.25, x1: 0.25, y1: 0.29 }},
  {{ text: "Hello", x0: 0.1, y0: 0.105, x1: 0.25, y1: 0.145 }},
]);
assert.deepEqual(lines.map((l) => l.words.map((w) => w.text)), [["Hello", "world"], ["Line2"]]);

const rtlLines = v.groupWordLines([
  {{ text: "العالم", x0: 0.2, y0: 0.1, x1: 0.4, y1: 0.15 }},
  {{ text: "مرحبا", x0: 0.5, y0: 0.1, x1: 0.7, y1: 0.15 }},
]);
assert.equal(rtlLines[0].rtl, true);
assert.deepEqual(rtlLines[0].words.map((w) => w.text), ["مرحبا", "العالم"]);

const rot90 = v.groupWordLines([
  {{ text: "bottom", x0: 0.8, y0: 0.5, x1: 0.85, y1: 0.7 }},
  {{ text: "top", x0: 0.8, y0: 0.1, x1: 0.85, y1: 0.3 }},
], 90);
assert.deepEqual(rot90.map((l) => l.words.map((w) => w.text)), [["top", "bottom"]]);

const el = new v.LaceleafPageViewer();
el.words = [{{ text: "Hello", x0: 0.1, y0: 0.1, x1: 0.2, y1: 0.14 }}];
assert.equal(el.words.length, 1);
el.textLayer = null;
assert.deepEqual(el.textLayer, []);
console.log("ok");
""")


@needs_browser
def test_chromium_selectable_text_layer_embedded_ocr_zoom_and_tc_page(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pdf = _make_multiline_pdf(
        src / "contract.pdf",
        [
            [
                "Contract award summary",
                "Vendor Clark Dietz approved",
                "Total amount 128400",
            ]
        ],
    )
    scanned = scan_pdf(src / "scan.pdf", 1)
    b = laceleaf.open(tmp_path / "t.bucket", create=True)
    b.add_files("files", [pdf, scanned], root=src, copy=True)
    rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}
    pdf_ref = rows["contract.pdf"]
    scan_ref = rows["scan.pdf"]

    eng = "test_spike3_chromium_ocr"

    def _fake_ocr(_image: Image.Image) -> list[dict[str, Any]]:
        return [
            {
                "text": "Scanned Invoice 402",
                "x0": 0.12,
                "y0": 0.14,
                "x1": 0.68,
                "y1": 0.20,
                "words": [
                    {"text": "Scanned", "x0": 0.12, "y0": 0.14, "x1": 0.30, "y1": 0.20},
                    {"text": "Invoice", "x0": 0.34, "y0": 0.14, "x1": 0.50, "y1": 0.20},
                    {"text": "402", "x0": 0.54, "y0": 0.14, "x1": 0.68, "y1": 0.20},
                ],
            },
            {
                "text": "Harbor Dredge Works",
                "x0": 0.12,
                "y0": 0.26,
                "x1": 0.72,
                "y1": 0.32,
                "words": [
                    {"text": "Harbor", "x0": 0.12, "y0": 0.26, "x1": 0.28, "y1": 0.32},
                    {"text": "Dredge", "x0": 0.32, "y0": 0.26, "x1": 0.50, "y1": 0.32},
                    {"text": "Works", "x0": 0.54, "y0": 0.26, "x1": 0.72, "y1": 0.32},
                ],
            },
        ]

    laceleaf_tools.register_ocr_engine(eng, _fake_ocr, version="1")
    try:
        laceleaf_tools.read_pages(b, "files", ocr=eng)
    finally:
        laceleaf_tools.unregister_ocr_engine(eng)

    cite = b.cite(pdf_ref, "Clark Dietz", page=1)
    cite_dict = cite.to_dict()
    assert cite_dict["highlights"]

    data = {
        "pdfUrl": page_url(pdf_ref, page=1, dpi=150),
        "pdfTextUrl": page_text_url(pdf_ref, page=1),
        "scanUrl": page_url(scan_ref, page=1, dpi=150),
        "scanTextUrl": page_text_url(scan_ref, page=1),
        "citeRef": cite.ref,
        "citeDict": cite_dict,
    }
    body = """
<div style="display:flex;gap:16px;align-items:flex-start">
  <div style="width:480px;overflow:auto"><laceleaf-page-viewer id="pdf-viewer" style="width:460px"></laceleaf-page-viewer></div>
  <laceleaf-page-viewer id="ocr-viewer" style="width:420px"></laceleaf-page-viewer>
</div>
<laceleaf-page-viewer id="rot-viewer" style="width:320px"></laceleaf-page-viewer>
<laceleaf-page-viewer id="no-layer-viewer" no-text-layer style="width:240px"></laceleaf-page-viewer>
<laceleaf-page-viewer id="offline-viewer" style="width:240px"></laceleaf-page-viewer>
<laceleaf-citation id="cite-thumb"></laceleaf-citation>
<script type="module">
  import "/laceleaf/ui/index.js";
  window.__selectEvents = [];
  window.__pageErrors = [];
  document.addEventListener("laceleaf-highlight-select", (e) => window.__selectEvents.push(e.detail.index));
  document.addEventListener("laceleaf-page-error", (e) => window.__pageErrors.push(e.detail.src));
  window.__ready = true;
</script>
"""
    script = r"""
main(async (page) => {
  const pageTextRequests = [];
  page.on("request", (req) => {
    const p = new URL(req.url()).pathname;
    if (p.includes("/page-text/")) pageTextRequests.push(p + new URL(req.url()).search);
  });

  async function dragWordRange(selector, firstIdx, lastIdx) {
    const rects = await page.$$eval(`${selector} .laceleaf-page-text > span:not(.laceleaf-page-sep)`, (els) =>
      els.map((e) => {
        const r = e.getBoundingClientRect();
        return { text: e.textContent, left: r.left, right: r.right, top: r.top, bottom: r.bottom };
      }),
    );
    const a = rects[firstIdx];
    const b = rects[lastIdx];
    await page.evaluate(() => window.getSelection().removeAllRanges());
    await page.mouse.move(a.left + 2, (a.top + a.bottom) / 2);
    await page.mouse.down();
    await page.mouse.move(b.right - 2, (b.top + b.bottom) / 2, { steps: 12 });
    await page.mouse.up();
    return page.evaluate(() => window.getSelection().toString());
  }

  // 1. Embedded PDF: auto-fetch /laceleaf/page-text/, verify DOM order, transparent text, drag-select across lines.
  await page.evaluate(() => {
    const v = document.querySelector("#pdf-viewer");
    v.src = DATA.pdfUrl;
    v.highlights = DATA.citeDict.highlights;
  });
  await page.waitForSelector('#pdf-viewer[data-state="loaded"]');
  await page.waitForFunction(() => document.querySelectorAll("#pdf-viewer .laceleaf-page-text > span:not(.laceleaf-page-sep)").length >= 7);

  const domInfo = await page.$eval("#pdf-viewer .laceleaf-page-frame", (frame) => {
    const children = [...frame.children].map((c) => c.className);
    const span = frame.querySelector(".laceleaf-page-text > span:not(.laceleaf-page-sep)");
    const cs = getComputedStyle(span);
    return {
      children,
      pageH: frame.style.getPropertyValue("--tpv-page-h"),
      rectH: frame.getBoundingClientRect().height,
      color: cs.color,
      dir: span.getAttribute("dir"),
      boxesPE: getComputedStyle(frame.querySelector(".laceleaf-page-boxes")).pointerEvents,
      boxPE: getComputedStyle(frame.querySelector(".laceleaf-page-box")).pointerEvents,
    };
  });
  assert.deepEqual(domInfo.children, ["laceleaf-page-image", "laceleaf-page-text", "laceleaf-page-boxes"]);
  assert.ok(Math.abs(parseFloat(domInfo.pageH) - domInfo.rectH) < 2, JSON.stringify(domInfo));
  assert.equal(domInfo.color, "rgba(0, 0, 0, 0)");
  assert.equal(domInfo.dir, "auto");
  assert.equal(domInfo.boxesPE, "none");
  assert.equal(domInfo.boxPE, "auto");

  // Drag-select from "Contract" (line 1) through "approved" (line 2).
  const pdfSelected = await dragWordRange("#pdf-viewer", 0, 6);
  assert.equal(pdfSelected, "Contract award summary\nVendor Clark Dietz approved");

  // Highlight click still works with text layer present.
  await page.click("#pdf-viewer .laceleaf-page-box[data-index='0']");
  assert.deepEqual(await page.evaluate(() => window.__selectEvents.splice(0)), [0]);

  // 2. zoom = 2 DPI reload survives without rebuilding spans or re-fetching /page-text/, and scales --tpv-page-h.
  const beforeZoom = await page.evaluate(() => {
    const v = document.querySelector("#pdf-viewer");
    const first = v.querySelector(".laceleaf-page-text > span:not(.laceleaf-page-sep)");
    first.__sentinel = 42;
    return {
      pageH: parseFloat(v.querySelector(".laceleaf-page-frame").style.getPropertyValue("--tpv-page-h")),
      fontSize: parseFloat(getComputedStyle(first).fontSize),
    };
  });
  const reqCountBeforeZoom = pageTextRequests.length;
  await page.evaluate(() => { document.querySelector("#pdf-viewer").zoom = 2; });
  await page.waitForFunction(() => {
    const v = document.querySelector("#pdf-viewer");
    return v.dataset.state === "loaded" && v.querySelector("img").src.includes("dpi=300");
  });
  await page.waitForFunction((prevH) => {
    const h = parseFloat(document.querySelector("#pdf-viewer .laceleaf-page-frame").style.getPropertyValue("--tpv-page-h"));
    return h > prevH * 1.8;
  }, beforeZoom.pageH);
  const afterZoom = await page.evaluate(() => {
    const v = document.querySelector("#pdf-viewer");
    const first = v.querySelector(".laceleaf-page-text > span:not(.laceleaf-page-sep)");
    return {
      sentinel: first.__sentinel,
      pageH: parseFloat(v.querySelector(".laceleaf-page-frame").style.getPropertyValue("--tpv-page-h")),
      fontSize: parseFloat(getComputedStyle(first).fontSize),
    };
  });
  assert.equal(afterZoom.sentinel, 42, "zoom=2 must not rebuild text-layer spans");
  assert.equal(pageTextRequests.length, reqCountBeforeZoom, "zoom=2 must not re-fetch /page-text/");
  assert.ok(Math.abs(afterZoom.pageH / beforeZoom.pageH - 2) < 0.1, JSON.stringify({ beforeZoom, afterZoom }));
  assert.ok(Math.abs(afterZoom.fontSize / beforeZoom.fontSize - 2) < 0.1, JSON.stringify({ beforeZoom, afterZoom }));

  const zoomedSelected = await dragWordRange("#pdf-viewer", 0, 6);
  assert.equal(zoomedSelected, "Contract award summary\nVendor Clark Dietz approved");

  // 3. OCR word boxes via /laceleaf/page-text/ on scanned PDF: drag-select across words and lines.
  await page.evaluate(() => { document.querySelector("#ocr-viewer").src = DATA.scanUrl; });
  await page.waitForSelector('#ocr-viewer[data-state="loaded"]');
  await page.waitForFunction(() => document.querySelectorAll("#ocr-viewer .laceleaf-page-text > span:not(.laceleaf-page-sep)").length === 6);
  const ocrSelected = await dragWordRange("#ocr-viewer", 0, 5);
  assert.equal(ocrSelected, "Scanned Invoice 402\nHarbor Dredge Works");

  // 4. Explicit words/textLayer with rotation=90 renders rotate(90deg) and selects cleanly.
  await page.evaluate(() => {
    const v = document.querySelector("#rot-viewer");
    v.src = DATA.scanUrl;
    v.textLayer = {
      rotation: 90,
      words: [
        { text: "Vertical", x0: 0.75, y0: 0.10, x1: 0.82, y1: 0.35 },
        { text: "Label", x0: 0.75, y0: 0.40, x1: 0.82, y1: 0.58 },
      ],
    };
  });
  await page.waitForSelector('#rot-viewer[data-state="loaded"]');
  const rotInfo = await page.$eval("#rot-viewer .laceleaf-page-text", (el) => {
    const spans = [...el.querySelectorAll("span:not(.laceleaf-page-sep)")];
    const r = document.createRange();
    r.selectNodeContents(el);
    const s = window.getSelection();
    s.removeAllRanges();
    s.addRange(r);
    return {
      transforms: spans.map((sp) => sp.style.transform),
      text: s.toString(),
    };
  });
  assert.ok(rotInfo.transforms.every((t) => t.startsWith("rotate(90deg)")), JSON.stringify(rotInfo));
  assert.equal(rotInfo.text, "Vertical Label");

  // 5. .tc-page inside <laceleaf-citation> and no-text-layer viewer must NOT fire /page-text/.
  const reqCountBeforeSkip = pageTextRequests.length;
  await page.evaluate(() => {
    document.querySelector("#no-layer-viewer").src = DATA.pdfUrl;
    document.querySelector("#cite-thumb").ref = DATA.citeRef;
  });
  await page.waitForSelector('#no-layer-viewer[data-state="loaded"]');
  await page.waitForSelector('#cite-thumb .tc-page[data-state="loaded"]');
  await page.waitForTimeout(200);
  assert.equal(pageTextRequests.length, reqCountBeforeSkip, `unexpected /page-text/ fetch: ${JSON.stringify(pageTextRequests.slice(reqCountBeforeSkip))}`);
  assert.equal(await page.$$eval("#cite-thumb .tc-page .laceleaf-page-text span", (els) => els.length), 0);
  assert.equal(await page.$$eval("#no-layer-viewer .laceleaf-page-text span", (els) => els.length), 0);

  // 6. Network error / 404 on /page-text/ fails silently (zero JS console.error, zero laceleaf-page-error).
  await page.route("**/laceleaf/page-text/**", (route) => route.abort());
  await page.evaluate(() => { document.querySelector("#offline-viewer").src = DATA.pdfUrl + "&retry=1"; });
  await page.waitForSelector('#offline-viewer[data-state="loaded"]');
  await page.waitForTimeout(200);
  assert.deepEqual(await page.evaluate(() => window.__pageErrors), []);
  assert.equal(await page.$$eval("#offline-viewer .laceleaf-page-text span", (els) => els.length), 0);
}, { allow: /Failed to load resource/ });
"""
    with serve(b, page_html(body, data)) as url:
        run_browser(script, url, data, tmp_path)
