"""Tests for Laceleaf's framework-agnostic UI routes, adapters, CLI asset copier, and Light DOM JS module."""
from __future__ import annotations

import asyncio
import http.client
import json
import mimetypes
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from conftest import make_pdf, make_wav
from PIL import Image

import laceleaf
from laceleaf import Citation
from laceleaf.cli import main as cli_main
from laceleaf.ui import (
    asgi_app,
    asset_names,
    citation_url,
    copy_assets,
    crop_url,
    dispatch,
    file_url,
    handle_http,
    page_url,
    ui_url,
    wsgi_app,
)


def _hdrs(resp: Any) -> dict[str, str]:
    return {k.lower(): v for k, v in resp.headers}


def _populate_bucket(tmp_path: Path, b: laceleaf.Bucket) -> dict[str, Any]:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    pdf = make_pdf(src / "agenda.pdf", ["Page 1 cover", "Page 2 vendor Clark Dietz approved"])
    txt = src / "note.txt"
    txt.write_text("0123456789abcdef", encoding="utf-8")
    wav = make_wav(src / "clip.wav", 0.25)
    img = src / "scan.png"
    Image.new("RGB", (24, 16), color=(12, 34, 56)).save(img)

    b.add_files("files", [pdf, txt, wav, img], root=src, copy=True)
    rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}

    c_pdf = b.cite(rows["agenda.pdf"], "Clark Dietz", page=2)
    c_unlocated = b.cite(
        rows["agenda.pdf"],
        page=1,
        meta={"grounding": "page", "attempted_quote": "missing contract amount"},
    )
    b.add_table(
        "awards",
        [{"id": 1, "vendor": "Clark Dietz", "evidence": c_pdf}],
        key="id",
        types={"evidence": Citation},
    )
    b.add_table(
        "unlocated_claims",
        [{"id": 1, "evidence": c_unlocated}],
        key="id",
        types={"evidence": Citation},
    )
    award_ref = b["awards"].rows()[0]["unit_ref"]
    c_row = b.cite(award_ref)

    linked_src = tmp_path / "linked"
    linked_src.mkdir(exist_ok=True)
    linked_pdf = make_pdf(linked_src / "ephemeral.pdf", ["Temporary page text"])
    b.add_files("linked", [linked_pdf], root=linked_src, copy=False)
    linked_ref = b["linked"].rows()[0]["unit_ref"]
    c_linked = b.cite(linked_ref, "Temporary page", page=1)
    b.add_table("linked_claims", [{"id": 1, "ev": c_linked}], key="id", types={"ev": Citation})

    drop_src = tmp_path / "drop_src"
    drop_src.mkdir(exist_ok=True)
    drop_txt = drop_src / "remove_me.txt"
    drop_txt.write_text("will be dropped from collection", encoding="utf-8")
    b.add_files("droppable", [drop_txt], root=drop_src, copy=True)
    drop_ref = b["droppable"].rows()[0]["unit_ref"]
    c_drop = b.cite(drop_ref, "will be dropped")
    b.add_table("drop_claims", [{"id": 1, "ev": c_drop}], key="id", types={"ev": Citation})

    return {
        "rows": rows,
        "c_pdf": c_pdf,
        "c_unlocated": c_unlocated,
        "c_row": c_row,
        "linked_pdf": linked_pdf,
        "linked_ref": linked_ref,
        "c_linked": c_linked,
        "c_drop": c_drop,
    }


def test_url_builders_encode_special_characters() -> None:
    special = "files:1/2#part %3"
    assert page_url({"unit_ref": special, "page": 2}, dpi=120) == (
        "/laceleaf/page/files%3A1%2F2%23part%20%253?page=2&dpi=120"
    )
    assert page_url({"unit_ref": "files:1", "page": None}, prefix="/app/laceleaf/") == (
        "/app/laceleaf/page/files%3A1?dpi=150"
    )
    assert file_url(special, prefix="/") == "/file/files%3A1%2F2%23part%20%253"
    assert file_url("files:1", prefix="//") == "/file/files%3A1"
    assert file_url("files:1", prefix="///") == "/file/files%3A1"
    assert page_url("files:1", prefix="//") == "/page/files%3A1?dpi=150"
    assert citation_url("files:1#a", prefix="///") == "/citation?ref=files%3A1%23a"
    assert ui_url("index.js", prefix="//") == "/ui/index.js"
    assert citation_url("filings:1p1.0#b:0-10", chain=True, highlights=False) == (
        "/laceleaf/citation?ref=filings%3A1p1.0%23b%3A0-10&chain=1&highlights=0"
    )
    assert ui_url("laceleaf-page-viewer.js") == "/laceleaf/ui/laceleaf-page-viewer.js"

    with pytest.raises(laceleaf.LaceleafError):
        page_url("files:1", dpi=10)
    with pytest.raises(laceleaf.LaceleafError):
        page_url("files:1", page=0)

    with pytest.raises(laceleaf.LaceleafError) as exc_info:
        ui_url("nonexistent.js")
    assert exc_info.value.code == "invalid_argument"
    assert "nonexistent.js" in str(exc_info.value)
    assert "available assets:" in str(exc_info.value)
    assert "index.js" in str(exc_info.value)

    # asset_names() is cached via functools.cache
    before = asset_names.cache_info().hits
    assert asset_names() == asset_names()
    assert asset_names.cache_info().hits >= before + 1


def test_dispatch_prefix_and_methods(tmp_path: Path, b: laceleaf.Bucket) -> None:
    _populate_bucket(tmp_path, b)
    assert dispatch(b, "GET", "/other/path") is None
    assert dispatch(b, "GET", "/laceleaf-other/ui/index.js") is None
    assert dispatch(b, "POST", "/api/submit") is None

    resp = dispatch(b, "POST", "/laceleaf/ui/index.js")
    assert resp is not None
    assert resp.status == 405
    h = _hdrs(resp)
    assert h["allow"] == "GET, HEAD"
    assert h["x-content-type-options"] == "nosniff"
    assert json.loads(resp.to_bytes())["error"]["code"] == "method_not_allowed"

    # Multi-slash prefixes normalize to root ""
    for multi in ("//", "///"):
        root_ui = dispatch(b, "GET", "/ui/index.js", prefix=multi)
        assert root_ui is not None and root_ui.status == 200


def test_dispatch_page_route(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)
    pdf_ref = data["rows"]["agenda.pdf"]
    img_ref = data["rows"]["scan.png"]

    resp = dispatch(b, "GET", f"/laceleaf/page/{quote(pdf_ref, safe='')}", "page=2&dpi=72")
    assert resp is not None
    assert resp.status == 200
    h = _hdrs(resp)
    assert h["content-type"] == "image/png"
    assert h["x-content-type-options"] == "nosniff"
    assert h["cache-control"] == "private, max-age=3600"
    assert resp.file_path is not None
    png = resp.to_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert int(h["content-length"]) == len(png)

    # Conditional 304 via ETag
    resp_304 = dispatch(b, "GET", f"/laceleaf/page/{quote(pdf_ref, safe='')}", "page=2&dpi=72", {"If-None-Match": h["etag"]})
    assert resp_304 is not None
    assert resp_304.status == 304
    assert resp_304.to_bytes() == b""

    # HEAD keeps identical headers with empty body
    resp_head = dispatch(b, "HEAD", f"/laceleaf/page/{quote(pdf_ref, safe='')}", "page=2&dpi=72")
    assert resp_head is not None
    assert resp_head.status == 200
    assert resp_head.file_path is None
    assert resp_head.to_bytes() == b""
    assert _hdrs(resp_head)["content-length"] == h["content-length"]
    assert _hdrs(resp_head)["etag"] == h["etag"]

    # Image surface without page= works cleanly
    img_resp = dispatch(b, "GET", f"/laceleaf/page/{quote(img_ref, safe='')}", "dpi=150")
    assert img_resp is not None
    assert img_resp.status == 200
    assert _hdrs(img_resp)["content-type"] == "image/png"

    # Invalid dpi and page parameters -> 400
    for bad_q in ("page=1&dpi=10", "page=1&dpi=600", "page=1&dpi=abc", "page=0&dpi=150", "page=abc&dpi=150", "page=99&dpi=150"):
        bad = dispatch(b, "GET", f"/laceleaf/page/{quote(pdf_ref, safe='')}", bad_q)
        assert bad is not None and bad.status == 400
        assert json.loads(bad.to_bytes())["error"]["code"] == "invalid_argument"

    # Missing ref -> 404
    missing = dispatch(b, "GET", "/laceleaf/page/files%3A999", "page=1")
    assert missing is not None and missing.status == 404
    missing_err = json.loads(missing.to_bytes())["error"]
    assert missing_err["code"] == "not_found"
    assert not missing_err["message"].startswith("[")

    # Unlinked copy=False PDF -> 410
    data["linked_pdf"].unlink()
    gone = dispatch(b, "GET", f"/laceleaf/page/{quote(data['linked_ref'], safe='')}", "page=1")
    assert gone is not None and gone.status == 410
    gone_err = json.loads(gone.to_bytes())["error"]
    assert gone_err["code"] == "gone"
    assert not gone_err["message"].startswith("[")


def test_dispatch_page_route_with_derived_unit_ref(tmp_path: Path, b: laceleaf.Bucket) -> None:
    import laceleaf_tools

    pdf = make_pdf(tmp_path / "memo.pdf", ["Page one text.", "Page two target text."])
    b.add_files("files", [pdf], root=tmp_path)
    laceleaf_tools.read_pages(b, "files", ocr=None)
    hit = b["page_text"].filter("page = 2").rows()[0]
    derived_ref = hit["unit_ref"]
    assert derived_ref.startswith("page_text_embedded:")

    for path in (f"/laceleaf/page/{derived_ref}", f"/laceleaf/page/{quote(derived_ref, safe='')}"):
        resp = dispatch(b, "GET", path, "dpi=72")
        assert resp is not None and resp.status == 200
        assert _hdrs(resp)["content-type"] == "image/png"
        assert resp.to_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    bad_page = dispatch(b, "GET", f"/laceleaf/page/{quote(derived_ref, safe='')}", "page=1&dpi=72")
    assert bad_page is not None and bad_page.status == 400
    bad_err = json.loads(bad_page.to_bytes())["error"]
    assert bad_err["code"] == "invalid_argument"
    assert not bad_err["message"].startswith("[")

    missing = dispatch(b, "GET", "/laceleaf/page/page_text_embedded%3A99999.0")
    assert missing is not None and missing.status == 404
    assert json.loads(missing.to_bytes())["error"]["code"] == "not_found"


def test_dispatch_file_route_and_ranges(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)
    txt_ref = data["rows"]["note.txt"]
    wav_ref = data["rows"]["clip.wav"]
    txt_path = f"/laceleaf/file/{quote(txt_ref, safe='')}"

    # Full GET
    resp = dispatch(b, "GET", txt_path)
    assert resp is not None
    assert resp.status == 200
    h = _hdrs(resp)
    assert h["accept-ranges"] == "bytes"
    assert h["content-type"].startswith("text/plain")
    assert h["x-content-type-options"] == "nosniff"
    assert resp.to_bytes() == b"0123456789abcdef"
    assert list(resp.iter_chunks(chunk_size=5)) == [b"01234", b"56789", b"abcde", b"f"]

    # HEAD
    head = dispatch(b, "HEAD", txt_path)
    assert head is not None and head.status == 200
    assert head.to_bytes() == b""
    assert _hdrs(head)["accept-ranges"] == "bytes"
    assert _hdrs(head)["content-length"] == "16"

    # 304 ETag
    r304 = dispatch(b, "GET", txt_path, headers={"If-None-Match": h["etag"]})
    assert r304 is not None and r304.status == 304

    # Single ranges: explicit, suffix, open-ended
    r_explicit = dispatch(b, "GET", txt_path, headers={"Range": "bytes=0-3"})
    assert r_explicit is not None and r_explicit.status == 206
    assert _hdrs(r_explicit)["content-range"] == "bytes 0-3/16"
    assert _hdrs(r_explicit)["content-length"] == "4"
    assert r_explicit.to_bytes() == b"0123"

    r_suffix = dispatch(b, "GET", txt_path, headers={"Range": "bytes=-4"})
    assert r_suffix is not None and r_suffix.status == 206
    assert _hdrs(r_suffix)["content-range"] == "bytes 12-15/16"
    assert r_suffix.to_bytes() == b"cdef"

    r_open = dispatch(b, "GET", txt_path, headers={"Range": "bytes=4-"})
    assert r_open is not None and r_open.status == 206
    assert _hdrs(r_open)["content-range"] == "bytes 4-15/16"
    assert r_open.to_bytes() == b"456789abcdef"

    # Unsatisfiable ranges -> 416
    for bad_range in ("bytes=9999-", "bytes=5-2", "bytes=-0"):
        r416 = dispatch(b, "GET", txt_path, headers={"Range": bad_range})
        assert r416 is not None and r416.status == 416
        assert _hdrs(r416)["content-range"] == "bytes */16"

    # Malformed or multi-range -> fall back to 200 OK
    for ignored_range in ("bytes=0-1, 3-4", "items=0-3", "bytes=abc-def"):
        r200 = dispatch(b, "GET", txt_path, headers={"Range": ignored_range})
        assert r200 is not None and r200.status == 200
        assert r200.to_bytes() == b"0123456789abcdef"

    # Audio WAV file MIME and partial read
    wav_resp = dispatch(b, "GET", f"/laceleaf/file/{quote(wav_ref, safe='')}", headers={"Range": "bytes=0-3"})
    assert wav_resp is not None and wav_resp.status == 206
    assert wav_resp.to_bytes() == b"RIFF"
    assert "wav" in _hdrs(wav_resp)["content-type"]

    # Missing -> 404, unlinked copy=False -> 410
    assert dispatch(b, "GET", "/laceleaf/file/files%3A999").status == 404  # type: ignore[union-attr]
    data["linked_pdf"].unlink()
    gone = dispatch(b, "GET", f"/laceleaf/file/{quote(data['linked_ref'], safe='')}")
    assert gone is not None and gone.status == 410


def test_dispatch_file_route_head_ignores_range(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)
    txt_path = f"/laceleaf/file/{quote(data['rows']['note.txt'], safe='')}"

    for range_hdr in ("bytes=0-3", "bytes=9999-"):
        head_ranged = dispatch(b, "HEAD", txt_path, headers={"Range": range_hdr})
        assert head_ranged is not None and head_ranged.status == 200
        assert head_ranged.to_bytes() == b""
        hr = _hdrs(head_ranged)
        assert hr["accept-ranges"] == "bytes"
        assert hr["content-length"] == "16"
        assert "content-range" not in hr


def test_dispatch_file_route_xss_protection_for_active_mimes(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _populate_bucket(tmp_path, b)
    web_src = tmp_path / "web_src"
    web_src.mkdir(exist_ok=True)
    html_file = web_src / "untrusted.html"
    html_file.write_text("<html><body><script>alert(1)</script></body></html>", encoding="utf-8")
    svg_file = web_src / "diagram.svg"
    svg_file.write_text('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>', encoding="utf-8")
    mml_file = web_src / "formula.mml"
    mml_file.write_text('<math xmlns="http://www.w3.org/1998/Math/MathML"><mi>x</mi></math>', encoding="utf-8")
    atom_file = web_src / "feed.atom"
    atom_file.write_text('<feed xmlns="http://www.w3.org/2005/Atom"></feed>', encoding="utf-8")
    bin_file = web_src / "opaque.custombin"
    bin_file.write_bytes(b"\x00\x01\x02\x03")
    b.add_files("web", [html_file, svg_file, mml_file, atom_file, bin_file], root=web_src, copy=True)
    web_rows = {r["file"]: r["unit_ref"] for r in b["web"].rows()}

    # Ensure deterministic MIME resolution for mathml/atom across host mime.types databases
    real_guess = mimetypes.guess_type
    overrides = {
        ".mml": ("application/mathml+xml", None),
        ".atom": ("application/atom+xml", None),
    }

    def fake_guess(url: Any, strict: bool = True) -> tuple[str | None, str | None]:
        suffix = Path(str(url)).suffix.lower()
        if suffix in overrides:
            return overrides[suffix]
        return real_guess(url, strict=strict)

    monkeypatch.setattr(mimetypes, "guess_type", fake_guess)

    for fname in ("untrusted.html", "diagram.svg", "formula.mml", "feed.atom", "opaque.custombin"):
        ref = web_rows[fname]
        resp = dispatch(b, "GET", f"/laceleaf/file/{quote(ref, safe='')}")
        assert resp is not None and resp.status == 200
        h = _hdrs(resp)
        assert h["content-disposition"] == "attachment"
        assert h["content-security-policy"] == "sandbox; default-src 'none'"
        assert h["x-content-type-options"] == "nosniff"

        ranged = dispatch(b, "GET", f"/laceleaf/file/{quote(ref, safe='')}", headers={"Range": "bytes=0-3"})
        assert ranged is not None and ranged.status == 206
        hr = _hdrs(ranged)
        assert hr["content-disposition"] == "attachment"
        assert hr["content-security-policy"] == "sandbox; default-src 'none'"

    for fname in ("agenda.pdf", "scan.png", "clip.wav", "note.txt"):
        ref = data["rows"][fname]
        resp = dispatch(b, "GET", f"/laceleaf/file/{quote(ref, safe='')}")
        assert resp is not None and resp.status == 200
        h = _hdrs(resp)
        assert "content-disposition" not in h
        assert "content-security-policy" not in h


def test_dispatch_citation_route_query_form_and_states(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)
    pdf_ref = str(data["c_pdf"])
    row_ref = str(data["c_row"])
    unloc_ref = str(data["c_unlocated"])

    # Query form (?ref=...) with highlights
    r_query = dispatch(b, "GET", citation_url(pdf_ref))
    assert r_query is not None and r_query.status == 200
    body_q = json.loads(r_query.to_bytes())
    assert body_q["ref"] == pdf_ref
    assert body_q["status"] == "located"
    assert body_q["quote"] == "Clark Dietz"
    assert body_q["highlights"]

    batch = dispatch(b, "GET", f"/laceleaf/citations?ref={quote(pdf_ref)}&ref=bad&ref={quote(pdf_ref)}")
    assert batch.status == 200
    first, bad, last = json.loads(batch.to_bytes())["citations"]
    assert first == last == body_q
    assert bad["status"] in ("error", "gone")

    # Query form with highlights=0 omits boxes
    r_no_hl = dispatch(b, "GET", citation_url(pdf_ref, highlights=False))
    assert r_no_hl is not None and r_no_hl.status == 200
    body_p = json.loads(r_no_hl.to_bytes())
    assert body_p["ref"] == pdf_ref
    assert "highlights" not in body_p

    # Chain resolution
    r_chain = dispatch(b, "GET", citation_url(row_ref, chain=True))
    assert r_chain is not None and r_chain.status == 200
    body_c = json.loads(r_chain.to_bytes())
    assert body_c["parent"] == pdf_ref
    assert [p["ref"] for p in body_c["chain"]] == [pdf_ref]

    # not_located with attempted_quote
    r_unloc = dispatch(b, "GET", citation_url(unloc_ref))
    assert r_unloc is not None and r_unloc.status == 200
    body_u = json.loads(r_unloc.to_bytes())
    assert body_u["status"] == "not_located"
    assert body_u["attempted_quote"] == "missing contract amount"
    assert body_u["grounding"] == "page"

    # copy=False unlinked file: to_dict returns status == "gone" without raising
    data["linked_pdf"].unlink()
    r_linked = dispatch(b, "GET", citation_url(str(data["c_linked"])))
    assert r_linked is not None and r_linked.status == 200
    assert json.loads(r_linked.to_bytes())["status"] == "gone"

    # Dropped collection file: bucket.read raises gone -> 410 structured JSON
    b.drop_files("droppable", "remove_me.txt")
    r_gone = dispatch(b, "GET", citation_url(str(data["c_drop"])))
    assert r_gone is not None and r_gone.status == 410
    body_g = json.loads(r_gone.to_bytes())
    assert body_g["ref"] == str(data["c_drop"])
    assert body_g["status"] == "gone"
    assert body_g["error"]["code"] == "gone"

    # Unknown citation -> 404 structured JSON
    r_404 = dispatch(b, "GET", citation_url("files:999#missing"))
    assert r_404 is not None and r_404.status == 404
    body_404 = json.loads(r_404.to_bytes())
    assert body_404["ref"] == "files:999#missing"
    assert body_404["status"] == "error"
    assert body_404["error"]["code"] == "not_found"

    # Missing ref and bad boolean param -> 400
    assert dispatch(b, "GET", "/laceleaf/citation").status == 400  # type: ignore[union-attr]
    assert dispatch(b, "GET", citation_url(pdf_ref) + "&chain=maybe").status == 400  # type: ignore[union-attr]


def test_dispatch_citation_route_rejects_path_form(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)
    pdf_ref = str(data["c_pdf"])
    r_path = dispatch(b, "GET", f"/laceleaf/citation/{quote(pdf_ref, safe='')}", "highlights=0")
    assert r_path is not None and r_path.status == 404
    assert json.loads(r_path.to_bytes())["error"]["code"] == "not_found"
    r_slash = dispatch(b, "GET", "/laceleaf/citation/", f"ref={quote(pdf_ref, safe='')}")
    assert r_slash is not None and r_slash.status == 404


def test_dispatch_ui_assets_and_traversal_blocking(tmp_path: Path, b: laceleaf.Bucket) -> None:
    assert set(asset_names()) >= {"index.js", "laceleaf-page-viewer.js", "laceleaf-base.css", "laceleaf-ui.css"}

    js = dispatch(b, "GET", "/laceleaf/ui/laceleaf-page-viewer.js")
    assert js is not None and js.status == 200
    assert _hdrs(js)["content-type"] == "application/javascript; charset=utf-8"
    assert b"LaceleafPageViewer" in js.to_bytes()

    base_css = dispatch(b, "GET", "/laceleaf/ui/laceleaf-base.css")
    assert base_css is not None and base_css.status == 200
    assert _hdrs(base_css)["content-type"] == "text/css; charset=utf-8"
    base_bytes = base_css.to_bytes()
    assert b"@layer laceleaf" in base_bytes
    assert b"laceleaf-page-viewer" in base_bytes
    assert b"--laceleaf-highlight" not in base_bytes

    css = dispatch(b, "GET", "/laceleaf/ui/laceleaf-ui.css")
    assert css is not None and css.status == 200
    assert _hdrs(css)["content-type"] == "text/css; charset=utf-8"
    css_bytes = css.to_bytes()
    assert b"@layer laceleaf" in css_bytes
    assert b"laceleaf-page-viewer" in css_bytes
    assert b"--laceleaf-highlight" in css_bytes
    assert b"--laceleaf-highlight-bg" in css_bytes
    assert b"--laceleaf-radius" in css_bytes

    idx = dispatch(b, "GET", "/laceleaf/ui/index.js")
    assert idx is not None and idx.status == 200
    assert b"pageImageUrl" in idx.to_bytes()

    # Conditional 304
    idx_304 = dispatch(b, "GET", "/laceleaf/ui/index.js", headers={"If-None-Match": _hdrs(idx)["etag"]})
    assert idx_304 is not None and idx_304.status == 304

    # Traversal and unknown names -> 404 with available assets listed
    for bad in (
        "/laceleaf/ui/../routes.py",
        "/laceleaf/ui/%2e%2e/routes.py",
        "/laceleaf/ui/..%2froutes.py",
        "/laceleaf/ui/subdir/index.js",
        "/laceleaf/ui/does-not-exist.js",
    ):
        resp = dispatch(b, "GET", bad)
        assert resp is not None and resp.status == 404
        err_msg = json.loads(resp.to_bytes())["error"]["message"]
        assert "available assets:" in err_msg
        assert "index.js" in err_msg


def test_stdlib_http_server_adapter(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)
    txt_ref = data["rows"]["note.txt"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if handle_http(self, b):
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"app-home")

        def do_HEAD(self) -> None:
            if handle_http(self, b):
                return
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/home")
            r = conn.getresponse()
            assert r.status == 200 and r.read() == b"app-home"

            conn.request("GET", citation_url(str(data["c_pdf"])))
            r = conn.getresponse()
            assert r.status == 200
            assert json.loads(r.read())["quote"] == "Clark Dietz"

            conn.request("GET", file_url(txt_ref), headers={"Range": "bytes=2-5"})
            r = conn.getresponse()
            assert r.status == 206
            assert r.getheader("Content-Range") == "bytes 2-5/16"
            assert r.read() == b"2345"

            conn.request("HEAD", file_url(txt_ref))
            r = conn.getresponse()
            assert r.status == 200
            assert r.getheader("Content-Length") == "16"
            assert r.read() == b""
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_wsgi_adapter(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)

    def fallback(environ: Any, start_response: Any) -> list[bytes]:
        start_response("200 OK", [("Content-Type", "text/plain")])
        return [f"fallback:{environ['PATH_INFO']}".encode()]

    app = wsgi_app(b, fallback=fallback)

    def call(method: str, path: str, query: str = "", extra: dict[str, str] | None = None) -> tuple[str, dict[str, str], bytes]:
        captured: list[tuple[str, list[tuple[str, str]]]] = []

        def start_response(status: str, headers: list[tuple[str, str]]) -> None:
            captured.append((status, headers))

        environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": query, **(extra or {})}
        body = b"".join(app(environ, start_response))
        status, headers = captured[0]
        return status, {k.lower(): v for k, v in headers}, body

    # PEP 3333 PATH_INFO is already percent-decoded
    status, headers, body = call("GET", "/laceleaf/file/" + data["rows"]["note.txt"], extra={"HTTP_RANGE": "bytes=0-3"})
    assert status == "206 Partial Content"
    assert headers["content-range"] == "bytes 0-3/16"
    assert body == b"0123"

    # Literal '%' and '?' in decoded PATH_INFO are not double-unquoted or split as query
    status, _, body = call("GET", "/laceleaf/file/files:1#100%25?keep=1")
    assert status == "404 Not Found"
    assert "files:1#100%25?keep=1" in json.loads(body)["error"]["message"]

    # PEP 3333 latin-1 encoded UTF-8 PATH_INFO is re-decoded cleanly to UTF-8
    utf8_path = "/laceleaf/file/café:1#q".encode().decode("latin-1")
    status, _, body = call("GET", utf8_path)
    assert status == "404 Not Found"
    assert "café:1#q" in json.loads(body)["error"]["message"]

    status, _, body = call("GET", "/custom")
    assert status == "200 OK"
    assert body == b"fallback:/custom"

    # Without fallback, outside-prefix returns 404
    bare = wsgi_app(b)
    captured_bare: list[str] = []
    bare_body = b"".join(bare({"REQUEST_METHOD": "GET", "PATH_INFO": "/missing", "QUERY_STRING": ""}, lambda s, h: captured_bare.append(s)))
    assert captured_bare[0].startswith("404 ")
    assert json.loads(bare_body)["error"]["code"] == "not_found"


def test_asgi_adapter(tmp_path: Path, b: laceleaf.Bucket) -> None:
    data = _populate_bucket(tmp_path, b)

    async def fallback(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"asgi-fallback", "more_body": False})

    app = asgi_app(b, fallback=fallback)

    async def run_request(scope: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        events: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: dict[str, Any]) -> None:
            events.append(dict(msg))

        await app(scope, receive, send)
        start = events[0]
        assert start["type"] == "http.response.start"
        hdrs = {k.decode("latin-1"): v.decode("latin-1") for k, v in start["headers"]}
        body = b"".join(ev["body"] for ev in events[1:])
        assert events[-1]["more_body"] is False
        return int(start["status"]), hdrs, body

    async def exercise() -> None:
        ref = str(data["c_pdf"])
        status, hdrs, body = await run_request(
            {
                "type": "http",
                "method": "GET",
                "path": "/laceleaf/citation",
                "query_string": f"ref={quote(ref, safe='')}".encode(),
                "headers": [],
            }
        )
        assert status == 200
        assert hdrs["x-content-type-options"] == "nosniff"
        assert json.loads(body)["quote"] == "Clark Dietz"

        # Query form with root_path prefix strips boundary root_path before dispatch
        status, _, body = await run_request(
            {
                "type": "http",
                "method": "GET",
                "root_path": "/sub",
                "path": "/sub/laceleaf/citation",
                "raw_path": b"/sub/laceleaf/citation",
                "query_string": f"ref={quote(ref, safe='')}&highlights=0".encode(),
                "headers": [],
            }
        )
        assert status == 200
        parsed = json.loads(body)
        assert parsed["ref"] == ref and "highlights" not in parsed

        # Path form /laceleaf/citation/<ref> returns 404
        encoded = quote(ref, safe="")
        status, _, body = await run_request(
            {
                "type": "http",
                "method": "GET",
                "path": f"/laceleaf/citation/{ref}",
                "raw_path": f"/laceleaf/citation/{encoded}".encode(),
                "query_string": b"",
                "headers": [],
            }
        )
        assert status == 404

        # raw_path with percent-encoded unit_ref and root_path strips root_path cleanly
        txt_ref = data["rows"]["note.txt"]
        status, _, body = await run_request(
            {
                "type": "http",
                "method": "GET",
                "root_path": "/sub",
                "path": f"/sub/laceleaf/file/{txt_ref}",
                "raw_path": f"/sub/laceleaf/file/{quote(txt_ref, safe='')}".encode(),
                "query_string": b"",
                "headers": [],
            }
        )
        assert status == 200
        assert body == b"0123456789abcdef"

        # scope["path"] fallback (no raw_path): decoded path (no double-unquote / '?' split) + root_path strip
        status, _, body = await run_request(
            {
                "type": "http",
                "method": "GET",
                "root_path": "/sub",
                "path": f"/sub/laceleaf/file/{txt_ref}",
                "query_string": b"",
                "headers": [],
            }
        )
        assert status == 200
        assert body == b"0123456789abcdef"

        status, _, body = await run_request(
            {
                "type": "http",
                "method": "GET",
                "root_path": "/sub",
                "path": "/sub/laceleaf/file/files:1#100%25?literal",
                "query_string": b"",
                "headers": [],
            }
        )
        assert status == 404
        assert "files:1#100%25?literal" in json.loads(body)["error"]["message"]

        # Non-boundary root_path prefix must not be stripped
        status, _, body = await run_request(
            {
                "type": "http",
                "method": "GET",
                "root_path": "/sub",
                "path": "/sub2/laceleaf/ui/index.js",
                "query_string": b"",
                "headers": [],
            }
        )
        assert status == 200 and body == b"asgi-fallback"

        # Disconnect while streaming closes chunk generator cleanly
        async def disconnect_send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.body":
                raise RuntimeError("client disconnected")

        async def empty_receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        with pytest.raises(RuntimeError, match="client disconnected"):
            await app(
                {
                    "type": "http",
                    "method": "GET",
                    "path": f"/laceleaf/file/{txt_ref}",
                    "query_string": b"",
                    "headers": [],
                },
                empty_receive,
                disconnect_send,
            )

        # Fallback route
        status, _, body = await run_request(
            {"type": "http", "method": "GET", "path": "/outside", "query_string": b"", "headers": []}
        )
        assert status == 200 and body == b"asgi-fallback"

    asyncio.run(exercise())


def test_asgi_adapter_non_blocking_concurrent_tasks(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    import laceleaf.ui.routes as routes_mod

    data = _populate_bucket(tmp_path, b)
    big_dir = tmp_path / "big"
    big_dir.mkdir()
    big_bytes = b"A1B2C3D4" * 20000  # 160 KB -> 3 chunks at 64 KB
    big_file = big_dir / "large.txt"
    big_file.write_bytes(big_bytes)
    b.add_files("big", [big_file], root=big_dir, copy=True)
    big_ref = b["big"].rows()[0]["unit_ref"]

    app = asgi_app(b)

    real_dispatch = routes_mod.dispatch

    def slow_dispatch(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.06)
        return real_dispatch(*args, **kwargs)

    monkeypatch.setattr(routes_mod, "dispatch", slow_dispatch)

    async def run_request(scope: dict[str, Any]) -> tuple[int, list[dict[str, Any]], bytes]:
        events: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: dict[str, Any]) -> None:
            events.append(dict(msg))

        await app(scope, receive, send)
        body_events = events[1:]
        return int(events[0]["status"]), body_events, b"".join(ev["body"] for ev in body_events)

    async def exercise() -> None:
        ticks = 0
        stop = asyncio.Event()

        async def ticker() -> None:
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0.005)

        tick_task = asyncio.create_task(ticker())
        try:
            ref = str(data["c_pdf"])
            pdf_ref = data["rows"]["agenda.pdf"]
            res_cite, res_big, res_page = await asyncio.gather(
                run_request(
                    {
                        "type": "http",
                        "method": "GET",
                        "path": "/laceleaf/citation",
                        "query_string": f"ref={quote(ref, safe='')}".encode(),
                        "headers": [],
                    }
                ),
                run_request(
                    {
                        "type": "http",
                        "method": "GET",
                        "path": f"/laceleaf/file/{big_ref}",
                        "query_string": b"",
                        "headers": [],
                    }
                ),
                run_request(
                    {
                        "type": "http",
                        "method": "GET",
                        "path": f"/laceleaf/page/{pdf_ref}",
                        "query_string": b"page=2&dpi=72",
                        "headers": [],
                    }
                ),
            )
        finally:
            stop.set()
            await tick_task

        assert ticks >= 3, f"expected concurrent asyncio ticker to progress during blocking dispatch, got {ticks}"
        assert res_cite[0] == 200 and json.loads(res_cite[2])["quote"] == "Clark Dietz"
        assert res_big[0] == 200 and res_big[2] == big_bytes
        assert len(res_big[1]) == 3
        assert [ev["more_body"] for ev in res_big[1]] == [True, True, False]
        assert res_page[0] == 200 and res_page[2].startswith(b"\x89PNG\r\n\x1a\n")

    asyncio.run(exercise())


def test_cli_ui_copy_and_idempotency(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest = tmp_path / "static" / "laceleaf"
    rc = cli_main(["ui", "copy", str(dest)])
    assert rc == 0
    first = json.loads(capsys.readouterr().out)
    assert set(first["copied"]) == set(asset_names())
    assert first["skipped"] == []

    # Modify a copied file; re-running without --force preserves user edits
    css_file = dest / "laceleaf-ui.css"
    css_file.write_text("/* custom edit */\n", encoding="utf-8")
    rc = cli_main(["ui", "copy", str(dest)])
    assert rc == 0
    second = json.loads(capsys.readouterr().out)
    assert second["copied"] == []
    assert set(second["skipped"]) == set(asset_names())
    assert css_file.read_text(encoding="utf-8") == "/* custom edit */\n"

    # Re-running with --force overwrites
    rc = cli_main(["ui", "copy", str(dest), "--force"])
    assert rc == 0
    third = json.loads(capsys.readouterr().out)
    assert set(third["copied"]) == set(asset_names())
    assert third["skipped"] == []
    assert "@layer laceleaf" in css_file.read_text(encoding="utf-8")

    # Direct Python helper also works
    direct = copy_assets(tmp_path / "direct")
    assert set(direct["copied"]) == set(asset_names())


def test_node_esm_assets_and_urls() -> None:
    index_js = Path(__file__).resolve().parents[1] / "src" / "laceleaf" / "ui" / "assets" / "index.js"
    script = f"""
import assert from "node:assert/strict";
import {{
  LaceleafPageViewer,
  boxStyle,
  pageImageUrl,
  fileUrl,
  citationUrl,
}} from {json.dumps(index_js.as_uri())};

assert.equal(typeof LaceleafPageViewer, "function");
assert.deepEqual(boxStyle({{ x0: 0.75, y0: 0.25, x1: 0.25, y1: 1.5 }}),
  {{ left: "25%", top: "25%", width: "50%", height: "75%" }});

// URL helpers match Python builders
assert.equal(
  pageImageUrl({{ unit_ref: "files:1/2#part %3", page: 2 }}, {{ dpi: 120 }}),
  {json.dumps(page_url({"unit_ref": "files:1/2#part %3", "page": 2}, dpi=120))},
);
assert.equal(
  pageImageUrl({{ unit_ref: "files:1", page: null }}, {{ prefix: "/app/laceleaf/" }}),
  {json.dumps(page_url({"unit_ref": "files:1", "page": None}, prefix="/app/laceleaf/"))},
);
assert.equal(pageImageUrl(null), null);
assert.equal(
  fileUrl("files:1/2#part %3", {{ prefix: "/" }}),
  {json.dumps(file_url("files:1/2#part %3", prefix="/"))},
);
assert.equal(fileUrl("files:1", {{ prefix: "//" }}), "/file/files%3A1");
assert.equal(fileUrl("files:1", {{ prefix: "///" }}), "/file/files%3A1");
assert.equal(pageImageUrl({{ unit_ref: "files:1", page: null }}, {{ prefix: "///" }}), "/page/files%3A1?dpi=150");
assert.equal(citationUrl("files:1#a", {{ prefix: "//" }}), "/citation?ref=files%3A1%23a");
assert.equal(
  citationUrl("filings:1p1.0#b:0-10", {{ chain: true, highlights: false }}),
  {json.dumps(citation_url("filings:1p1.0#b:0-10", chain=True, highlights=False))},
);
console.log("ok");
"""
    proc = subprocess.run(
        ["/usr/bin/node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "ok"


def test_asgi_stops_reading_abandoned_range(tmp_path: Path, b: laceleaf.Bucket) -> None:
    video = tmp_path / "large.txt"
    video.write_bytes(b"x" * (1024 * 1024))
    b.add_files("big", [video], root=tmp_path, copy=True)
    ref = b["big"].rows()[0]["unit_ref"]
    app = asgi_app(b)

    async def exercise() -> None:
        messages = asyncio.Queue()
        messages.put_nowait({"type": "http.request", "body": b"", "more_body": False})
        sent = 0

        async def send(event: dict[str, Any]) -> None:
            nonlocal sent
            if event["type"] == "http.response.start":
                assert event["status"] == 206
                return
            sent += len(event["body"])
            # Uvicorn can silently discard subsequent sends after a seek.
            messages.put_nowait({"type": "http.disconnect"})
            await asyncio.sleep(0)

        await app(
            {"type": "http", "method": "GET", "path": f"/laceleaf/file/{ref}",
             "headers": [(b"range", b"bytes=1024-")]},
            messages.get, send,
        )
        assert 0 < sent < video.stat().st_size // 2

    asyncio.run(exercise())


def test_text_window_unicode_and_column_identity(b):
    from urllib.parse import urlencode

    text = "🌉" * 19999 + "日本語" + "e" * 30000
    ref = b.add_table("books", [{'my "column"': text, "n": 4}]).rows()[0]["unit_ref"]

    def get(**kwargs):
        qs = {"relation": "books", "column": 'my "column"', "unit_ref": ref, **kwargs}
        return dispatch(b, "GET", "/laceleaf/text", urlencode(qs))

    assert json.loads(get().to_bytes()) == {"start": 0, "total": len(text), "text": text[:20000]}
    assert json.loads(get(start=20000).to_bytes())["text"] == text[20000:40000]
    assert json.loads(get(start=50000).to_bytes())["text"] == text[50000:]
    assert get(start=-1).status == get(column="n").status == 400
    assert get(unit_ref="missing").status == get(relation="_internal").status == 404


def test_cached_file_row_still_checks_original_and_revision(tmp_path, b, monkeypatch):
    from laceleaf.sources import files as file_sources

    original = tmp_path / "source.txt"
    original.write_text("one")
    b.add_files("docs", [original], root=tmp_path, copy=False)
    ref = b["docs"].rows()[0]["unit_ref"]
    path = f"/laceleaf/file/{quote(ref, safe='')}"
    calls = []
    resolve = file_sources._resolve_file_unit

    def counted(*args):
        calls.append(args[-1])
        return resolve(*args)

    monkeypatch.setattr(file_sources, "_resolve_file_unit", counted)
    for _ in range(2):
        assert dispatch(b, "GET", path).to_bytes() == b"one"
    assert calls == [ref]
    original.write_text("changed")
    assert dispatch(b, "GET", path).status == 410
    b.add_files("docs", [original], root=tmp_path, copy=False)
    assert dispatch(b, "GET", path).status == 410
    assert calls.count(ref) >= 2


def test_crop_url_and_route(tmp_path: Path, b: laceleaf.Bucket) -> None:
    import io

    from laceleaf import Box

    # URL builder formatting & validation
    assert crop_url("frames:1#box:0.1,0.2,0.3,0.4") == "/laceleaf/crop?ref=frames%3A1%23box%3A0.1%2C0.2%2C0.3%2C0.4"
    assert crop_url("frames:1#box:0.1,0.2,0.3,0.4", pad=0, dpi=100, prefix="/app/") == (
        "/app/crop?ref=frames%3A1%23box%3A0.1%2C0.2%2C0.3%2C0.4&pad=0&dpi=100"
    )
    for bad_kwargs in ({"pad": -0.1}, {"pad": 2.5}, {"pad": float("nan")}, {"pad": True}, {"dpi": 10}, {"dpi": 600}):
        with pytest.raises(laceleaf.LaceleafError):
            crop_url("frames:1#a", **bad_kwargs)  # type: ignore[arg-type]
    with pytest.raises(laceleaf.LaceleafError):
        crop_url("")

    # Build a 200x100 PNG with a distinct red square in [0.25, 0.20, 0.50, 0.60] -> x:[50..100], y:[20..60]
    src = tmp_path / "crop_src"
    src.mkdir()
    frame_path = src / "frame.png"
    canvas = Image.new("RGB", (200, 100), color=(10, 20, 30))
    for x in range(50, 100):
        for y in range(20, 60):
            canvas.putpixel((x, y), (220, 30, 40))
    canvas.save(frame_path)
    pdf_path = make_pdf(src / "doc.pdf", ["Page 1 header", "Page 2 Clark Dietz amount 500"])
    gone_img = src / "ephemeral.png"
    Image.new("RGB", (200, 100), color=(40, 50, 60)).save(gone_img)

    b.add_files("frames", [frame_path, pdf_path], root=src, copy=True)
    b.add_files("linked_imgs", [gone_img], root=src, copy=False)
    rows = {r["file"]: r["unit_ref"] for r in b["frames"].rows()}
    linked_ref = b["linked_imgs"].rows()[0]["unit_ref"]

    c_img_box = b.cite(rows["frame.png"], location=Box(0.25, 0.20, 0.50, 0.60))
    c_pdf_box = b.cite(rows["doc.pdf"], location=Box(0.1, 0.1, 0.5, 0.3), page=2)
    c_pdf_text = b.cite(rows["doc.pdf"], "Clark Dietz", page=2)
    c_whole = b.cite(rows["frame.png"])
    c_linked_box = b.cite(linked_ref, location=Box(0.25, 0.20, 0.50, 0.60))
    b.add_table(
        "detections",
        [
            {"id": 1, "cite": c_img_box},
            {"id": 2, "cite": c_pdf_box},
            {"id": 3, "cite": c_pdf_text},
            {"id": 4, "cite": c_whole},
            {"id": 5, "cite": c_linked_box},
        ],
        key="id",
        types={"cite": Citation},
    )

    # 1. Image Box with pad=0 -> exact 50x40 red rectangle
    q_exact = f"ref={quote(c_img_box.ref, safe='')}&pad=0"
    resp_exact = dispatch(b, "GET", "/laceleaf/crop", q_exact)
    assert resp_exact is not None and resp_exact.status == 200
    h_exact = _hdrs(resp_exact)
    assert h_exact["content-type"] == "image/png"
    assert h_exact["x-content-type-options"] == "nosniff"
    assert h_exact["cache-control"] == "private, max-age=3600"
    with Image.open(io.BytesIO(resp_exact.to_bytes())) as cropped:
        assert cropped.size == (50, 40)
        assert cropped.getpixel((25, 20)) == (220, 30, 40)

    # 2. Image Box with default pad=0.35 -> 50*(1+0.7)=85..86w, 40*(1+0.7)=68h
    q_pad = f"ref={quote(c_img_box.ref, safe='')}"
    resp_pad = dispatch(b, "GET", "/laceleaf/crop", q_pad)
    assert resp_pad is not None and resp_pad.status == 200
    h_pad = _hdrs(resp_pad)
    with Image.open(io.BytesIO(resp_pad.to_bytes())) as cropped:
        assert cropped.size == (86, 68)
        assert cropped.getpixel((0, 0)) == (10, 20, 30)
        assert cropped.getpixel((cropped.width // 2, cropped.height // 2)) == (220, 30, 40)

    # 3. ETag 304 and HEAD
    resp_304 = dispatch(b, "GET", "/laceleaf/crop", q_pad, {"If-None-Match": h_pad["etag"]})
    assert resp_304 is not None and resp_304.status == 304 and resp_304.to_bytes() == b""
    resp_head = dispatch(b, "HEAD", "/laceleaf/crop", q_pad)
    assert resp_head is not None and resp_head.status == 200 and resp_head.to_bytes() == b""
    assert _hdrs(resp_head)["content-length"] == h_pad["content-length"]
    assert _hdrs(resp_head)["etag"] == h_pad["etag"]

    # Cache stays sharded inside bucket cache/crops/, never inside source dir
    assert not (src / "crops").exists()
    assert resp_pad.file_path is not None and resp_pad.file_path.is_relative_to(b.core.root / "cache" / "crops")

    # 4. PDF Box and PDF TextSpan citations crop cleanly and scale with dpi
    for cite in (c_pdf_box, c_pdf_text):
        r72 = dispatch(b, "GET", "/laceleaf/crop", f"ref={quote(cite.ref, safe='')}&dpi=72")
        r144 = dispatch(b, "GET", "/laceleaf/crop", f"ref={quote(cite.ref, safe='')}&dpi=144")
        assert r72 is not None and r72.status == 200
        assert r144 is not None and r144.status == 200
        with Image.open(io.BytesIO(r72.to_bytes())) as im72, Image.open(io.BytesIO(r144.to_bytes())) as im144:
            assert im144.width > im72.width and im144.height > im72.height

    # 5. Error handling: missing ref, non-visual citation, bad pad/dpi -> 400; unknown ref -> 404; gone -> 410
    for bad_q in (
        "",
        f"ref={quote(c_whole.ref, safe='')}",
        f"ref={quote(c_img_box.ref, safe='')}&pad=-1",
        f"ref={quote(c_img_box.ref, safe='')}&pad=3",
        f"ref={quote(c_img_box.ref, safe='')}&pad=nan",
        f"ref={quote(c_img_box.ref, safe='')}&pad=abc",
        f"ref={quote(c_img_box.ref, safe='')}&dpi=10",
    ):
        bad = dispatch(b, "GET", "/laceleaf/crop", bad_q)
        assert bad is not None and bad.status == 400
        assert json.loads(bad.to_bytes())["error"]["code"] == "invalid_argument"

    missing = dispatch(b, "GET", "/laceleaf/crop", "ref=frames%3A999%23box%3A0.1,0.1,0.2,0.2")
    assert missing is not None and missing.status == 404

    gone_img.unlink()
    gone = dispatch(b, "GET", "/laceleaf/crop", f"ref={quote(c_linked_box.ref, safe='')}")
    assert gone is not None and gone.status == 410
    assert json.loads(gone.to_bytes())["error"]["code"] == "gone"


def test_crop_cache_eviction(tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    from laceleaf import Box

    src = tmp_path / "evict_src"
    src.mkdir()
    img = src / "frame.png"
    Image.new("RGB", (100, 100), color=(20, 40, 60)).save(img)
    b.add_files("frames", [img], root=src, copy=True)
    ref = b["frames"].rows()[0]["unit_ref"]
    c1 = b.cite(ref, location=Box(0.1, 0.1, 0.4, 0.4))
    c2 = b.cite(ref, location=Box(0.5, 0.5, 0.9, 0.9))
    b.add_table("dets", [{"id": 1, "cite": c1}, {"id": 2, "cite": c2}], key="id", types={"cite": Citation})

    monkeypatch.setenv("LACELEAF_CACHE_MAX_BYTES", "1")
    monkeypatch.setenv("LACELEAF_CACHE_MIN_AGE_SECONDS", "0")

    r1 = dispatch(b, "GET", "/laceleaf/crop", f"ref={quote(c1.ref, safe='')}&pad=0")
    assert r1 is not None and r1.status == 200 and r1.file_path is not None
    p1 = r1.file_path
    assert p1.is_file()

    r2 = dispatch(b, "GET", "/laceleaf/crop", f"ref={quote(c2.ref, safe='')}&pad=0")
    assert r2 is not None and r2.status == 200 and r2.file_path is not None
    p2 = r2.file_path
    assert p2.is_file()
    assert not p1.exists(), f"expected earlier crop {p1} to be evicted under LACELEAF_CACHE_MAX_BYTES=1"


# ---------------------------------------------------------------------------
# Micro-host routes: /revision, /query, /tables/<name>/rows, CSRF/Origin guard
# ---------------------------------------------------------------------------


def _post_json(
    bucket: laceleaf.Bucket,
    path: str,
    payload: Any,
    *,
    headers: dict[str, str] | None = None,
    query_timeout: float = 10.0,
) -> Any:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    raw = json.dumps(payload).encode("utf-8") if not isinstance(payload, (bytes, bytearray)) else bytes(payload)
    return dispatch(bucket, "POST", path, headers=hdrs, body=raw, query_timeout=query_timeout)


def test_revision_route_etag_304_snapshot_and_zero_duckdb(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb

    def _forbid_duckdb(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("GET /laceleaf/revision must not open DuckDB")

    monkeypatch.setattr(duckdb, "connect", _forbid_duckdb)

    r0 = dispatch(b, "GET", "/laceleaf/revision")
    assert r0 is not None and r0.status == 200
    h0 = _hdrs(r0)
    rev0 = json.loads(r0.to_bytes())["revision"]
    assert rev0 == b.revision
    assert h0["cache-control"] == "no-store"
    assert h0["etag"] == f'"rev-{rev0}"'
    assert h0["x-content-type-options"] == "nosniff"

    # Conditional 304 for exact ETag, weak ETag, and wildcard
    for inm in (f'"rev-{rev0}"', f'W/"rev-{rev0}"', "*"):
        r304 = dispatch(b, "GET", "/laceleaf/revision", headers={"If-None-Match": inm})
        assert r304 is not None and r304.status == 304
        assert r304.to_bytes() == b""
        assert _hdrs(r304)["etag"] == f'"rev-{rev0}"'
        assert _hdrs(r304)["cache-control"] == "no-store"

    # HEAD returns headers with empty body
    rh = dispatch(b, "HEAD", "/laceleaf/revision")
    assert rh is not None and rh.status == 200 and rh.to_bytes() == b""
    assert _hdrs(rh)["etag"] == f'"rev-{rev0}"'

    # POST returns 405
    rp = dispatch(b, "POST", "/laceleaf/revision")
    assert rp is not None and rp.status == 405 and _hdrs(rp)["allow"] == "GET, HEAD"

    # After write, revision advances and stale If-None-Match returns 200
    monkeypatch.undo()
    b.add_table("items", [{"id": 1, "name": "alpha"}], key="id")
    b.snapshot("v1")
    snap_rev = b.revision
    b.add_table("items", [{"id": 2, "name": "beta"}], key="id", mode="append")
    cur_rev = b.revision
    assert cur_rev > snap_rev > rev0

    r_stale = dispatch(b, "GET", "/laceleaf/revision", headers={"If-None-Match": f'"rev-{rev0}"'})
    assert r_stale is not None and r_stale.status == 200
    assert json.loads(r_stale.to_bytes()) == {"revision": cur_rev}
    assert _hdrs(r_stale)["etag"] == f'"rev-{cur_rev}"'

    # Works identically on read-only snapshot
    with laceleaf.open(b.path, snapshot="v1") as snap:
        rs = dispatch(snap, "GET", "/laceleaf/revision")
        assert rs is not None and rs.status == 200
        assert json.loads(rs.to_bytes()) == {"revision": snap_rev}
        rs304 = dispatch(snap, "GET", "/laceleaf/revision", headers={"If-None-Match": f'"rev-{snap_rev}"'})
        assert rs304 is not None and rs304.status == 304


def test_query_route_select_params_and_limits(b: laceleaf.Bucket) -> None:
    b.add_table(
        "items",
        [
            {"id": 1, "name": "Acme", "amount": 10.5},
            {"id": 2, "name": "Birch", "amount": 20.0},
            {"id": 3, "name": "Cobalt", "amount": 30.25},
        ],
        key="id",
    )

    # Positional params + exact result
    r = _post_json(b, "/laceleaf/query", {"sql": "SELECT id, name FROM items WHERE id >= ? ORDER BY id", "params": [2]})
    assert r.status == 200
    assert _hdrs(r)["cache-control"] == "no-store"
    assert json.loads(r.to_bytes()) == {
        "columns": ["id", "name"],
        "rows": [[2, "Birch"], [3, "Cobalt"]],
        "truncated": False,
        "revision": b.revision,
    }

    # Named dict params
    r_named = _post_json(
        b, "/laceleaf/query", {"sql": "SELECT name FROM items WHERE id = $target", "params": {"target": 1}}
    )
    assert r_named.status == 200
    assert json.loads(r_named.to_bytes())["rows"] == [["Acme"]]

    # Truncation + limit clamping (0 -> 1, 99999 -> 5000)
    r_lim = _post_json(b, "/laceleaf/query", {"sql": "SELECT id FROM items ORDER BY id", "limit": 2})
    assert r_lim.status == 200
    d_lim = json.loads(r_lim.to_bytes())
    assert d_lim["rows"] == [[1], [2]] and d_lim["truncated"] is True

    r_exact = _post_json(b, "/laceleaf/query", {"sql": "SELECT id FROM items ORDER BY id", "limit": 3})
    assert r_exact.status == 200 and json.loads(r_exact.to_bytes())["truncated"] is False

    r_clamp_low = _post_json(b, "/laceleaf/query", {"sql": "SELECT id FROM items ORDER BY id", "limit": 0})
    assert r_clamp_low.status == 200
    d_low = json.loads(r_clamp_low.to_bytes())
    assert d_low["rows"] == [[1]] and d_low["truncated"] is True

    r_clamp_high = _post_json(b, "/laceleaf/query", {"sql": "SELECT id FROM items ORDER BY id", "limit": 99999})
    assert r_clamp_high.status == 200 and len(json.loads(r_clamp_high.to_bytes())["rows"]) == 3


def test_query_route_types_caps_and_errors(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")

    # Tricky types: DATE, TIMESTAMP, DECIMAL, BLOB, NaN/Inf, LIST, STRUCT -> strict JSON
    r_types = _post_json(
        b,
        "/laceleaf/query",
        {
            "sql": (
                "SELECT DATE '2025-05-01' AS d, TIMESTAMP '2025-05-01 12:30:00' AS ts, "
                "CAST(12.34 AS DECIMAL(10, 2)) AS dec, '\\xDE\\xAD'::BLOB AS bl, "
                "CAST('nan' AS DOUBLE) AS nan_v, CAST('inf' AS DOUBLE) AS inf_v, "
                "[1, 2] AS arr, {'a': 1} AS obj"
            )
        },
    )
    assert r_types.status == 200
    raw_text = r_types.to_bytes().decode("utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    row = json.loads(raw_text)["rows"][0]
    assert row[0] == "2025-05-01" and row[1].startswith("2025-05-01T12:30:00") and row[2] == "12.34"
    assert row[3] is None and row[4] is None and row[5] is None
    assert row[6] == [1, 2] and row[7] == {"a": 1}

    # Invalid arguments -> 400
    for bad in (
        {"sql": ""},
        {"sql": 123},
        {"sql": "SELECT 1", "params": "bad"},
        {"sql": "SELECT 1", "limit": "5"},
        {"sql": "SELECT 1", "limit": True},
        {"sql": "SELECT 1", "limit": 1.5},
    ):
        resp = _post_json(b, "/laceleaf/query", bad)
        assert resp.status == 400 and json.loads(resp.to_bytes())["error"]["code"] == "invalid_argument"

    # Non-SELECT and multi-statement -> 400
    for bad_sql in (
        "DROP TABLE items",
        "CREATE TABLE evil AS SELECT 1",
        "SELECT 1; SELECT 2",
        "SET enable_external_access = true",
    ):
        resp = _post_json(b, "/laceleaf/query", {"sql": bad_sql})
        assert resp.status == 400 and json.loads(resp.to_bytes())["error"]["code"] in ("read_only", "invalid_sql")

    # Missing relation -> 400; >64 KiB request (large params array) -> 200; oversized response (>8 MiB) -> 413
    assert _post_json(b, "/laceleaf/query", {"sql": "SELECT * FROM no_such_table"}).status == 400
    large_refs = [f"docs:{i}.0" for i in range(6000)]
    large_query = {"sql": "SELECT len(?) AS n", "params": [large_refs]}
    assert len(json.dumps(large_query).encode("utf-8")) > 65_536
    r_large_q = _post_json(b, "/laceleaf/query", large_query)
    assert r_large_q.status == 200 and json.loads(r_large_q.to_bytes())["rows"] == [[len(large_refs)]]
    assert _post_json(b, "/laceleaf/query", {"sql": "SELECT repeat('x', 100000) FROM range(100)"}).status == 413

    # GET/HEAD -> 405
    for m in ("GET", "HEAD"):
        r405 = dispatch(b, m, "/laceleaf/query")
        assert r405 is not None and r405.status == 405 and _hdrs(r405)["allow"] == "POST"


def test_query_route_timeout_interrupt(b: laceleaf.Bucket) -> None:
    t0 = time.monotonic()
    resp = _post_json(
        b,
        "/laceleaf/query",
        {"sql": "SELECT count(*) FROM range(100000000) a, range(100) b"},
        query_timeout=0.1,
    )
    elapsed = time.monotonic() - t0
    assert resp.status == 504
    assert elapsed < 3.0
    assert json.loads(resp.to_bytes())["error"]["code"] == "query_timeout"

    # Bucket remains healthy for subsequent queries
    ok = _post_json(b, "/laceleaf/query", {"sql": "SELECT 42 AS answer"})
    assert ok.status == 200
    assert json.loads(ok.to_bytes())["rows"] == [[42]]


def test_query_route_offline_isolation_and_blobs_dir_clamp(tmp_path: Path, b: laceleaf.Bucket) -> None:
    src = tmp_path / "docs"
    src.mkdir()
    copied_txt = src / "copied.txt"
    copied_txt.write_text("hello world", encoding="utf-8")
    linked_txt = src / "linked.txt"
    linked_txt.write_text("linked text!", encoding="utf-8")
    b.add_files("copied_docs", [copied_txt], root=src, copy=True)
    b.add_files("linked_docs", [linked_txt], root=src, copy=False)

    assert b.offline is False

    # read_text('/etc/passwd') is blocked by offline=True external access lockdown
    r_rt = _post_json(b, "/laceleaf/query", {"sql": "SELECT * FROM read_text('/etc/passwd')"})
    assert r_rt.status == 400
    assert json.loads(r_rt.to_bytes())["error"]["code"] == "invalid_sql"

    # laceleaf_text_chars('/etc/passwd') and relative traversal are blocked by blobs_dir clamp
    for escape_path in ("/etc/passwd", "../../../../etc/passwd", "../catalog.sqlite3", ".."):
        r_tc = _post_json(
            b,
            "/laceleaf/query",
            {"sql": "SELECT laceleaf_text_chars(?) AS n", "params": [escape_path]},
        )
        assert r_tc.status == 400, f"expected 400 for {escape_path!r}, got {r_tc.status}"

    # Legitimate bucket blobs (both copy=True and copy=False) still work with laceleaf_text_chars
    r_ok_copied = _post_json(b, "/laceleaf/query", {"sql": "SELECT laceleaf_text_chars(blob) FROM copied_docs"})
    assert r_ok_copied.status == 200
    assert json.loads(r_ok_copied.to_bytes())["rows"] == [[len("hello world")]]

    r_ok_linked = _post_json(b, "/laceleaf/query", {"sql": "SELECT laceleaf_text_chars(blob) FROM linked_docs"})
    assert r_ok_linked.status == 200
    assert json.loads(r_ok_linked.to_bytes())["rows"] == [[len("linked text!")]]

    # Default bucket handle was NOT mutated to offline=True
    assert b.offline is False
    assert b.sql("SELECT file FROM copied_docs").fetchall() == [("copied.txt",)]


def test_query_route_with_attached_file_edition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    url = (tmp_path / "remote").as_uri()
    with laceleaf.open(tmp_path / "upstream", create=True) as up:
        up.add_table(
            "vendors",
            [{"id": 1, "vendor": "Acme", "amount": 100}, {"id": 2, "vendor": "Birch", "amount": 250}],
            key="id",
        )
        up.publish(url)

    with laceleaf.open(tmp_path / "local", create=True) as local:
        local.add_table("notes", [{"id": 1, "vendor": "Acme", "flag": "ok"}], key="id")
        local.attach("up", url)

        # Query attached file:// edition directly AND joined with local table over /laceleaf/query
        r1 = _post_json(local, "/laceleaf/query", {"sql": "SELECT vendor, amount FROM up.vendors ORDER BY id"})
        assert r1.status == 200
        assert json.loads(r1.to_bytes())["rows"] == [["Acme", 100], ["Birch", 250]]

        r_join = _post_json(
            local,
            "/laceleaf/query",
            {"sql": "SELECT n.vendor, v.amount, n.flag FROM notes n JOIN up.vendors v USING (vendor)"},
        )
        assert r_join.status == 200
        assert json.loads(r_join.to_bytes())["rows"] == [["Acme", 100, "ok"]]

        # External file access outside allowed dirs is STILL blocked
        r_blocked = _post_json(local, "/laceleaf/query", {"sql": "SELECT * FROM read_text('/etc/passwd')"})
        assert r_blocked.status == 400


def test_table_rows_route_crud_partial_and_conflicts(b: laceleaf.Bucket) -> None:
    # 1. Creating new table requires key; create with key="id"
    assert _post_json(b, "/laceleaf/tables/triage/rows", {"rows": [{"id": 1, "note": "a"}]}).status == 400
    r_create = _post_json(
        b,
        "/laceleaf/tables/triage/rows",
        {"key": "id", "rows": [{"id": 1, "note": "first", "score": 5}, {"id": 2, "note": "second", "score": 8}]},
    )
    assert r_create.status == 200 and _hdrs(r_create)["cache-control"] == "no-store"
    assert json.loads(r_create.to_bytes()) == {
        "added": 2,
        "changed": 0,
        "unchanged": 0,
        "removed": 0,
        "conflicts": [],
        "revision": b.revision,
    }
    rev_after_create = b.revision

    # 2. Idempotent no-op upsert does NOT bump revision
    r_noop = _post_json(b, "/laceleaf/tables/triage/rows", {"rows": [{"id": 1, "note": "first", "score": 5}]})
    d_noop = json.loads(r_noop.to_bytes())
    assert r_noop.status == 200 and d_noop["unchanged"] == 1 and d_noop["revision"] == rev_after_create == b.revision

    # 3. Partial merge preserves omitted columns without passing key
    r_partial = _post_json(
        b, "/laceleaf/tables/triage/rows", {"rows": [{"id": 1, "note": "updated"}], "partial": True}
    )
    assert r_partial.status == 200 and json.loads(r_partial.to_bytes())["changed"] == 1
    row1 = b["triage"].filter("id = 1").rows()[0]
    assert row1["note"] == "updated" and row1["score"] == 5

    # 4. expected_unit_refs matching -> 200; stale upsert/delete -> 409 with zero mutation
    current_ref1 = row1["unit_ref"]
    r_ok_cas = _post_json(
        b,
        "/laceleaf/tables/triage/rows",
        {"rows": [{"id": 1, "note": "cas-ok", "score": 9}], "expected_unit_refs": {"1": current_ref1}},
    )
    assert r_ok_cas.status == 200 and json.loads(r_ok_cas.to_bytes())["changed"] == 1
    rev_before_conflict = b.revision

    r_conf_up = _post_json(
        b,
        "/laceleaf/tables/triage/rows",
        {"rows": [{"id": 1, "note": "stale", "score": 0}], "expected_unit_refs": {"1": current_ref1}},
    )
    d_conf = json.loads(r_conf_up.to_bytes())
    assert r_conf_up.status == 409 and d_conf["conflicts"] == [1] and d_conf["error"]["code"] == "conflict"
    assert d_conf["revision"] == rev_before_conflict == b.revision
    assert b["triage"].filter("id = 1").rows()[0]["note"] == "cas-ok"

    r_conf_del = _post_json(
        b, "/laceleaf/tables/triage/rows", {"delete_keys": [1], "expected_unit_refs": {"1": current_ref1}}
    )
    assert r_conf_del.status == 409 and json.loads(r_conf_del.to_bytes())["conflicts"] == [1]
    assert b.revision == rev_before_conflict

    # 5. Delete-only + combined rows & delete_keys + composite keys
    latest_ref1 = b["triage"].filter("id = 1").rows()[0]["unit_ref"]
    r_del = _post_json(b, "/laceleaf/tables/triage/rows", {"delete_keys": [1], "expected_unit_refs": {"1": latest_ref1}})
    assert r_del.status == 200 and json.loads(r_del.to_bytes())["removed"] == 1

    r_combo = _post_json(
        b, "/laceleaf/tables/triage/rows", {"rows": [{"id": 3, "note": "third", "score": 10}], "delete_keys": [2]}
    )
    d_combo = json.loads(r_combo.to_bytes())
    assert r_combo.status == 200 and d_combo["added"] == 1 and d_combo["removed"] == 1
    assert [r["id"] for r in b["triage"].rows()] == [3]

    r_comp = _post_json(
        b,
        "/laceleaf/tables/fixes/rows",
        {"key": ["file", "field"], "rows": [{"file": "a.pdf", "field": "amount", "val": "100"}]},
    )
    assert r_comp.status == 200
    fix_ref = b["fixes"].rows()[0]["unit_ref"]
    r_comp_del = _post_json(
        b,
        "/laceleaf/tables/fixes/rows",
        {"delete_keys": [["a.pdf", "amount"]], "expected_unit_refs": {json.dumps(["a.pdf", "amount"]): fix_ref}},
    )
    assert r_comp_del.status == 200 and json.loads(r_comp_del.to_bytes())["removed"] == 1


def test_table_rows_route_guards_readonly_and_busy(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    b.add_table("triage", [{"id": 1, "note": "first", "score": 5}], key="id")

    # Reject mode="replace" and > 500 ops
    assert _post_json(b, "/laceleaf/tables/triage/rows", {"rows": [{"id": 9, "note": "x", "score": 1}], "mode": "replace"}).status == 400
    assert _post_json(
        b, "/laceleaf/tables/triage/rows", {"rows": [{"id": i, "note": "x", "score": 1} for i in range(501)]}
    ).status == 400

    # Reject internal / protected names -> 403
    for bad_name in ("_laceleaf_citations", "_laceleaf_attachments", "_files__files", "_private", "proj._secret", "citations"):
        r_int = _post_json(b, f"/laceleaf/tables/{bad_name}/rows", {"rows": [{"id": 1}], "key": "id"})
        assert r_int.status == 403, f"expected 403 for {bad_name!r}, got {r_int.status}"

    # Reject views and file collections -> 409 policy_violation
    b.save_view("v_triage", "SELECT * FROM triage")
    r_view = _post_json(b, "/laceleaf/tables/v_triage/rows", {"rows": [{"id": 4, "note": "x", "score": 1}]})
    assert r_view.status == 409 and json.loads(r_view.to_bytes())["error"]["code"] == "policy_violation"

    txt = tmp_path / "f.txt"
    txt.write_text("hi", encoding="utf-8")
    b.add_files("docs", [txt], root=tmp_path)
    assert _post_json(b, "/laceleaf/tables/docs/rows", {"rows": [{"file": "x.txt"}]}).status == 409

    # Read-only snapshot bucket -> 403 read_only
    b.snapshot("ro")
    with laceleaf.open(b.path, snapshot="ro") as ro:
        r_ro = _post_json(ro, "/laceleaf/tables/triage/rows", {"rows": [{"id": 99, "note": "nope", "score": 0}]})
        assert r_ro.status == 403 and json.loads(r_ro.to_bytes())["error"]["code"] == "read_only"

    # SQLite locked/busy -> 503 with Retry-After: 1
    def _raise_locked(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(b.core.catalog, "write", _raise_locked)
    r_busy = _post_json(b, "/laceleaf/tables/triage/rows", {"rows": [{"id": 99, "note": "busy", "score": 0}]})
    assert r_busy.status == 503 and _hdrs(r_busy)["retry-after"] == "1"

    # GET -> 405
    r405 = dispatch(b, "GET", "/laceleaf/tables/triage/rows")
    assert r405 is not None and r405.status == 405 and _hdrs(r405)["allow"] == "POST"


def test_post_csrf_guard_direct(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")

    for path, body in (
        ("/laceleaf/query", b'{"sql":"SELECT 1"}'),
        ("/laceleaf/tables/items/rows", b'{"rows":[{"id":2,"name":"Birch"}]}'),
    ):
        assert dispatch(b, "POST", path, body=body).status == 415  # type: ignore[union-attr]
        assert dispatch(b, "POST", path, headers={"Content-Type": "text/plain"}, body=body).status == 415  # type: ignore[union-attr]

        for sfs in ("cross-site", "same-site"):
            r = dispatch(b, "POST", path, headers={"Content-Type": "application/json", "Sec-Fetch-Site": sfs}, body=body)
            assert r is not None and r.status == 403

        for origin, host in (
            ("http://evil.example", "127.0.0.1:8000"),
            ("null", "127.0.0.1:8000"),
            ("http://127.0.0.1:8000", ""),
        ):
            hdrs = {"Content-Type": "application/json", "Origin": origin}
            if host:
                hdrs["Host"] = host
            r = dispatch(b, "POST", path, headers=hdrs, body=body)
            assert r is not None and r.status == 403

        r_ok = dispatch(
            b,
            "POST",
            path,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Sec-Fetch-Site": "same-origin",
                "Origin": "http://LOCALHOST:8000",
                "Host": "localhost:8000",
            },
            body=body,
        )
        assert r_ok is not None and r_ok.status == 200


def test_post_adapter_threading_http_server(b: laceleaf.Bucket) -> None:
    from http.server import ThreadingHTTPServer

    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not handle_http(self, b):
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if handle_http(self, b):
                return
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/laceleaf/revision")
            r = conn.getresponse()
            assert r.status == 200
            rev = json.loads(r.read())["revision"]

            q_body = json.dumps({"sql": "SELECT id, name FROM items ORDER BY id"}).encode()
            conn.request("POST", "/laceleaf/query", body=q_body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            assert r.status == 200 and json.loads(r.read())["rows"] == [[1, "Acme"]]

            conn.request(
                "POST",
                "/laceleaf/query",
                body=q_body,
                headers={"Content-Type": "application/json", "Origin": "http://evil.example"},
            )
            r = conn.getresponse()
            assert r.status == 403 and r.read()

            m_body = json.dumps({"rows": [{"id": 2, "name": "Cobalt"}]}).encode()
            conn.request(
                "POST",
                "/laceleaf/tables/items/rows",
                body=m_body,
                headers={
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                },
            )
            r = conn.getresponse()
            d = json.loads(r.read())
            assert r.status == 200 and d["added"] == 1 and d["revision"] > rev

            conn.request("POST", "/app/echo", body=b"untouched", headers={"Content-Type": "text/plain"})
            r = conn.getresponse()
            assert r.status == 200 and r.read() == b"untouched"
        finally:
            conn.close()

        large_text = "x" * 1_260_000
        big_row_body = json.dumps({"rows": [{"id": 3, "name": large_text}]}).encode("utf-8")
        assert len(big_row_body) > 1_048_576
        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn2.request("POST", "/laceleaf/tables/items/rows", body=big_row_body, headers={"Content-Type": "application/json"})
            r = conn2.getresponse()
            assert r.status == 200 and json.loads(r.read())["added"] == 1
        finally:
            conn2.close()
        assert b["items"].filter("id = 3").rows()[0]["name"] == large_text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_post_adapter_wsgi(b: laceleaf.Bucket) -> None:
    import io

    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")
    _populate_reviewable_layer(b)

    def wsgi_fallback(environ: Any, start_response: Any) -> list[bytes]:
        raw = environ["wsgi.input"].read()
        start_response("200 OK", [("Content-Type", "application/octet-stream")])
        return [raw]

    w_app = wsgi_app(b, fallback=wsgi_fallback)

    def wsgi_call(
        method: str, path: str, body: bytes = b"", extra: dict[str, Any] | None = None, include_cl: bool = True
    ) -> tuple[str, bytes]:
        captured: list[str] = []
        environ: dict[str, Any] = {
            "REQUEST_METHOD": method,
            "PATH_INFO": path,
            "QUERY_STRING": "",
            "wsgi.input": io.BytesIO(body),
            **(extra or {}),
        }
        if include_cl and body:
            environ.setdefault("CONTENT_LENGTH", str(len(body)))
        res = b"".join(w_app(environ, lambda s, _h: captured.append(s)))
        return captured[0], res

    st, out = wsgi_call(
        "POST",
        "/laceleaf/query",
        b'{"sql":"SELECT count(*) FROM items"}',
        {"CONTENT_TYPE": "application/json", "HTTP_HOST": "app.local", "HTTP_ORIGIN": "http://app.local"},
    )
    assert st == "200 OK" and json.loads(out)["rows"] == [[1]]

    st, _ = wsgi_call(
        "POST",
        "/laceleaf/query",
        b'{"sql":"SELECT 1"}',
        {"CONTENT_TYPE": "application/json", "HTTP_HOST": "app.local", "HTTP_ORIGIN": "http://evil.local"},
    )
    assert st == "403 Forbidden"

    large_text = "w" * 1_260_000
    big_row_body = json.dumps({"rows": [{"id": 2, "name": large_text}]}).encode("utf-8")
    assert len(big_row_body) > 1_048_576
    st, out = wsgi_call(
        "POST",
        "/laceleaf/tables/items/rows",
        big_row_body,
        {"CONTENT_TYPE": "application/json", "wsgi.input_terminated": True},
        include_cl=False,
    )
    assert st == "200 OK" and json.loads(out)["added"] == 1
    assert b["items"].filter("id = 2").rows()[0]["name"] == large_text

    big_rev_body = json.dumps({"layer": "ex", "target": "src:1.0", "verdict": "correct", "note": large_text}).encode("utf-8")
    assert len(big_rev_body) > 1_048_576
    st, out = wsgi_call("POST", "/laceleaf/reviews", big_rev_body, {"CONTENT_TYPE": "application/json"})
    assert st == "200 OK"
    rev_id = json.loads(out)["review_id"]
    assert b.sql("SELECT note FROM ex_reviews WHERE review_id = ?", [rev_id]).fetchall() == [(large_text,)]

    st, out = wsgi_call("POST", "/other/post", b"keep-me", {"CONTENT_TYPE": "text/plain"})
    assert st == "200 OK" and out == b"keep-me"

    # Without CONTENT_LENGTH and without wsgi.input_terminated, wsgi.input.read() must NOT be called
    class _UnreadableInput:
        def read(self, *_args: Any, **_kwargs: Any) -> bytes:
            raise AssertionError("wsgi.input.read() must not be called without CONTENT_LENGTH or wsgi.input_terminated")

    st_te, out_te = wsgi_call(
        "POST",
        "/laceleaf/query",
        extra={
            "CONTENT_TYPE": "application/json",
            "HTTP_TRANSFER_ENCODING": "chunked",
            "wsgi.input": _UnreadableInput(),
        },
        include_cl=False,
    )
    assert st_te.startswith("411 ") and json.loads(out_te)["error"]["code"] == "length_required"

    st_empty, out_empty = wsgi_call(
        "POST",
        "/laceleaf/query",
        extra={"CONTENT_TYPE": "application/json", "wsgi.input": _UnreadableInput()},
        include_cl=False,
    )
    assert st_empty.startswith("400 ") and json.loads(out_empty)["error"]["code"] == "invalid_argument"

    for bad_cl in ("abc", "-1"):
        st_bad, out_bad = wsgi_call(
            "POST",
            "/laceleaf/tables/items/rows",
            extra={"CONTENT_TYPE": "application/json", "CONTENT_LENGTH": bad_cl, "wsgi.input": _UnreadableInput()},
            include_cl=False,
        )
        assert st_bad.startswith("400 ") and json.loads(out_bad)["error"]["code"] == "invalid_argument"


def test_post_adapter_asgi(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")
    _populate_reviewable_layer(b)

    async def asgi_fallback(scope: Any, receive: Any, send: Any) -> None:
        msg = await receive()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": msg["body"], "more_body": False})

    a_app = asgi_app(b, fallback=asgi_fallback)

    async def _append_async(events: list[dict[str, Any]], ev: dict[str, Any]) -> None:
        events.append(dict(ev))

    async def asgi_call(
        method: str, path: str, chunks: list[bytes], headers: list[tuple[bytes, bytes]]
    ) -> tuple[int, bytes]:
        events: list[dict[str, Any]] = []
        idx = 0

        async def receive() -> dict[str, Any]:
            nonlocal idx
            if idx < len(chunks):
                c = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": c, "more_body": idx < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        await a_app(
            {"type": "http", "method": method, "path": path, "query_string": b"", "headers": headers},
            receive,
            lambda ev: _append_async(events, ev),
        )
        return int(events[0]["status"]), b"".join(ev["body"] for ev in events[1:])

    async def run_asgi() -> None:
        raw = json.dumps({"rows": [{"id": 2, "name": "Delta"}]}).encode()
        st_a, out_a = await asgi_call(
            "POST",
            "/laceleaf/tables/items/rows",
            [raw[:10], raw[10:]],
            [(b"content-type", b"application/json"), (b"sec-fetch-site", b"same-origin")],
        )
        assert st_a == 200 and json.loads(out_a)["added"] == 1

        st_a, out_a = await asgi_call(
            "POST", "/laceleaf/query", [b'{"sql":"SELECT count(*) FROM items"}'], [(b"content-type", b"application/json")]
        )
        assert st_a == 200 and json.loads(out_a)["rows"] == [[2]]

        st_a, _ = await asgi_call(
            "POST",
            "/laceleaf/query",
            [b'{"sql":"SELECT 1"}'],
            [(b"content-type", b"application/json"), (b"sec-fetch-site", b"cross-site")],
        )
        assert st_a == 403

        large_text = "a" * 1_260_000
        big_rows = json.dumps({"rows": [{"id": 3, "name": large_text}]}).encode("utf-8")
        assert len(big_rows) > 1_048_576
        mid = len(big_rows) // 2
        st_a, out_a = await asgi_call(
            "POST", "/laceleaf/tables/items/rows", [big_rows[:mid], big_rows[mid:]], [(b"content-type", b"application/json")]
        )
        assert st_a == 200 and json.loads(out_a)["added"] == 1
        assert b["items"].filter("id = 3").rows()[0]["name"] == large_text

        big_rev = json.dumps({"layer": "ex", "target": "src:1.0", "verdict": "correct", "note": large_text}).encode("utf-8")
        assert len(big_rev) > 1_048_576
        mid_r = len(big_rev) // 2
        st_a, out_a = await asgi_call(
            "POST", "/laceleaf/reviews", [big_rev[:mid_r], big_rev[mid_r:]], [(b"content-type", b"application/json")]
        )
        assert st_a == 200
        rev_id = json.loads(out_a)["review_id"]
        assert b.sql("SELECT note FROM ex_reviews WHERE review_id = ?", [rev_id]).fetchall() == [(large_text,)]

        for bad_cl in (b"nope", b"-1"):
            st_bad, out_bad = await asgi_call(
                "POST",
                "/laceleaf/tables/items/rows",
                [b"{}"],
                [(b"content-type", b"application/json"), (b"content-length", bad_cl)],
            )
            assert st_bad == 400 and json.loads(out_bad)["error"]["code"] == "invalid_argument"

        # Client disconnect while streaming request body exits cleanly without sending a response.
        disc_events: list[dict[str, Any]] = []

        async def receive_disconnect() -> dict[str, Any]:
            return {"type": "http.disconnect"}

        await a_app(
            {
                "type": "http",
                "method": "POST",
                "path": "/laceleaf/tables/items/rows",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            },
            receive_disconnect,
            lambda ev: _append_async(disc_events, ev),
        )
        assert disc_events == []

        st_a, out_a = await asgi_call("POST", "/outside", [b"asgi-body"], [(b"content-type", b"text/plain")])
        assert st_a == 200 and out_a == b"asgi-body"

    asyncio.run(run_asgi())


def test_post_origin_port_normalization_and_malformed_origin(b: laceleaf.Bucket) -> None:
    body = b'{"sql":"SELECT 1"}'
    for origin, host in (
        ("https://example.com", "example.com:443"),
        ("https://example.com:443", "example.com"),
        ("http://[::1]", "[::1]:80"),
        ("http://127.0.0.1:80", "127.0.0.1"),
    ):
        r = dispatch(b, "POST", "/laceleaf/query", headers={"Content-Type": "application/json", "Origin": origin, "Host": host}, body=body)
        assert r is not None and r.status == 200, f"expected 200 for Origin={origin!r} Host={host!r}"

    for origin, host in (
        ("http://127.0.0.1:8765/path", "127.0.0.1:8765"),
        ("http://127.0.0.1:8765/", "127.0.0.1:8765"),
        ("http://user@127.0.0.1:8765", "127.0.0.1:8765"),
        ("http://127.0.0.1:8765?q=1", "127.0.0.1:8765"),
        ("http://127.0.0.1:8765#frag", "127.0.0.1:8765"),
        ("http://127.0.0.1:99999", "127.0.0.1:99999"),
        ("https://example.com", "example.com:80"),
        ("http://127.0.0.1:8765", "127.0.0.1:8765/bad"),
    ):
        r = dispatch(b, "POST", "/laceleaf/query", headers={"Content-Type": "application/json", "Origin": origin, "Host": host}, body=body)
        assert r is not None and r.status == 403, f"expected 403 for Origin={origin!r} Host={host!r}"


def test_table_rows_key_mismatch_keyless_delete_and_nested_composite_keys(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")
    b.add_table("log", [{"id": 1, "msg": "hi"}])  # keyless
    b.add_table("fixes", [{"file": "a.pdf", "field": "amount", "val": "100"}], key=["file", "field"])

    # delete_keys with mismatched key -> 400 key_differs (does not silently delete)
    r_mismatch = _post_json(b, "/laceleaf/tables/items/rows", {"delete_keys": [1], "key": "name"})
    assert r_mismatch.status == 400 and json.loads(r_mismatch.to_bytes())["error"]["code"] == "key_differs"
    assert len(b["items"].rows()) == 1

    # keyless table delete_keys / expected_unit_refs with key -> 400 invalid_argument
    r_keyless_del = _post_json(b, "/laceleaf/tables/log/rows", {"delete_keys": [1], "key": "id"})
    assert r_keyless_del.status == 400 and json.loads(r_keyless_del.to_bytes())["error"]["code"] == "invalid_argument"
    r_keyless_cas = _post_json(b, "/laceleaf/tables/log/rows", {"expected_unit_refs": {"1": "log:1.0"}, "key": "id"})
    assert r_keyless_cas.status == 400 and json.loads(r_keyless_cas.to_bytes())["error"]["code"] == "invalid_argument"

    # Nested list/dict inside composite delete_keys and expected_unit_refs -> 400 (never 500 TypeError)
    for bad_payload in (
        {"delete_keys": [[["a.pdf"], "amount"]]},
        {"delete_keys": [[{"file": "a.pdf"}, "amount"]]},
        {"rows": [{"file": "a.pdf", "field": "amount", "val": "200"}], "expected_unit_refs": {json.dumps([["a.pdf"], "amount"]): "fixes:1.0"}},
        {"rows": [{"file": "a.pdf", "field": "amount", "val": "200"}], "expected_unit_refs": [[[{"x": 1}, "amount"], "fixes:1.0"]]},
    ):
        r_bad = _post_json(b, "/laceleaf/tables/fixes/rows", bad_payload)
        assert r_bad.status == 400 and json.loads(r_bad.to_bytes())["error"]["code"] == "invalid_argument"

    # Duplicate normalized keys in expected_unit_refs (pair-list and JSON-object forms) -> 400 with zero mutation
    current_ref = b["items"].filter("id = 1").rows()[0]["unit_ref"]
    rev_before = b.revision
    for dup_expected in (
        [[1, "items:999.0"], [1, current_ref]],
        {"1": "items:999.0", "01": current_ref},
    ):
        r_dup = _post_json(
            b,
            "/laceleaf/tables/items/rows",
            {"rows": [{"id": 1, "name": "Bypassed"}], "expected_unit_refs": dup_expected},
        )
        assert r_dup.status == 400 and json.loads(r_dup.to_bytes())["error"]["code"] == "invalid_argument"
    assert b.revision == rev_before
    assert b["items"].filter("id = 1").rows()[0]["name"] == "Acme"


def test_large_post_and_protocol_errors_http_server(b: laceleaf.Bucket) -> None:
    import contextlib
    from http.server import ThreadingHTTPServer

    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")
    _populate_reviewable_layer(b)
    close_flags: list[tuple[str, bool]] = []

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            handle_http(self, b)

        def do_POST(self) -> None:
            handle_http(self, b)
            close_flags.append(
                (self.headers.get("Content-Length") or self.headers.get("Transfer-Encoding") or "", self.close_connection)
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    large_text = "h" * 1_260_000
    body_rows = json.dumps({"rows": [{"id": 2, "name": large_text}]}).encode("utf-8")
    body_rev = json.dumps({"layer": "ex", "target": "src:1.0", "verdict": "correct", "note": large_text}).encode("utf-8")
    assert len(body_rows) > 1_048_576 and len(body_rev) > 1_048_576
    try:
        # 1. >1 MiB table rows & reviews POST succeed and keep keep-alive connection clean.
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request("POST", "/laceleaf/tables/items/rows", body=body_rows, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            assert r.status == 200 and json.loads(r.read())["added"] == 1 and (r.getheader("Connection") or "").lower() != "close"
            conn.request("GET", "/laceleaf/revision")
            r_next = conn.getresponse()
            assert r_next.status == 200 and json.loads(r_next.read())["revision"] == b.revision
            conn.request("POST", "/laceleaf/reviews", body=body_rev, headers={"Content-Type": "application/json"})
            r_rev = conn.getresponse()
            assert (
                r_rev.status == 200
                and isinstance(json.loads(r_rev.read())["review_id"], int)
                and (r_rev.getheader("Connection") or "").lower() != "close"
            )

        # 2. Invalid and negative Content-Length -> 400 with Connection: close + close_connection=True.
        for bad_cl in ("not-a-number", "-5"):
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn_bad:
                conn_bad.putrequest("POST", "/laceleaf/tables/items/rows")
                conn_bad.putheader("Content-Type", "application/json")
                conn_bad.putheader("Content-Length", bad_cl)
                conn_bad.endheaders()
                r_bad = conn_bad.getresponse()
                assert (
                    r_bad.status == 400
                    and json.loads(r_bad.read())["error"]["code"] == "invalid_argument"
                    and (r_bad.getheader("Connection") or "").lower() == "close"
                )

        # 3. Transfer-Encoding: chunked -> 411 with Connection: close + close_connection=True.
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn_411:
            conn_411.putrequest("POST", "/laceleaf/query")
            conn_411.putheader("Content-Type", "application/json")
            conn_411.putheader("Transfer-Encoding", "chunked")
            conn_411.endheaders()
            conn_411.send(b"0\r\n\r\n")
            r_411 = conn_411.getresponse()
            assert r_411.status == 411 and json.loads(r_411.read())["error"]["code"] == "length_required"
            assert (r_411.getheader("Connection") or "").lower() == "close"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert close_flags == [
        (str(len(body_rows)), False),
        (str(len(body_rev)), False),
        ("not-a-number", True),
        ("-5", True),
        ("chunked", True),
    ]
    assert b["items"].filter("id = 2").rows()[0]["name"] == large_text


def test_large_post_wsgi_live_server(b: laceleaf.Bucket) -> None:
    from wsgiref.simple_server import WSGIRequestHandler, make_server

    b.add_table("items", [{"id": 1, "name": "Acme"}], key="id")
    _populate_reviewable_layer(b)

    class QuietWSGIHandler(WSGIRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    wsgi_srv = make_server("127.0.0.1", 0, wsgi_app(b), handler_class=QuietWSGIHandler)
    wsgi_port = wsgi_srv.server_address[1]
    wsgi_thread = threading.Thread(target=wsgi_srv.serve_forever, daemon=True)
    wsgi_thread.start()
    large_text = "w" * 1_260_000
    body_rows = json.dumps({"rows": [{"id": 2, "name": large_text}]}).encode("utf-8")
    body_rev = json.dumps({"layer": "ex", "target": "src:1.0", "verdict": "correct", "note": large_text}).encode("utf-8")
    assert len(body_rows) > 1_048_576 and len(body_rev) > 1_048_576
    try:
        conn_w = http.client.HTTPConnection("127.0.0.1", wsgi_port, timeout=5)
        try:
            conn_w.request("POST", "/laceleaf/tables/items/rows", body=body_rows, headers={"Content-Type": "application/json"})
            r_w = conn_w.getresponse()
            assert r_w.status == 200 and json.loads(r_w.read())["added"] == 1
        finally:
            conn_w.close()

        conn_r = http.client.HTTPConnection("127.0.0.1", wsgi_port, timeout=5)
        try:
            conn_r.request("POST", "/laceleaf/reviews", body=body_rev, headers={"Content-Type": "application/json"})
            r_r = conn_r.getresponse()
            d_r = json.loads(r_r.read())
            assert r_r.status == 200 and isinstance(d_r["review_id"], int)
        finally:
            conn_r.close()
    finally:
        wsgi_srv.shutdown()
        wsgi_srv.server_close()
        wsgi_thread.join(timeout=5)

    assert b["items"].filter("id = 2").rows()[0]["name"] == large_text
    assert b.sql("SELECT note FROM ex_reviews WHERE review_id = ?", [d_r["review_id"]]).fetchall() == [(large_text,)]


def test_premature_eof_short_body_rejected_before_dispatch(b: laceleaf.Bucket) -> None:
    import io
    import socket
    from http.server import ThreadingHTTPServer

    payload = json.dumps({"key": "id", "rows": [{"id": 1, "note": "hi"}]}).encode("utf-8")
    rev_before = b.revision

    # 1. WSGI rejects premature EOF with 400 before dispatching (table not created, revision unchanged).
    captured: list[str] = []
    out = b"".join(
        wsgi_app(b)(
            {
                "REQUEST_METHOD": "POST",
                "PATH_INFO": "/laceleaf/tables/notes/rows",
                "QUERY_STRING": "",
                "CONTENT_TYPE": "application/json",
                "CONTENT_LENGTH": str(len(payload) + 5),
                "wsgi.input": io.BytesIO(payload),
            },
            lambda s, _h: captured.append(s),
        )
    )
    assert captured[0].startswith("400 ") and json.loads(out)["error"]["code"] == "invalid_argument"
    assert "notes" not in b.names() and b.revision == rev_before

    # 2. handle_http rejects premature EOF with 400 + Connection: close + close_connection=True before dispatching.
    close_flags: list[bool] = []

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            handle_http(self, b)
            close_flags.append(self.close_connection)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        raw_req = (
            f"POST /laceleaf/tables/notes/rows HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload) + 5}\r\n"
            f"\r\n"
        ).encode("ascii") + payload
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(raw_req)
            sock.shutdown(socket.SHUT_WR)
            chunks: list[bytes] = []
            while chunk := sock.recv(4096):
                chunks.append(chunk)
        head, _, body_bytes = b"".join(chunks).partition(b"\r\n\r\n")
        head_text = head.decode("latin-1")
        assert head_text.startswith("HTTP/1.1 400 ")
        assert "connection: close" in head_text.lower()
        assert json.loads(body_bytes)["error"]["code"] == "invalid_argument"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert close_flags == [True]
    assert "notes" not in b.names() and b.revision == rev_before


# ---------------------------------------------------------------------------
# POST <prefix>/reviews route & managed review table write protection
# ---------------------------------------------------------------------------


def _populate_reviewable_layer(b: laceleaf.Bucket) -> dict[str, str]:
    b.add_table("src", [{"id": 1, "t": "ann bob"}, {"id": 2, "t": "cat"}, {"id": 3, "t": ""}], key="id")

    def extract_people(row: dict[str, Any]) -> list[dict[str, str]]:
        return [{"name": w, "role": "staff"} for w in row["t"].split()]

    b.run(extract_people, over="src", into="ex", columns={"name": str, "role": str})
    return {str(r["name"]): str(r["unit_ref"]) for r in b["ex"].rows()}


def test_reviews_route_happy_path_and_query_visibility(b: laceleaf.Bucket) -> None:
    items = _populate_reviewable_layer(b)
    sample_name = b.review_sample("ex", 3, seed=0, name="audit-1")

    # 1. Item review with aspect, note, reviewer, sample -> 200, review_id, revision bump, no-store
    rev0 = b.revision
    r1 = _post_json(
        b,
        "/laceleaf/reviews",
        {
            "layer": "ex",
            "target": items["cat"],
            "verdict": "correct",
            "aspect": "name",
            "note": "verified spelling",
            "reviewer": "ana",
            "sample": sample_name,
        },
    )
    assert r1.status == 200
    assert _hdrs(r1)["cache-control"] == "no-store"
    d1 = json.loads(r1.to_bytes())
    assert isinstance(d1["review_id"], int) and d1["review_id"] >= 1
    assert d1["revision"] == b.revision and d1["revision"] > rev0

    # Immediate visibility via POST /laceleaf/query on both ex_reviews and reviews on the same Bucket instance
    q_view = _post_json(
        b,
        "/laceleaf/query",
        {"sql": "SELECT review_id, unit, item, aspect, reviewer, verdict, note, sample, match, outcome FROM ex_reviews"},
    )
    assert q_view.status == 200
    assert json.loads(q_view.to_bytes())["rows"] == [
        [d1["review_id"], "src:2.0", items["cat"], "name", "ana", "correct", "verified spelling", sample_name, "current", "correct"]
    ]
    q_raw = _post_json(b, "/laceleaf/query", {"sql": "SELECT count(*) FROM reviews"})
    assert q_raw.status == 200 and json.loads(q_raw.to_bytes())["rows"] == [[1]]

    # 2. Unit review (including nothing_found unit) with defaults omitted and sample=None explicit
    rev1 = b.revision
    r2 = _post_json(
        b,
        "/laceleaf/reviews",
        {"layer": "ex", "target": "src:3.0", "verdict": "incorrect", "sample": None},
    )
    assert r2.status == 200 and _hdrs(r2)["cache-control"] == "no-store"
    d2 = json.loads(r2.to_bytes())
    assert d2["review_id"] > d1["review_id"] and d2["revision"] == b.revision > rev1

    # 3. Clearing withdraws the earlier verdict in ex_reviews while preserving history in reviews
    rev2 = b.revision
    r3 = _post_json(
        b,
        "/laceleaf/reviews",
        {"layer": "ex", "target": items["cat"], "verdict": "cleared", "aspect": "name", "reviewer": "ana"},
    )
    assert r3.status == 200 and _hdrs(r3)["cache-control"] == "no-store"
    d3 = json.loads(r3.to_bytes())
    assert d3["review_id"] > d2["review_id"] and d3["revision"] == b.revision > rev2

    q_after = _post_json(
        b,
        "/laceleaf/query",
        {"sql": "SELECT unit, item, verdict FROM ex_reviews ORDER BY review_id"},
    )
    assert q_after.status == 200
    assert json.loads(q_after.to_bytes())["rows"] == [["src:3.0", "", "incorrect"]]
    q_raw2 = _post_json(b, "/laceleaf/query", {"sql": "SELECT count(*) FROM reviews"})
    assert q_raw2.status == 200 and json.loads(q_raw2.to_bytes())["rows"] == [[3]]


def test_reviews_route_methods_csrf_and_readonly(b: laceleaf.Bucket) -> None:
    items = _populate_reviewable_layer(b)
    valid_body = json.dumps({"layer": "ex", "target": items["cat"], "verdict": "correct"}).encode("utf-8")
    rev0 = b.revision

    # Method guard: GET, HEAD, PUT, DELETE -> 405 with Allow: POST
    for method in ("GET", "HEAD", "PUT", "DELETE"):
        r405 = dispatch(b, method, "/laceleaf/reviews")
        assert r405 is not None and r405.status == 405
        assert _hdrs(r405)["allow"] == "POST"
        if method == "HEAD":
            assert r405.to_bytes() == b""
        else:
            assert json.loads(r405.to_bytes())["error"]["code"] == "method_not_allowed"

    # Content-Type guard -> 415
    for hdrs in (None, {"Content-Type": "text/plain"}):
        r415 = dispatch(b, "POST", "/laceleaf/reviews", headers=hdrs, body=valid_body)
        assert r415 is not None and r415.status == 415 and _hdrs(r415)["cache-control"] == "no-store"

    # Sec-Fetch-Site guard -> 403
    for sfs in ("cross-site", "same-site"):
        r_sfs = dispatch(
            b,
            "POST",
            "/laceleaf/reviews",
            headers={"Content-Type": "application/json", "Sec-Fetch-Site": sfs},
            body=valid_body,
        )
        assert r_sfs is not None and r_sfs.status == 403 and _hdrs(r_sfs)["cache-control"] == "no-store"

    # Origin mismatch guard -> 403
    for origin, host in (
        ("http://evil.example", "127.0.0.1:8000"),
        ("null", "127.0.0.1:8000"),
        ("http://127.0.0.1:8000", ""),
    ):
        hdrs = {"Content-Type": "application/json", "Origin": origin}
        if host:
            hdrs["Host"] = host
        r_org = dispatch(b, "POST", "/laceleaf/reviews", headers=hdrs, body=valid_body)
        assert r_org is not None and r_org.status == 403 and _hdrs(r_org)["cache-control"] == "no-store"

    assert b.revision == rev0 and "reviews" not in b.names()

    # Valid same-origin headers -> 200
    r_ok = dispatch(
        b,
        "POST",
        "/laceleaf/reviews",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Sec-Fetch-Site": "same-origin",
            "Origin": "http://localhost:8000",
            "Host": "localhost:8000",
        },
        body=valid_body,
    )
    assert r_ok is not None and r_ok.status == 200

    # Read-only snapshot bucket -> 403 read_only, revision unchanged
    b.snapshot("ro")
    with laceleaf.open(b.path, snapshot="ro") as ro:
        ro_rev = ro.revision
        r_ro = _post_json(ro, "/laceleaf/reviews", {"layer": "ex", "target": items["cat"], "verdict": "correct"})
        assert r_ro.status == 403 and _hdrs(r_ro)["cache-control"] == "no-store"
        assert json.loads(r_ro.to_bytes())["error"]["code"] == "read_only"
        assert ro.revision == ro_rev


def test_reviews_route_validation_domain_errors_and_busy(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    items = _populate_reviewable_layer(b)
    b.define("recipe", laceleaf.tool(columns={"name": str, "role": str})(lambda row: [{"name": row["t"], "role": "x"}]), over="src")
    b.refresh()
    sample_name = b.review_sample("ex", 1, seed=3, name="tiny")
    [in_sample] = [str(r[0]) for r in b.sql("SELECT unit FROM review_samples WHERE sample = ?", params=[sample_name]).fetchall()]
    outside_sample = next(u for u in ("src:1.0", "src:2.0", "src:3.0") if u != in_sample)
    rev0 = b.revision

    # Raw malformed / invalid UTF-8 / non-object bodies -> 400 invalid_argument
    for raw in (b"\xff\xfe", b"{bad", b"", b"[]", b'"str"', b"123", b"null"):
        r = dispatch(b, "POST", "/laceleaf/reviews", headers={"Content-Type": "application/json"}, body=raw)
        assert r is not None and r.status == 400 and _hdrs(r)["cache-control"] == "no-store"
        assert json.loads(r.to_bytes())["error"]["code"] == "invalid_argument"

    # Strict schema validation -> 400 invalid_argument
    bad_payloads: list[dict[str, Any]] = [
        {"target": items["cat"], "verdict": "correct"},
        {"layer": "ex", "verdict": "correct"},
        {"layer": "ex", "target": items["cat"]},
        {"layer": "", "target": items["cat"], "verdict": "correct"},
        {"layer": "   ", "target": items["cat"], "verdict": "correct"},
        {"layer": "ex", "target": "", "verdict": "correct"},
        {"layer": "ex", "target": items["cat"], "verdict": ""},
        {"layer": 123, "target": items["cat"], "verdict": "correct"},
        {"layer": "ex", "target": True, "verdict": "correct"},
        {"layer": "ex", "target": items["cat"], "verdict": None},
        {"layer": "ex", "target": items["cat"], "verdict": "correct", "aspect": None},
        {"layer": "ex", "target": items["cat"], "verdict": "correct", "note": 123},
        {"layer": "ex", "target": items["cat"], "verdict": "correct", "reviewer": False},
        {"layer": "ex", "target": items["cat"], "verdict": "correct", "sample": 5},
        {"layer": "ex", "target": items["cat"], "verdict": "correct", "extra": "nope"},
    ]
    for payload in bad_payloads:
        r = _post_json(b, "/laceleaf/reviews", payload)
        assert r.status == 400, f"expected 400 for {payload!r}, got {r.status}"
        assert _hdrs(r)["cache-control"] == "no-store"
        assert json.loads(r.to_bytes())["error"]["code"] == "invalid_argument"

    # Domain errors from bucket.review -> 400 / 404
    for payload, expected_status, expected_code in (
        ({"layer": "ex", "target": items["cat"], "verdict": "fine"}, 400, "invalid_argument"),
        ({"layer": "ex", "target": items["cat"], "verdict": "ok"}, 400, "invalid_argument"),
        ({"layer": "ex", "target": items["cat"], "verdict": "wrong"}, 400, "invalid_argument"),
        ({"layer": "ex", "target": items["cat"], "verdict": "unsure"}, 400, "invalid_argument"),
        ({"layer": "ex", "target": items["cat"], "verdict": "retracted"}, 400, "invalid_argument"),
        ({"layer": "src", "target": "src:1.0", "verdict": "correct"}, 400, "invalid_argument"),
        ({"layer": "recipe", "target": "src:1.0", "verdict": "correct"}, 400, "invalid_argument"),
        ({"layer": "ex", "target": "nope:1.0", "verdict": "correct"}, 404, "not_found"),
        ({"layer": "ex", "target": outside_sample, "verdict": "correct", "sample": sample_name}, 400, "invalid_argument"),
    ):
        r = _post_json(b, "/laceleaf/reviews", payload)
        assert r.status == expected_status, f"expected {expected_status} for {payload!r}, got {r.status}"
        assert _hdrs(r)["cache-control"] == "no-store"
        assert json.loads(r.to_bytes())["error"]["code"] == expected_code

    assert b.revision == rev0 and "reviews" not in b.names()

    # SQLite locked/busy -> 503 with Retry-After: 1
    def _raise_locked(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(b.core.catalog, "write", _raise_locked)
    r_busy = _post_json(b, "/laceleaf/reviews", {"layer": "ex", "target": items["cat"], "verdict": "correct"})
    assert r_busy.status == 503 and _hdrs(r_busy)["retry-after"] == "1"
    assert _hdrs(r_busy)["cache-control"] == "no-store"
    assert json.loads(r_busy.to_bytes())["error"]["code"] == "bucket_busy"


def test_table_rows_blocks_managed_review_tables(b: laceleaf.Bucket) -> None:
    items = _populate_reviewable_layer(b)
    rev0 = b.revision

    # Before `reviews` and `review_samples` exist -> 403 forbidden, no tables created, revision unchanged
    for name, expected_hint in (
        ("reviews", "reviews"),
        ("REVIEWS", "reviews"),
        ("%72eviews", "reviews"),
        ("review_samples", "review_sample()"),
        ("Review_Samples", "review_sample()"),
        ("%72eview_samples", "review_sample()"),
    ):
        r = _post_json(b, f"/laceleaf/tables/{name}/rows", {"key": "id", "rows": [{"id": 1, "x": "spoof"}]})
        assert r.status == 403, f"expected 403 for {name!r}, got {r.status}"
        assert _hdrs(r)["cache-control"] == "no-store"
        err = json.loads(r.to_bytes())["error"]
        assert err["code"] == "forbidden" and expected_hint in err["message"]

    # Schema-qualified bypass attempts (`main.reviews`, `main.review_samples`) are also rejected
    for name in ("main.reviews", "main.review_samples"):
        r = _post_json(b, f"/laceleaf/tables/{name}/rows", {"key": "id", "rows": [{"id": 1}]})
        assert r.status == 400 and _hdrs(r)["cache-control"] == "no-store"

    assert b.revision == rev0
    assert "reviews" not in b.names() and "review_samples" not in b.names()

    # After `reviews` and `review_samples` exist -> still 403 forbidden, zero mutation
    sample_name = b.review_sample("ex", 2, seed=0, name="s1")
    r_rev = _post_json(b, "/laceleaf/reviews", {"layer": "ex", "target": items["cat"], "verdict": "correct"})
    assert r_rev.status == 200
    rev_after = b.revision
    reviews_count = b.sql("SELECT count(*) FROM reviews").fetchone()[0]
    samples_count = b.sql("SELECT count(*) FROM review_samples WHERE sample = ?", params=[sample_name]).fetchone()[0]

    for name in ("reviews", "review_samples"):
        r = _post_json(b, f"/laceleaf/tables/{name}/rows", {"rows": [{"review_id": 999, "layer": "ex"}]})
        assert r.status == 403 and _hdrs(r)["cache-control"] == "no-store"
        assert json.loads(r.to_bytes())["error"]["code"] == "forbidden"

    assert b.revision == rev_after
    assert b.sql("SELECT count(*) FROM reviews").fetchone()[0] == reviews_count
    assert b.sql("SELECT count(*) FROM review_samples WHERE sample = ?", params=[sample_name]).fetchone()[0] == samples_count


def test_reviews_route_http_server_and_wsgi_smoke(b: laceleaf.Bucket) -> None:
    import io
    from http.server import ThreadingHTTPServer

    items = _populate_reviewable_layer(b)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            handle_http(self, b)

        def do_POST(self) -> None:
            handle_http(self, b)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            rev0 = b.revision
            body = json.dumps(
                {"layer": "ex", "target": items["cat"], "verdict": "correct", "aspect": "name", "note": "via http", "reviewer": "ed"}
            ).encode("utf-8")
            conn.request(
                "POST",
                "/laceleaf/reviews",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                },
            )
            r = conn.getresponse()
            data = json.loads(r.read())
            assert r.status == 200
            assert r.getheader("Cache-Control") == "no-store"
            assert isinstance(data["review_id"], int) and data["revision"] == b.revision > rev0

            q_body = json.dumps({"sql": "SELECT review_id, verdict, note, reviewer FROM ex_reviews"}).encode("utf-8")
            conn.request("POST", "/laceleaf/query", body=q_body, headers={"Content-Type": "application/json"})
            rq = conn.getresponse()
            assert rq.status == 200
            assert json.loads(rq.read())["rows"] == [[data["review_id"], "correct", "via http", "ed"]]

            conn.request("GET", "/laceleaf/reviews")
            r405 = conn.getresponse()
            assert r405.status == 405 and r405.getheader("Allow") == "POST" and r405.read()

            conn.request(
                "POST",
                "/laceleaf/tables/reviews/rows",
                body=json.dumps({"rows": [{"review_id": 99}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            r403 = conn.getresponse()
            assert r403.status == 403 and json.loads(r403.read())["error"]["code"] == "forbidden"
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # WSGI smoke check
    captured: list[str] = []
    w_body = json.dumps({"layer": "ex", "target": "src:3.0", "verdict": "uncertain"}).encode("utf-8")
    out = b"".join(
        wsgi_app(b)(
            {
                "REQUEST_METHOD": "POST",
                "PATH_INFO": "/laceleaf/reviews",
                "QUERY_STRING": "",
                "CONTENT_TYPE": "application/json",
                "CONTENT_LENGTH": str(len(w_body)),
                "HTTP_HOST": "app.local",
                "HTTP_ORIGIN": "http://app.local",
                "wsgi.input": io.BytesIO(w_body),
            },
            lambda s, _h: captured.append(s),
        )
    )
    assert captured[0] == "200 OK"
    w_data = json.loads(out)
    assert isinstance(w_data["review_id"], int) and w_data["revision"] == b.revision


def test_dispatch_accepts_large_post_bodies(b: laceleaf.Bucket) -> None:
    _populate_reviewable_layer(b)
    rev0 = b.revision
    large_note = "a" * 1_260_000

    big_rev_body = json.dumps({"layer": "ex", "target": "src:1.0", "verdict": "correct", "note": large_note}).encode("utf-8")
    assert len(big_rev_body) > 1_048_576
    r_big = dispatch(b, "POST", "/laceleaf/reviews", headers={"Content-Type": "application/json"}, body=big_rev_body)
    assert r_big is not None and r_big.status == 200 and _hdrs(r_big)["cache-control"] == "no-store"
    d_big = json.loads(r_big.to_bytes())
    assert isinstance(d_big["review_id"], int) and d_big["revision"] == b.revision > rev0
    assert b.sql("SELECT note FROM ex_reviews WHERE review_id = ?", [d_big["review_id"]]).fetchall() == [(large_note,)]

    big_tbl_body = json.dumps({"key": "id", "rows": [{"id": 1, "note": large_note}]}).encode("utf-8")
    assert len(big_tbl_body) > 1_048_576
    r_tbl = dispatch(b, "POST", "/laceleaf/tables/big_notes/rows", headers={"Content-Type": "application/json"}, body=big_tbl_body)
    assert r_tbl is not None and r_tbl.status == 200 and _hdrs(r_tbl)["cache-control"] == "no-store"
    assert json.loads(r_tbl.to_bytes())["added"] == 1 and b["big_notes"].filter("id = 1").rows()[0]["note"] == large_note


def test_reviews_route_surrogates_prefix_and_asgi(b: laceleaf.Bucket) -> None:
    items = _populate_reviewable_layer(b)
    rev0 = b.revision

    # Lone UTF-16 surrogates in JSON string fields -> 400 invalid_argument (never unhandled TypeError)
    for field in ("aspect", "note", "reviewer", "sample", "layer", "target", "verdict"):
        base = {"layer": "ex", "target": "src:1.0", "verdict": "correct"}
        raw = json.dumps(base).rstrip("}").encode("ascii")
        if field in base:
            other = {k: v for k, v in base.items() if k != field}
            raw = json.dumps(other).rstrip("}").encode("ascii")
        raw = raw + f',"{field}":"\\ud800"}}'.encode("ascii")
        r = dispatch(b, "POST", "/laceleaf/reviews", headers={"Content-Type": "application/json"}, body=raw)
        assert r is not None and r.status == 400, f"expected 400 for surrogate in {field!r}, got {r}"
        assert _hdrs(r)["cache-control"] == "no-store"
        err = json.loads(r.to_bytes())["error"]
        assert err["code"] == "invalid_argument" and "UTF-8" in err["message"]

    # Empty string sample -> 400 invalid_argument
    r_empty_sample = _post_json(b, "/laceleaf/reviews", {"layer": "ex", "target": items["cat"], "verdict": "correct", "sample": ""})
    assert r_empty_sample.status == 400 and _hdrs(r_empty_sample)["cache-control"] == "no-store"
    assert json.loads(r_empty_sample.to_bytes())["error"]["code"] == "invalid_argument"
    assert b.revision == rev0 and "reviews" not in b.names()

    # Custom prefixes on POST <prefix>/reviews
    payload = json.dumps({"layer": "ex", "target": items["cat"], "verdict": "correct"}).encode("utf-8")
    for path, prefix in (("/app/laceleaf/reviews", "/app/laceleaf"), ("/reviews", "/")):
        prev_rev = b.revision
        r_pref = dispatch(b, "POST", path, headers={"Content-Type": "application/json"}, body=payload, prefix=prefix)
        assert r_pref is not None and r_pref.status == 200 and _hdrs(r_pref)["cache-control"] == "no-store"
        d_pref = json.loads(r_pref.to_bytes())
        assert isinstance(d_pref["review_id"], int) and d_pref["revision"] == b.revision > prev_rev

    # ASGI smoke test on POST /laceleaf/reviews
    app = asgi_app(b)

    async def run_asgi() -> tuple[int, dict[str, str], bytes]:
        events: list[dict[str, Any]] = []
        raw = json.dumps({"layer": "ex", "target": "src:3.0", "verdict": "correct", "note": "via asgi"}).encode("utf-8")
        chunks = [raw[:12], raw[12:]]
        idx = 0

        async def receive() -> dict[str, Any]:
            nonlocal idx
            if idx < len(chunks):
                c = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": c, "more_body": idx < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(ev: dict[str, Any]) -> None:
            events.append(dict(ev))

        await app(
            {
                "type": "http",
                "method": "POST",
                "path": "/laceleaf/reviews",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json"), (b"sec-fetch-site", b"same-origin")],
            },
            receive,
            send,
        )
        hdrs = {k.decode("latin-1"): v.decode("latin-1") for k, v in events[0]["headers"]}
        return int(events[0]["status"]), hdrs, b"".join(ev["body"] for ev in events[1:])

    prev_rev = b.revision
    st, hdrs, out_bytes = asyncio.run(run_asgi())
    assert st == 200 and hdrs["cache-control"] == "no-store"
    d_asgi = json.loads(out_bytes)
    assert isinstance(d_asgi["review_id"], int) and d_asgi["revision"] == b.revision > prev_rev
