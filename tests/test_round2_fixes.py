"""Acceptance tests for Round 2 core fixes (settled items 3-7 + lock_timeout, #3450/#3454)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pyarrow as pa
import pytest
from conftest import make_pdf, pdf_bytes, scan_page_number, scan_pdf

import laceleaf
import laceleaf_tools


def _make_blank_pdf(path: Path, pages: int = 1) -> Path:
    """Write a valid image-only-style PDF with blank pages and no embedded text layer."""
    path.write_bytes(pdf_bytes([b""] * pages))
    return path


def _load_module(folder: Path, name: str, source: str):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


# ---- 1 & 2. Bundled laceleaf_tools.ocr_pages + Codex #3453/#3489 ---


def test_ocr_pages_two_pages_two_copies_drop_first_and_engine_re_register(tmp_path: Path) -> None:
    # Core laceleaf package stays free of OCR tool/registry exports.
    assert not hasattr(laceleaf, "ocr_pages")
    assert not hasattr(laceleaf, "register_ocr_engine")

    pdf_a = scan_pdf(tmp_path / "a.pdf", 2)
    pdf_copy = tmp_path / "copy.pdf"
    shutil.copyfile(pdf_a, pdf_copy)

    ocr_calls: list[tuple[int, int]] = []

    def _read(prefix: str, image) -> list[dict]:
        page, dpi = scan_page_number(image), round(image.width * 72 / 612)
        ocr_calls.append((page, dpi))
        text = f"{prefix} PAGE {page} (dpi={dpi}): {'INVOICE #101' if page == 1 else 'VENDOR ACME'}"
        return [{"text": text, "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    def fake_ocr_v1(image) -> list[dict]:
        return _read("OLD", image)

    def fake_ocr_v2(image) -> list[dict]:
        return _read("NEW", image)

    name_calls: list[str] = []

    @laceleaf.tool(columns={"seen_name": str})
    def filename_classifier(file: laceleaf.File):
        name_calls.append(file.file)
        return {"seen_name": file.file}

    @laceleaf.tool(columns={"vendor": str})
    def extract_vendor(row: laceleaf.Row):
        if "VENDOR ACME" in row["text"]:
            return {"vendor": "ACME", "cite": row.cite("VENDOR ACME", field="text")}
        return []

    laceleaf_tools.register_ocr_engine("test_fake_ocr", fake_ocr_v1, version="1")
    try:
        bucket_dir = tmp_path / "bucket"
        with laceleaf.open(bucket_dir, create=True) as b:
            b.add_files("inbox", [pdf_a, pdf_copy], root=tmp_path)

            # Filename-dependent tool still runs separately on each path and returns two distinct answers.
            res_names = b["inbox"].run(filename_classifier, into="names")
            assert res_names.summary.processed == 2
            assert sorted(name_calls) == ["a.pdf", "copy.pdf"]
            assert sorted(b.sql("SELECT file, seen_name FROM names").fetchall()) == [
                ("a.pdf", "a.pdf"),
                ("copy.pdf", "copy.pdf"),
            ]

            # Two-page scanned PDF copied under two filenames: 4 OCR calls and 4 anchored page results.
            res_ocr = b.pages("inbox").run(laceleaf_tools.ocr_pages(engine="test_fake_ocr", dpi=200), into="page_text")
            assert res_ocr.summary.processed == 4
            assert len(ocr_calls) == 4
            assert sorted(p for p, _ in ocr_calls) == [1, 1, 2, 2]

            rows = {
                (f, p): (txt, method, cite)
                for f, p, txt, method, cite in b.sql(
                    "SELECT file, page, text, method, cite FROM page_text ORDER BY file, page"
                ).fetchall()
            }
            assert sorted(rows) == [("a.pdf", 1), ("a.pdf", 2), ("copy.pdf", 1), ("copy.pdf", 2)]
            assert "INVOICE #101" in rows[("a.pdf", 1)][0]
            assert "VENDOR ACME" in rows[("a.pdf", 2)][0]
            assert rows[("copy.pdf", 1)][0] == rows[("a.pdf", 1)][0]
            assert rows[("copy.pdf", 2)][0] == rows[("a.pdf", 2)][0]
            assert rows[("copy.pdf", 1)][1] == "ocr:test_fake_ocr"

            # Each copy's page citations open that copy's own file and page.
            cite_a1 = b.read(rows[("a.pdf", 1)][2])
            cite_c1 = b.read(rows[("copy.pdf", 1)][2])
            cite_c2 = b.read(rows[("copy.pdf", 2)][2])
            assert cite_a1.found_in == "a.pdf" and cite_a1.page == 1
            assert cite_c1.found_in == "copy.pdf" and cite_c1.page == 1
            assert cite_c2.found_in == "copy.pdf" and cite_c2.page == 2

            # Downstream extraction reads page_text layer and chains back to each copy's PDF page.
            b["page_text"].run(extract_vendor, into="vendors")
            v_rows = dict(b.sql("SELECT file, cite FROM vendors").fetchall())
            assert sorted(v_rows) == ["a.pdf", "copy.pdf"]
            copy_chain = b.read(v_rows["copy.pdf"]).chain()
            assert len(copy_chain) == 2
            assert copy_chain[0].quote == "VENDOR ACME"
            assert copy_chain[1].found_in == "copy.pdf" and copy_chain[1].page == 2

            # Dropping the first copy leaves both page results and citations for copy.pdf readable.
            b.drop_files("inbox", "a.pdf")
            with pytest.raises(laceleaf.LaceleafError) as exc_gone:
                b.read(rows[("a.pdf", 1)][2])
            assert exc_gone.value.code == "gone"
            assert b.read(rows[("copy.pdf", 1)][2]).found_in == "copy.pdf"
            assert b.read(rows[("copy.pdf", 2)][2]).found_in == "copy.pdf"
            assert b.read(v_rows["copy.pdf"]).chain()[1].found_in == "copy.pdf"

        # Codex #3489 case 3: register v2 under the SAME engine name, add a new byte-identical copy b.pdf:
        # the outer recipe fingerprint MUST detect the engine change, so copy.pdf reruns with b.pdf
        # (reused == 0) instead of mixing OLD and NEW text.
        laceleaf_tools.register_ocr_engine("test_fake_ocr", fake_ocr_v2, version="2")
        pdf_b = tmp_path / "b.pdf"
        shutil.copyfile(pdf_a, pdf_b)
        with laceleaf.open(bucket_dir) as b2:
            b2.add_files("inbox", [pdf_b], root=tmp_path)
            ocr_calls.clear()

            plan_v2 = b2.pages("inbox").plan(
                laceleaf_tools.ocr_pages(engine="test_fake_ocr", dpi=200),
                into="page_text",
            )
            assert sum(plan_v2.rerun.values()) == 2
            assert plan_v2.reused == 0
            assert plan_v2.to_run == 4
            assert len(ocr_calls) == 0

            # Both copy.pdf and b.pdf run consistently to NEW with 4 OCR calls total.
            res_v2 = b2.pages("inbox").run(
                laceleaf_tools.ocr_pages(engine="test_fake_ocr", dpi=200),
                into="page_text",
            )
            assert res_v2.summary.processed == 4
            assert len(ocr_calls) == 4
            texts = dict(b2.sql("SELECT file || ':' || page, text FROM page_text").fetchall())
            assert all(t.startswith("NEW PAGE ") for t in texts.values())
            assert texts["copy.pdf:1"] == texts["b.pdf:1"]
            assert texts["copy.pdf:2"] == texts["b.pdf:2"]

            # Changing dpi setting runs OCR at the new resolution.
            ocr_calls.clear()
            b2.pages("inbox").run(
                laceleaf_tools.ocr_pages(engine="test_fake_ocr", dpi=300),
                into="page_text_300",
            )
            assert len(ocr_calls) == 4
            assert "dpi=300" in b2.sql("SELECT text FROM page_text_300 WHERE page = 1").fetchone()[0]

            # Embedded text PDF uses native text without calling OCR.
            digital = make_pdf(tmp_path / "digital.pdf", ["Native PDF text"])
            b2.add_files("digital", [digital], root=tmp_path)
            ocr_calls.clear()
            b2.pages("digital").run(laceleaf_tools.ocr_pages(engine="test_fake_ocr"), into="digital_text")
            assert len(ocr_calls) == 0
            assert b2.sql("SELECT text, method FROM digital_text").fetchone() == ("Native PDF text", "embedded")
    finally:
        laceleaf_tools.unregister_ocr_engine("test_fake_ocr")


def test_ocr_reuses_saved_pages_after_restart_and_rejects_malformed_bbox_consistently(tmp_path: Path) -> None:
    """Codex #3491 cases 1 & 2: process a new copy after restart + consistent malformed bbox failure."""
    pdf_a = scan_pdf(tmp_path / "a.pdf", 2)
    pdf_copy = tmp_path / "copy.pdf"
    shutil.copyfile(pdf_a, pdf_copy)
    bucket_dir = tmp_path / "bucket"
    log_file = tmp_path / "ocr_calls.jsonl"
    src_dir = str(Path(__file__).resolve().parents[1] / "src")

    script = f"""
import json, sys
from pathlib import Path
import laceleaf, laceleaf_tools
from conftest import scan_page_number

log_path = Path({str(log_file)!r})

def stable_ocr(image):
    page, dpi = scan_page_number(image), round(image.width * 72 / 612)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"page": page, "dpi": dpi}}) + "\\n")
    return [{{"text": f"CROSS-PROC PAGE {{page}} (dpi={{dpi}})", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}}]

laceleaf_tools.register_ocr_engine("proc_ocr", stable_ocr, version="1")
mode = sys.argv[1]
with laceleaf.open({str(bucket_dir)!r}, create=(mode == "first")) as b:
    if mode == "first":
        b.add_files("inbox", [{str(pdf_a)!r}], root={str(tmp_path)!r})
    else:
        b.add_files("inbox", [{str(pdf_copy)!r}], root={str(tmp_path)!r})
    b.pages("inbox").run(laceleaf_tools.ocr_pages(engine="proc_ocr", dpi=200), into="page_text")
"""
    script_path = tmp_path / "run_ocr.py"
    script_path.write_text(script, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src_dir, str(Path(__file__).resolve().parent)])}

    p1 = subprocess.run([sys.executable, str(script_path), "first"], env=env, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, p1.stderr
    calls_after_p1 = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line]
    assert len(calls_after_p1) == 2

    p2 = subprocess.run([sys.executable, str(script_path), "second"], env=env, capture_output=True, text=True, check=False)
    assert p2.returncode == 0, p2.stderr
    calls_after_p2 = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line]
    # On restart only the two pages in the new copy require OCR.
    assert len(calls_after_p2) == 4
    assert not (bucket_dir / "cache" / "ocr").exists()

    with laceleaf.open(bucket_dir) as b:
        rows = dict(b.sql("SELECT file || ':' || page, text FROM page_text").fetchall())
        assert rows == {
            "a.pdf:1": "CROSS-PROC PAGE 1 (dpi=200)",
            "a.pdf:2": "CROSS-PROC PAGE 2 (dpi=200)",
            "copy.pdf:1": "CROSS-PROC PAGE 1 (dpi=200)",
            "copy.pdf:2": "CROSS-PROC PAGE 2 (dpi=200)",
        }

    # Case 2: malformed engine bbox must fail BOTH identical files identically.
    def bad_box_ocr(image):
        return [{"text": "bad box text", "x0": 0.1, "y0": 0.2, "x1": 0.3}]

    laceleaf_tools.register_ocr_engine("bad_box_ocr", bad_box_ocr, version="1")
    try:
        with laceleaf.open(tmp_path / "bad_box_bucket", create=True) as b_bad:
            b_bad.add_files("inbox", [pdf_a, pdf_copy], root=tmp_path)
            res = b_bad.pages("inbox").run(laceleaf_tools.ocr_pages(engine="bad_box_ocr"), into="bad_out")
            assert res.summary.with_results == 0
            assert res.summary.failed == 4
            assert b_bad.sql("SELECT count(*) FROM bad_out").fetchone()[0] == 0
            codes = b_bad.sql("SELECT DISTINCT state, code FROM bad_out_status").fetchall()
            assert codes == [("failed", "invalid_result")]
            cache_dir = b_bad.path / "cache" / "ocr"
            assert not cache_dir.exists() or list(cache_dir.rglob("*.json")) == []
    finally:
        laceleaf_tools.unregister_ocr_engine("bad_box_ocr")


def test_ocr_pages_defaults_to_rapidocr_with_boxes_and_removes_tesseract(tmp_path: Path) -> None:
    """#3515/#3519: RapidOCR is the built-in default with detection boxes, and tesseract is removed."""
    from PIL import Image, ImageDraw, ImageFont

    with pytest.raises(laceleaf.LaceleafError) as exc_tess:
        laceleaf_tools.ocr_pages(engine="tesseract")
    assert exc_tess.value.code == "invalid_argument"

    # Build a self-contained image-only scanned PDF with crisp dark text on white background.
    img = Image.new("RGB", (900, 300), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    draw.text((60, 80), "INVOICE 4092 ACME CORP", fill="black", font=font)
    draw.text((60, 170), "TOTAL DUE 1250 DOLLARS", fill="black", font=font)
    scan_a = tmp_path / "scan_a.pdf"
    img.save(scan_a, "PDF", resolution=150.0)
    scan_b = tmp_path / "scan_b.pdf"
    shutil.copyfile(scan_a, scan_b)

    with laceleaf.open(tmp_path / "rapid_bucket", create=True) as b:
        b.add_files("inbox", [scan_a, scan_b], root=tmp_path)
        res = b.pages("inbox").run(laceleaf_tools.ocr_pages, into="page_text")
        assert res.summary.processed == 2

        rows = {
            f: (txt, method, lines, cite)
            for f, txt, method, lines, cite in b.sql(
                "SELECT file, text, method, lines, cite FROM page_text ORDER BY file"
            ).fetchall()
        }
        assert sorted(rows) == ["scan_a.pdf", "scan_b.pdf"]
        for fname in ("scan_a.pdf", "scan_b.pdf"):
            txt, method, lines, cite_ref = rows[fname]
            assert method == "ocr:rapidocr"
            assert "INVOICE" in txt.upper() or "ACME" in txt.upper()
            assert isinstance(lines, list) and len(lines) >= 1
            for item in lines:
                assert isinstance(item["text"], str) and item["text"]
                assert 0.0 <= item["x0"] < item["x1"] <= 1.0 and 0.0 <= item["y0"] < item["y1"] <= 1.0
            c = b.read(cite_ref)
            assert c.found_in == fname
            assert isinstance(c.location, laceleaf.Box)
            assert c.page == 1 and c.bbox is not None
        assert rows["scan_a.pdf"][0] == rows["scan_b.pdf"][0]
        assert rows["scan_a.pdf"][2] == rows["scan_b.pdf"][2]
        assert not (b.path / "cache" / "ocr").exists()


def test_ocr_pages_rejects_unsupported_lang_and_serializes_pdfium(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #3524 cases 2 and 3: lang validation and process-wide PDFium serialization."""
    from PIL import Image

    ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

    # Case 3: default rapidocr engine rejects unsupported lang= before processing.
    with pytest.raises(laceleaf.LaceleafError) as exc_lang:
        laceleaf_tools.ocr_pages(lang="hebrew")
    assert exc_lang.value.code == "invalid_argument"
    assert "lang" in str(exc_lang.value)

    # Custom engine that DOES declare lang= receives lang= for each language.
    lang_calls: list[tuple[int, str]] = []

    def lang_ocr(image, *, lang: str = "eng") -> list[dict]:
        page = scan_page_number(image)
        lang_calls.append((page, lang))
        return [{"text": f"LANG={lang} PAGE={page}", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]

    laceleaf_tools.register_ocr_engine("lang_test_ocr", lang_ocr, version="1")
    try:
        pdf_one = scan_pdf(tmp_path / "one.pdf", 1)
        with laceleaf.open(tmp_path / "lang_bucket", create=True) as b:
            b.add_files("inbox", [pdf_one], root=tmp_path)
            b.pages("inbox").run(laceleaf_tools.ocr_pages(engine="lang_test_ocr", lang="fra"), into="fr_text")
            b.pages("inbox").run(laceleaf_tools.ocr_pages(engine="lang_test_ocr", lang="eng"), into="en_text")
            assert lang_calls == [(1, "fra"), (1, "eng")]
            assert b.sql("SELECT text FROM fr_text").fetchone() == ("LANG=fra PAGE=1",)
            assert b.sql("SELECT text FROM en_text").fetchone() == ("LANG=eng PAGE=1",)
    finally:
        laceleaf_tools.unregister_ocr_engine("lang_test_ocr")

    # Case 2: parallel=4 across 4 distinct PDFs must serialize PDFium access (max concurrent active == 1).
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    class _FakeBitmap:
        def to_pil(self) -> Image.Image:
            return Image.new("RGB", (100, 100), "white")

        def close(self) -> None:
            pass

    class _FakePage:
        def render(self, *, scale: float = 1.0) -> _FakeBitmap:
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.03)
            with counter_lock:
                active -= 1
            return _FakeBitmap()

        def get_textpage(self) -> _FakeTextPage:
            return _FakeTextPage()

        def close(self) -> None:
            pass

    class _FakeTextPage:
        def count_chars(self) -> int:
            return 0

        def close(self) -> None:
            pass

    class _FakeDoc:
        def __init__(self, path: str) -> None:
            self.path = path

        def __len__(self) -> int:
            return 1

        def get_page_size(self, idx: int) -> tuple[int, int]:
            return (100, 100)

        def __getitem__(self, idx: int) -> _FakePage:
            return _FakePage()

        def close(self) -> None:
            pass

    class _FakePdfium:
        PdfDocument = _FakeDoc

    class _FakeRapidOcrResult:
        boxes = [[[10.0, 10.0], [90.0, 10.0], [90.0, 40.0], [10.0, 40.0]]]
        txts = ["PARALLEL OK"]

    monkeypatch.setattr("laceleaf.pdfs.ops.pdfium", _FakePdfium)
    monkeypatch.setattr(ocr_mod, "_get_rapidocr", lambda cpu_threads=None: (lambda img, **_kw: _FakeRapidOcrResult()))

    pdfs = [_make_blank_pdf(tmp_path / f"p{i}.pdf", pages=1) for i in range(4)]
    # Make each PDF distinct bytes so all 4 enter _rapidocr concurrently under parallel=4.
    for i, p in enumerate(pdfs):
        p.write_bytes(pdf_bytes([b""], width=612 + i))

    with laceleaf.open(tmp_path / "par_pdfium_bucket", create=True) as b_par:
        b_par.add_files("inbox", pdfs, root=tmp_path)
        res_par = b_par.pages("inbox").run(laceleaf_tools.ocr_pages, into="par_ocr", parallel=4)
        assert res_par.summary.with_results == 4
        assert max_active == 1


# ---- 3. Folder sync (sync_folder) + added_at arrival time + Codex #3438 case 2 -------


def test_sync_folder_preserves_added_at_and_guards_unreadable_dir(b: laceleaf.Bucket, tmp_path: Path) -> None:
    drop = tmp_path / "drop"
    drop.mkdir()
    make_pdf(drop / "a.pdf", ["Alpha text"])
    make_pdf(drop / "b.pdf", ["Beta text"])

    r1 = b.sync_folder("inbox", drop)
    assert (r1.summary.added, r1.summary.changed, r1.summary.removed, r1.summary.unchanged) == (2, 0, 0, 0)
    first_times = dict(b.sql("SELECT file, added_at FROM inbox ORDER BY file").fetchall())
    assert sorted(first_times) == ["a.pdf", "b.pdf"]
    assert all(ts is not None for ts in first_times.values())

    # File unit exposes added_at.
    seen_added: dict[str, object] = {}

    @laceleaf.tool(columns={"ok": bool})
    def check_file(file: laceleaf.File):
        seen_added[file.file] = file.added_at
        return {"ok": True, "cite": file.cite("Alpha" if file.file == "a.pdf" else "Beta", page=1)}

    b["inbox"].run(check_file, into="checked")
    assert seen_added["a.pdf"] is not None and seen_added["b.pdf"] is not None
    cite_a = b.sql("SELECT cite FROM checked WHERE file = 'a.pdf'").fetchone()[0]

    # Unchanged rescan is a no-op and preserves exact added_at timestamps.
    time.sleep(0.02)
    r2 = b.sync_folder("inbox", drop)
    assert (r2.summary.added, r2.summary.changed, r2.summary.removed, r2.summary.unchanged) == (0, 0, 0, 2)
    assert dict(b.sql("SELECT file, added_at FROM inbox ORDER BY file").fetchall()) == first_times

    # Byte replacement preserves first-seen added_at for that path; a second copy filename gets its own added_at.
    time.sleep(0.02)
    make_pdf(drop / "b.pdf", ["Beta text updated"])
    shutil.copyfile(drop / "b.pdf", drop / "b_copy.pdf")
    (drop / "a.pdf").unlink()
    r3 = b.sync_folder("inbox", drop)
    assert (r3.summary.added, r3.summary.changed, r3.summary.removed, r3.summary.unchanged) == (1, 1, 1, 0)
    after_times = dict(b.sql("SELECT file, added_at FROM inbox ORDER BY file").fetchall())
    assert sorted(after_times) == ["b.pdf", "b_copy.pdf"]
    assert after_times["b.pdf"] == first_times["b.pdf"]
    assert after_times["b_copy.pdf"] > first_times["b.pdf"]
    with pytest.raises(laceleaf.LaceleafError) as exc_gone:
        b.read(cite_a)
    assert exc_gone.value.code == "gone"

    # Missing or renamed directory MUST fail before mutating the collection.
    with pytest.raises(laceleaf.LaceleafError) as exc_missing:
        b.sync_folder("inbox", tmp_path / "does_not_exist")
    assert exc_missing.value.code == "invalid_argument"
    assert sorted(r[0] for r in b.sql("SELECT file FROM inbox").fetchall()) == ["b.pdf", "b_copy.pdf"]

    # Passing a regular file instead of a directory MUST fail before mutating.
    with pytest.raises(laceleaf.LaceleafError) as exc_not_dir:
        b.sync_folder("inbox", drop / "b.pdf")
    assert exc_not_dir.value.code == "invalid_argument"
    assert sorted(r[0] for r in b.sql("SELECT file FROM inbox").fetchall()) == ["b.pdf", "b_copy.pdf"]

    # Unreadable directory MUST fail before mutating the collection (non-root only).
    if os.geteuid() != 0:
        locked_dir = tmp_path / "no_read"
        locked_dir.mkdir()
        locked_dir.chmod(0o000)
        try:
            with pytest.raises(laceleaf.LaceleafError) as exc_perm:
                b.sync_folder("inbox", locked_dir)
            assert exc_perm.value.code == "invalid_argument"
            assert sorted(r[0] for r in b.sql("SELECT file FROM inbox").fetchall()) == ["b.pdf", "b_copy.pdf"]
        finally:
            locked_dir.chmod(0o755)

    # A valid readable empty directory clears all previously tracked files.
    (drop / "b.pdf").unlink()
    (drop / "b_copy.pdf").unlink()
    r4 = b.sync_folder("inbox", drop)
    assert (r4.summary.added, r4.summary.changed, r4.summary.removed, r4.summary.unchanged) == (0, 0, 2, 0)
    assert b.sql("SELECT count(*) FROM inbox").fetchone()[0] == 0


def test_sync_folder_prunes_nested_bucket_store_and_rejects_bucket_subtree(tmp_path: Path) -> None:
    """Codex #3489 case 2: bucket nested at inbox/state must never be ingested across repeated syncs."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    make_pdf(inbox / "a.pdf", ["Alpha"])

    with laceleaf.open(inbox / "state", create=True) as b:
        s1 = b.sync_folder("docs", inbox).summary
        assert (s1.added, s1.changed, s1.removed, s1.unchanged) == (1, 0, 0, 0)
        assert [r[0] for r in b.sql("SELECT file FROM docs").fetchall()] == ["a.pdf"]

        @laceleaf.tool(columns={"name": str})
        def identify(file: laceleaf.File):
            return {"name": file.file}

        b["docs"].run(identify, into="ids")

        # Second unchanged sync after writing results/blobs/lock must still see ONLY a.pdf.
        s2 = b.sync_folder("docs", inbox).summary
        assert (s2.added, s2.changed, s2.removed, s2.unchanged) == (0, 0, 0, 1)
        assert [r[0] for r in b.sql("SELECT file FROM docs").fetchall()] == ["a.pdf"]

        # Syncing the bucket directory itself or a subdirectory inside it is refused before mutation.
        with pytest.raises(laceleaf.LaceleafError) as exc_self:
            b.sync_folder("docs", inbox / "state")
        assert exc_self.value.code == "invalid_argument"
        with pytest.raises(laceleaf.LaceleafError) as exc_sub:
            b.sync_folder("docs", inbox / "state" / "data")
        assert exc_sub.value.code == "invalid_argument"
        assert [r[0] for r in b.sql("SELECT file FROM docs").fetchall()] == ["a.pdf"]


# ---- 4. A code edit reruns, and <layer>_status stays clean ---------------------------


def test_a_code_edit_reruns_its_units_and_their_status_stays_done(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    b.add_table("items", pa.table({"id": [1, 2], "text": ["one", "two"]}), key="id")

    src_v1 = """
import laceleaf
TAG = "v1"

@laceleaf.tool(columns={"out": str})
def label(row):
    return {"out": f"{TAG}:{row['text']}"}
"""
    src_v2 = src_v1.replace('TAG = "v1"', 'TAG = "v2"')

    fn_v1 = _load_module(tmp_path / "code", "rerun_mod", src_v1).label
    assert b["items"].run(fn_v1, into="labels").summary.processed == 2
    assert b.sql("SELECT DISTINCT state FROM labels_status").fetchall() == [("done",)]

    @laceleaf.tool(columns={"upper": str})
    def up(row):
        return {"upper": row.using["labels"][0]["out"].upper()}

    assert b["items"].run(up, into="upper_labels", using="labels").summary.processed == 2

    # Calling plan() alone must NOT mutate labels_status.
    fn_v2 = _load_module(tmp_path / "code", "rerun_mod", src_v2).label
    p = b["items"].plan(fn_v2, into="labels")
    assert (p.to_run, p.rerun) == (2, {"tool changed": 2})
    assert any("(TAG)" in n for n in p.notices)
    assert b.sql("SELECT DISTINCT state FROM labels_status").fetchall() == [("done",)]

    # The run replaces both results; their status is plain done, and downstream using= reruns on the new ones.
    s = b["items"].run(fn_v2, into="labels").summary
    assert (s.processed, s.rerun) == (2, {"tool changed": 2})
    assert b.sql("SELECT DISTINCT state, last_attempt, message FROM labels_status").fetchall() == [
        ("done", "done", None)]
    assert sorted(r[0] for r in b.sql("SELECT out FROM labels").fetchall()) == ["v2:one", "v2:two"]
    assert b["items"].plan(up, into="upper_labels", using="labels").to_run == 2

    # Reverting the code is another edit: it reruns back to v1.
    fn_v1_again = _load_module(tmp_path / "code", "rerun_mod", src_v1).label
    s_revert = b["items"].run(fn_v1_again, into="labels").summary
    assert (s_revert.processed, s_revert.reused, s_revert.rerun) == (2, 0, {"tool changed": 2})
    assert sorted(r[0] for r in b.sql("SELECT out FROM labels").fetchall()) == ["v1:one", "v1:two"]


# ---- 5. Public file access (file_path) -----------------------------------------------


def test_public_file_path_for_imported_and_made_docs_refuses_superseded_refs(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    pdf = make_pdf(sub / "case.pdf", ["Page one", "Page two"])
    raw_bytes = pdf.read_bytes()

    b.add_files("inbox", [pdf], root=tmp_path)
    file_ref = b.sql("SELECT unit_ref FROM inbox WHERE file = 'sub/case.pdf'").fetchone()[0]
    page_ref = b.pages("inbox").filter("page = 2").fetchone()[0]

    p_by_ref = b.file_path(file_ref)
    p_by_name = b.file_path("inbox", "sub/case.pdf")
    p_by_page = b.file_path(page_ref)
    assert p_by_ref == p_by_name == p_by_page
    assert p_by_ref.is_file() and p_by_ref.is_relative_to(b.path / "blobs")
    assert p_by_ref.read_bytes() == raw_bytes

    # Made document access works via both unit_ref and (collection, file).
    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def first_page(file: laceleaf.File):
        return {"doc": file.pages(1, 1)}

    b["inbox"].run(first_page, into="splits")
    doc_ref, doc_file = b.sql('SELECT unit_ref, file FROM "splits.doc"').fetchone()
    assert b.file_path(doc_ref) == b.file_path("splits.doc", doc_file)
    assert b.file_path(doc_ref).read_bytes().startswith(b"%PDF-")

    # Replacing the file supersedes file_ref: old ref MUST raise 'gone' and never serve replacement bytes.
    make_pdf(sub / "case.pdf", ["Replaced content"])
    b.add_files("inbox", [pdf], root=tmp_path)
    with pytest.raises(laceleaf.LaceleafError) as exc_superseded:
        b.file_path(file_ref)
    assert exc_superseded.value.code == "gone"

    new_ref = b.sql("SELECT unit_ref FROM inbox WHERE file = 'sub/case.pdf'").fetchone()[0]
    assert new_ref != file_ref
    assert b.file_path(new_ref).read_bytes() == pdf.read_bytes()

    # Missing logical path or dropped file is refused cleanly.
    with pytest.raises(laceleaf.LaceleafError) as exc_missing:
        b.file_path("inbox", "sub/nonexistent.pdf")
    assert exc_missing.value.code == "unknown_ref"

    b.drop_files("inbox", "sub/case.pdf")
    with pytest.raises(laceleaf.LaceleafError) as exc_gone:
        b.file_path(new_ref)
    assert exc_gone.value.code == "gone"


# ---- 6. Tool fingerprint watches module classes, version=, and mutable globals -------


def test_tool_fingerprint_classes_version_and_mutable_global_warning(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    b.add_table("docs", pa.table({"id": [1, 2], "body": ["hello", "world"]}), key="id")

    cls_v1 = """
import laceleaf

class Normalizer:
    PREFIX = "v1"

    def clean(self, text):
        return f"{self.PREFIX}:{text.upper()}"

@laceleaf.tool(columns={"val": str})
def run_norm(row):
    return {"val": Normalizer().clean(row["body"])}
"""
    mod1 = _load_module(tmp_path / "cls_code", "cls_mod", cls_v1)
    assert b["docs"].run(mod1.run_norm, into="normed").summary.processed == 2

    # Unchanged class reuses cleanly.
    mod1_same = _load_module(tmp_path / "cls_code", "cls_mod", cls_v1)
    assert b["docs"].run(mod1_same.run_norm, into="normed").summary.reused == 2

    # Editing a class constant is detected, reruns, and names Normalizer.
    cls_v2 = cls_v1.replace('PREFIX = "v1"', 'PREFIX = "v2"')
    mod2 = _load_module(tmp_path / "cls_code", "cls_mod", cls_v2)
    p2 = b["docs"].plan(mod2.run_norm, into="normed")
    s2 = b["docs"].run(mod2.run_norm, into="normed").summary
    assert (p2.to_run, s2.processed) == (2, 2)
    assert any("Normalizer" in n for n in s2.notices)

    # Editing a method on the class is detected and names Normalizer.
    cls_v3 = cls_v1.replace("text.upper()", "text.lower()")
    mod3 = _load_module(tmp_path / "cls_code", "cls_mod", cls_v3)
    s3 = b["docs"].run(mod3.run_norm, into="normed").summary
    assert s3.processed == 2 and any("Normalizer" in n for n in s3.notices)

    # Explicit @laceleaf.tool(version=...) bumps rerun, naming (version).
    ver_v1 = """
import laceleaf

@laceleaf.tool(columns={"val": str}, version="1")
def tagged(row):
    return {"val": row["body"]}
"""
    ver_v2 = ver_v1.replace('version="1"', 'version="2"')
    m_v1 = _load_module(tmp_path / "ver_code", "ver_mod", ver_v1)
    assert b["docs"].run(m_v1.tagged, into="ver_out").summary.processed == 2
    m_v2 = _load_module(tmp_path / "ver_code", "ver_mod", ver_v2)
    s_v2 = b["docs"].run(m_v2.tagged, into="ver_out").summary
    assert s_v2.rerun == {"tool changed": 2} and any("(version)" in n for n in s_v2.notices)
    assert b["docs"].run(m_v2.tagged, into="ver_out").summary.reused == 2

    # Mutable module global cache populated with a non-constant runtime object emits a clear warning.
    cache_src = """
import laceleaf

_ENGINE_CACHE = {}

class _Engine:
    pass

@laceleaf.tool(columns={"val": str})
def cached_tool(row):
    if "default" not in _ENGINE_CACHE:
        _ENGINE_CACHE["default"] = _Engine()
    return {"val": row["body"]}
"""
    mod_cache = _load_module(tmp_path / "cache_code", "cache_mod", cache_src)
    assert b["docs"].run(mod_cache.cached_tool, into="cached_out").summary.processed == 2

    s_again = b["docs"].run(mod_cache.cached_tool, into="cached_out").summary   # the cache is part of its code
    assert s_again.processed == 2
    assert any("_ENGINE_CACHE" in n for n in s_again.notices)
    assert any("mutable" in n.lower() and "_ENGINE_CACHE" in n and "version=" in n for n in s_again.notices)


# ---- 7. Corrupt PDF is a unit failure and recovers on replacement --------------------


def test_corrupt_pdf_fails_unit_explicitly_and_recovers_on_replacement(b: laceleaf.Bucket, tmp_path: Path) -> None:
    drop = tmp_path / "drop"
    drop.mkdir()
    make_pdf(drop / "good.pdf", ["Valid filing text"])
    _make_blank_pdf(drop / "scan_only.pdf", pages=1)
    broken_bytes = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog"
    (drop / "broken.pdf").write_bytes(broken_bytes)

    ing = b.sync_folder("inbox", drop)
    assert ing.summary.added == 3
    files_meta = {
        f: (ref, pc, err) for ref, f, pc, err in b.sql("SELECT unit_ref, file, page_count, error FROM inbox").fetchall()
    }
    assert files_meta["good.pdf"][1] == 1 and files_meta["good.pdf"][2] is None
    # An image-only/blank PDF with a valid page count is NOT corrupt.
    assert files_meta["scan_only.pdf"][1] == 1 and files_meta["scan_only.pdf"][2] is None
    assert files_meta["broken.pdf"][1] is None and files_meta["broken.pdf"][2] is not None
    # Original broken bytes stay accessible for inspection via file_path().
    assert b.file_path(files_meta["broken.pdf"][0]).read_bytes() == broken_bytes

    called_files: list[str] = []

    @laceleaf.tool(columns={"chars": int})
    def parse_pdf(file: laceleaf.File):
        called_files.append(file.file)
        return {"chars": len(file.text())}

    res = b["inbox"].run(parse_pdf, into="parsed")
    assert sorted(called_files) == ["good.pdf", "scan_only.pdf"]
    assert res.summary.with_results == 2
    assert res.summary.failed == 1
    assert len(res.summary.failures) == 1
    assert "corrupt_file" in res.summary.failures[0][1]

    statuses = {
        f: (st, code, msg)
        for f, st, code, msg in b.sql(
            "SELECT i.file, s.state, s.code, s.message FROM inbox i JOIN parsed_status s USING (unit_ref)"
        ).fetchall()
    }
    assert statuses["good.pdf"][0] == "done" and statuses["good.pdf"][1] is None
    assert statuses["scan_only.pdf"][0] == "done" and statuses["scan_only.pdf"][1] is None
    assert statuses["broken.pdf"][0] == "failed"
    assert statuses["broken.pdf"][1] == "corrupt_file"
    assert statuses["broken.pdf"][2] is not None and "broken.pdf" in statuses["broken.pdf"][2]

    # Replace broken.pdf with a valid PDF -> next sync + run recovers automatically.
    make_pdf(drop / "broken.pdf", ["Recovered filing text"])
    ing2 = b.sync_folder("inbox", drop)
    assert (ing2.summary.changed, ing2.summary.unchanged) == (1, 2)

    res2 = b["inbox"].run(parse_pdf, into="parsed")
    assert res2.summary.reused == 2
    assert res2.summary.with_results == 1
    assert res2.summary.failed == 0
    assert sorted(b.sql("SELECT file, chars FROM parsed").fetchall()) == [
        ("broken.pdf", len("Recovered filing text")),
        ("good.pdf", len("Valid filing text")),
        ("scan_only.pdf", 0),
    ]
    assert b.sql("SELECT DISTINCT state FROM parsed_status").fetchall() == [("done",)]


def test_corrupt_pdf_checked_before_dispatch_in_parallel_and_batch_modes(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Codex #3489 case 1: filename-only tool must never see corrupt PDFs in parallel=2 or batch=2."""
    drop = tmp_path / "drop"
    drop.mkdir()
    make_pdf(drop / "good.pdf", ["Healthy file"])
    (drop / "broken.pdf").write_bytes(b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog")
    b.sync_folder("inbox", drop)

    par_seen: list[str] = []

    @laceleaf.tool(columns={"name": str})
    def identify(file: laceleaf.File):
        par_seen.append(file.file)
        return {"name": file.file}

    res_par = b["inbox"].run(identify, into="par_ids", parallel=2)
    assert par_seen == ["good.pdf"]
    assert (res_par.summary.with_results, res_par.summary.failed) == (1, 1)
    assert b.sql("SELECT file, name FROM par_ids").fetchall() == [("good.pdf", "good.pdf")]
    assert dict(
        b.sql("SELECT i.file, s.code FROM inbox i JOIN par_ids_status s USING (unit_ref)").fetchall()
    ) == {"good.pdf": None, "broken.pdf": "corrupt_file"}

    batch_seen: list[str] = []

    @laceleaf.tool(columns={"name": str})
    def identify_batch(batch: laceleaf.Batch):
        out = []
        for file in batch:
            batch_seen.append(file.file)
            out.append(file.result(name=file.file))
        return out

    res_batch = b["inbox"].run(identify_batch, into="batch_ids", batch=2, parallel=2)
    assert batch_seen == ["good.pdf"]
    assert (res_batch.summary.with_results, res_batch.summary.failed) == (1, 1)
    assert b.sql("SELECT file, name FROM batch_ids").fetchall() == [("good.pdf", "good.pdf")]
    assert dict(
        b.sql("SELECT i.file, s.code FROM inbox i JOIN batch_ids_status s USING (unit_ref)").fetchall()
    ) == {"good.pdf": None, "broken.pdf": "corrupt_file"}


# ---- 8. Optional lock_timeout waits cleanly for concurrent writer --------------------


def test_filtered_sync_mirrors_matching_files(tmp_path: Path) -> None:
    drop = tmp_path / "drop"
    subdir = drop / "nested"
    subdir.mkdir(parents=True)
    first = drop / "a.Txt"
    second = subdir / "b.Md"
    for path in (first, second, subdir / "skip.txt.old"):
        path.write_text("report")

    with laceleaf.open(drop / "state", create=True) as b:
        assert b.sync_folder("docs", drop, suffixes=(".txt", ".MD")).summary.added == 2
        assert b.sql("SELECT file FROM docs ORDER BY file").fetchall() == [("a.Txt",), ("nested/b.Md",)]
        first.rename(subdir / "c.TXT")
        sync = b.sync_folder("docs", drop, suffixes=".txt")
        assert (sync.summary.added, sync.summary.removed) == (1, 2)
        with pytest.raises(laceleaf.LaceleafError, match="suffixes"):
            b.sync_folder("docs", drop, suffixes=[])
        assert b.sql("SELECT file FROM docs").fetchall() == [("nested/c.TXT",)]
        (subdir / "c.TXT").unlink()
        assert b.sync_folder("docs", drop, suffixes=".txt").summary.removed == 1
        assert b.sql("SELECT file FROM docs").fetchall() == []


