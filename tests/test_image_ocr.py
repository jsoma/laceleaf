"""Direct OCR and read_pages support for standalone image files (PNG/JPG, video_frames output)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf
from PIL import Image

import laceleaf
import laceleaf_tools

ENGINE = "test_image_ocr_engine"
ENGINE2 = "test_image_ocr_engine_v2"
LANG_ENGINE = "test_image_ocr_lang"


def _make_png(path: Path, size: tuple[int, int] = (200, 100), color: tuple[int, int, int] = (240, 240, 240)) -> None:
    Image.new("RGB", size, color).save(path, format="PNG")


def _make_exif_rotated_jpeg(path: Path) -> None:
    """Save a 160x80 landscape JPEG tagged with EXIF Orientation=6 (90 CW -> upright 80x160)."""
    img = Image.new("RGB", (160, 80), (220, 230, 240))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW -> displayed 80x160
    img.save(path, format="JPEG", exif=exif)


@pytest.fixture
def ocr_calls():  # type: ignore[no-untyped-def]
    calls: list[tuple[int, int]] = []

    def engine(image: Any) -> list[dict[str, Any]]:
        calls.append(image.size)
        return [
            {
                "text": "largest trading partner with the united states",
                "x0": 0.1,
                "y0": 0.2,
                "x1": 0.9,
                "y1": 0.3,
                "words": [
                    {"text": "largest", "x0": 0.10, "y0": 0.2, "x1": 0.22, "y1": 0.3},
                    {"text": "trading", "x0": 0.24, "y0": 0.2, "x1": 0.38, "y1": 0.3},
                    {"text": "partner", "x0": 0.40, "y0": 0.2, "x1": 0.54, "y1": 0.3},
                    {"text": "with", "x0": 0.56, "y0": 0.2, "x1": 0.64, "y1": 0.3},
                    {"text": "the", "x0": 0.66, "y0": 0.2, "x1": 0.72, "y1": 0.3},
                    {"text": "united", "x0": 0.74, "y0": 0.2, "x1": 0.82, "y1": 0.3},
                    {"text": "states", "x0": 0.83, "y0": 0.2, "x1": 0.90, "y1": 0.3},
                ],
            }
        ]

    laceleaf_tools.register_ocr_engine(ENGINE, engine, version="1")
    try:
        yield calls
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE)


@pytest.fixture
def ocr_engine2():  # type: ignore[no-untyped-def]
    calls: list[tuple[int, int]] = []

    def engine(image: Any) -> list[dict[str, Any]]:
        calls.append(image.size)
        return [{"text": "REOCR SECOND ENGINE", "x0": 0.1, "y0": 0.4, "x1": 0.8, "y1": 0.5}]

    laceleaf_tools.register_ocr_engine(ENGINE2, engine, version="1")
    try:
        yield calls
    finally:
        laceleaf_tools.unregister_ocr_engine(ENGINE2)


@pytest.fixture
def lang_engine():  # type: ignore[no-untyped-def]
    calls: list[tuple[str | None, tuple[int, int]]] = []

    def engine(image: Any, *, lang: str | None = None) -> list[dict[str, Any]]:
        calls.append((lang, image.size))
        if lang == "cyrillic":
            return [{"text": "Привет мир кириллица текст", "x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.3}]
        return [{"text": "123", "x0": 0.1, "y0": 0.2, "x1": 0.2, "y1": 0.3}]

    laceleaf_tools.register_ocr_engine(LANG_ENGINE, engine, version="1")
    try:
        yield calls
    finally:
        laceleaf_tools.unregister_ocr_engine(LANG_ENGINE)


def test_direct_ocr_pages_and_page_text_on_image_files(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    src = tmp_path / "imgs"
    src.mkdir()
    _make_png(src / "shot.png", size=(320, 180))
    _make_exif_rotated_jpeg(src / "rot.jpg")
    b.add_files("imgs", str(src / "*"), root=str(src))

    # b.pages() stays PDF-only
    assert b.pages("imgs").rows() == []

    # Direct page_text on image files flags them as needing OCR
    gate = b["imgs"].run(laceleaf_tools.page_text(), into="img_gate", strict=True)
    gate_rows = {r["file"]: r for r in gate.rows()}
    assert set(gate_rows) == {"shot.png", "rot.jpg"}
    for r in gate_rows.values():
        assert r["text"] == ""
        assert r["has_text"] is False
        assert r["needs_ocr"] is True
        assert r["reason"] == "image"
        assert r["char_count"] == 0
        assert r["garbled"] is False
        assert r["garbled_score"] is None
        assert r["words"] == []

    # Direct ocr_pages on image files (including images=True no-op and EXIF orientation)
    out = b["imgs"].run(laceleaf_tools.ocr_pages(engine=ENGINE, images=True), into="img_ocr", strict=True)
    rows = {r["file"]: r for r in out.rows()}
    assert set(rows) == {"shot.png", "rot.jpg"}
    assert "largest trading partner" in rows["shot.png"]["text"]
    assert rows["shot.png"]["method"] == f"ocr:{ENGINE}"
    assert len(rows["shot.png"]["lines"]) == 1
    assert len(rows["shot.png"]["words"]) == 7

    # EXIF orientation=6 rotated 160x80 into upright 80x160 before OCR
    assert (80, 160) in ocr_calls
    assert (320, 180) in ocr_calls

    # Citation is a Box on the image with page=None and upright dimensions
    cite = b.read(rows["rot.jpg"]["cite"][0])
    assert isinstance(cite.location, laceleaf.Box)
    assert cite.location.page is None
    assert cite.location.width == 80.0
    assert cite.location.height == 160.0

    # page_boxes works on an image Citation with stored OCR lines (page=None)
    boxes = laceleaf_tools.page_boxes(cite, "trading partner", lines=rows["rot.jpg"]["lines"])
    assert len(boxes) == 1
    assert boxes[0].page is None


def test_direct_tools_reject_non_image_files(b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]]) -> None:
    src = tmp_path / "other"
    src.mkdir()
    make_pdf(src / "doc.pdf", ["Hello PDF"])
    (src / "note.txt").write_text("plain text", encoding="utf-8")
    b.add_files("files", str(src / "*"), root=str(src))

    with pytest.raises(laceleaf.LaceleafError) as exc_pdf:
        b["files"].filter("file = 'doc.pdf'").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="bad1", strict=True)
    assert exc_pdf.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError) as exc_txt:
        b["files"].filter("file = 'note.txt'").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="bad2", strict=True)
    assert exc_txt.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError) as exc_pt:
        b["files"].filter("file = 'note.txt'").run(laceleaf_tools.page_text(), into="bad3", strict=True)
    assert exc_pt.value.code == "invalid_argument"


def test_read_pages_and_ocr_on_image_only_collection(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]], ocr_engine2: list[tuple[int, int]]
) -> None:
    src = tmp_path / "shots"
    src.mkdir()
    _make_png(src / "a.png")
    _make_png(src / "b.jpg")
    b.add_files("shots", str(src / "*"), root=str(src))

    # ocr=None leaves all images pending
    pages = laceleaf_tools.read_pages(b, "shots", ocr=None)
    assert pages.rows() == []
    pending = sorted(b["page_text_pending"].rows(), key=lambda r: r["file"])
    assert [(r["file"], r["page"], r["reason"]) for r in pending] == [
        ("a.png", None, "image"),
        ("b.jpg", None, "image"),
    ]
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 2, "embedded": 0, "ocr_done": 0, "pending": 2}
    assert len(ocr_calls) == 0

    # ocr() reads all pending images
    pages = laceleaf_tools.ocr(b, "shots", engine=ENGINE)
    rows = sorted(pages.rows(), key=lambda r: r["file"])
    assert [(r["file"], r["page"], r["method"]) for r in rows] == [
        ("a.png", None, f"ocr:{ENGINE}"),
        ("b.jpg", None, f"ocr:{ENGINE}"),
    ]
    assert b["page_text_pending"].rows() == []
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 2, "embedded": 0, "ocr_done": 2, "pending": 0}
    assert len(ocr_calls) == 2

    # Rerun with reuse=True does zero extra OCR calls
    laceleaf_tools.read_pages(b, "shots", ocr=ENGINE)
    laceleaf_tools.ocr(b, "shots", engine=ENGINE)
    assert len(ocr_calls) == 2

    # Re-OCR a single selected image via pages=
    laceleaf_tools.ocr(b, "shots", engine=ENGINE2, pages=b["shots"].filter("file = 'a.png'"))
    rows2 = {r["file"]: r for r in b["page_text"].rows()}
    assert rows2["a.png"]["method"] == f"ocr:{ENGINE2}"
    assert rows2["b.jpg"]["method"] == f"ocr:{ENGINE}"
    assert len(ocr_engine2) == 1


def test_read_pages_mixed_folder_and_growth_transitions(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]], ocr_engine2: list[tuple[int, int]]
) -> None:
    src = tmp_path / "mix"
    src.mkdir()
    make_pdf(src / "memo.pdf", ["Harbor Pumps invoice total 420"])
    make_pdf(src / "scan.pdf", [""])
    (src / "readme.txt").write_text("ignored by read_pages", encoding="utf-8")
    b.add_files("files", str(src / "*"), root=str(src))

    # Start PDF-only: no companion _images_* layers created
    laceleaf_tools.read_pages(b, "files", ocr=ENGINE)
    assert "page_text_images_embedded" not in b.names()
    assert "page_text_images_ocr" not in b.names()
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}
    assert len(ocr_calls) == 1

    # Add a PNG to the same collection -> mixed folder
    _make_png(src / "receipt.png")
    b.add_files("files", str(src / "*"), root=str(src))
    assert len(b.pages("files").rows()) == 2  # b.pages() still PDF-only

    pages = laceleaf_tools.read_pages(b, "files", ocr=ENGINE)
    rows = sorted(pages.rows(), key=lambda r: (r["file"], r["page"] or 0))
    assert [(r["file"], r["page"], r["method"]) for r in rows] == [
        ("memo.pdf", 1, "embedded"),
        ("receipt.png", None, f"ocr:{ENGINE}"),
        ("scan.pdf", 1, f"ocr:{ENGINE}"),
    ]
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 3, "embedded": 1, "ocr_done": 2, "pending": 0}
    assert len(ocr_calls) == 2  # scan.pdf reused, only receipt.png ran

    # Explicit ocr(..., pages=b["page_text"].filter(...)) across both a PDF page and an image
    laceleaf_tools.ocr(
        b, "files", engine=ENGINE2, pages=b["page_text"].filter("file IN ('scan.pdf', 'receipt.png')")
    )
    rows2 = {r["file"]: r for r in b["page_text"].rows()}
    assert rows2["scan.pdf"]["method"] == f"ocr:{ENGINE2}"
    assert rows2["receipt.png"]["method"] == f"ocr:{ENGINE2}"
    assert rows2["memo.pdf"]["method"] == "embedded"
    assert len(ocr_engine2) == 2


def test_image_only_then_add_pdf_growth(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    src = tmp_path / "grow"
    src.mkdir()
    _make_png(src / "first.png")
    b.add_files("files", str(src / "*"), root=str(src))
    laceleaf_tools.read_pages(b, "files", ocr=ENGINE)
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 1, "embedded": 0, "ocr_done": 1, "pending": 0}

    make_pdf(src / "second.pdf", ["Added PDF later"])
    b.add_files("files", str(src / "*"), root=str(src))
    laceleaf_tools.read_pages(b, "files", ocr=ENGINE)
    rows = sorted(b["page_text"].rows(), key=lambda r: r["file"])
    assert [(r["file"], r["page"], r["method"]) for r in rows] == [
        ("first.png", None, f"ocr:{ENGINE}"),
        ("second.pdf", 1, "embedded"),
    ]
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 2, "embedded": 1, "ocr_done": 1, "pending": 0}
    assert len(ocr_calls) == 1  # first.png reused


def test_auto_engine_works_on_images_and_mixed_folder(
    b: laceleaf.Bucket, tmp_path: Path, lang_engine: list[tuple[str | None, tuple[int, int]]]
) -> None:
    src = tmp_path / "auto"
    src.mkdir()
    _make_png(src / "cyr.png", size=(180, 90))
    make_pdf(src / "scan.pdf", [""])
    b.add_files("files", str(src / "*"), root=str(src))

    laceleaf_tools.read_pages(b, "files", ocr=None)
    pages = laceleaf_tools.ocr(b, "files", engine=f"{LANG_ENGINE}:auto")
    rows = {r["file"]: r for r in pages.rows()}
    assert rows["cyr.png"]["method"] == f"ocr:{LANG_ENGINE}:cyrillic"
    assert rows["scan.pdf"]["method"] == f"ocr:{LANG_ENGINE}:cyrillic"
    assert "кириллица" in rows["cyr.png"]["text"]


def test_derived_video_frames_search_highlights_and_chain(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    """Exact video_frames workflow: derived Document PNG -> read_pages -> search(highlights=True) -> chain to source."""
    src = tmp_path / "vids"
    src.mkdir()
    (src / "clip.txt").write_text("placeholder clip source", encoding="utf-8")
    b.add_files("clips", str(src / "*"), root=str(src))

    @laceleaf.tool(columns={"t0": float, "t1": float, "image": laceleaf.Document})
    def fake_frames(unit: laceleaf.File) -> dict[str, Any]:
        buf = BytesIO()
        Image.new("RGB", (320, 180), (255, 255, 255)).save(buf, format="PNG")
        cite = unit.cite()
        return {
            "key": "f0",
            "t0": 4.0,
            "t1": 6.0,
            "cite": cite,
            "image": unit.new_document(buf.getvalue(), "frame.png", cite=cite),
        }

    b["clips"].run(fake_frames, into="frames", strict=True)
    assert "frames.image" in b.names()

    frame_text = laceleaf_tools.read_pages(b, "frames.image", into="frame_text", ocr=ENGINE)
    assert len(frame_text.rows()) == 1

    hits = b["frame_text"].search("trading partner", highlights=True).rows()
    assert len(hits) == 1
    hit = hits[0]
    assert hit["page"] is None
    assert len(hit["highlights"]) == 1
    hl = hit["highlights"][0]
    assert hl["page"] is None
    assert pytest.approx(hl["x0"], abs=1e-4) == 0.24
    assert pytest.approx(hl["x1"], abs=1e-4) == 0.54

    # Citation resolves surface to the PNG frame and chains back to the source clip file
    cite = b.cite(hit["unit_ref"], quote="trading partner")
    d = cite.to_dict(highlights=True)
    assert d["status"] == "located"
    assert d["surface"]["page"] is None
    assert d["surface"]["unit_ref"].startswith("_files__frames.image:")
    assert len(d["highlights"]) == 1
    chain = cite.chain()
    assert len(chain) == 3
    assert chain[-1].found_in == "clip.txt"

    # Surface rendering and UI page URL work directly with page=None
    rendered = b.render_surface(hit["unit_ref"], page=hit["page"])
    assert rendered.exists()
    url = laceleaf.ui.page_url(hit["unit_ref"], page=hit["page"])
    assert "page=" not in url


def test_replaced_and_removed_image_updates_views_and_reruns_only_changed(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    src = tmp_path / "sync_imgs"
    src.mkdir()
    _make_png(src / "a.png", size=(100, 60), color=(200, 200, 200))
    _make_png(src / "b.png", size=(120, 60), color=(210, 210, 210))
    b.sync_folder("shots", src)
    laceleaf_tools.read_pages(b, "shots", ocr=ENGINE)
    assert len(ocr_calls) == 2
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 2, "embedded": 0, "ocr_done": 2, "pending": 0}

    # Replace only a.png: b.png is reused, only a.png reruns
    _make_png(src / "a.png", size=(140, 70), color=(180, 190, 200))
    b.sync_folder("shots", src)
    laceleaf_tools.read_pages(b, "shots", ocr=ENGINE)
    assert len(ocr_calls) == 3
    assert ocr_calls[-1] == (140, 70)
    assert sorted(r["file"] for r in b["page_text"].rows()) == ["a.png", "b.png"]

    # Remove b.png: disappears from page_text and coverage
    (src / "b.png").unlink()
    b.sync_folder("shots", src)
    laceleaf_tools.read_pages(b, "shots", ocr=ENGINE)
    assert [r["file"] for r in b["page_text"].rows()] == ["a.png"]
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 1, "embedded": 0, "ocr_done": 1, "pending": 0}
    assert len(ocr_calls) == 3  # a.png still reused


def test_blank_image_ocr_counts_as_done_and_can_be_redone(
    b: laceleaf.Bucket, tmp_path: Path, ocr_engine2: list[tuple[int, int]]
) -> None:
    blank_engine = "test_image_blank_ocr"
    laceleaf_tools.register_ocr_engine(blank_engine, lambda _img: [], version="1")
    try:
        src = tmp_path / "blank"
        src.mkdir()
        _make_png(src / "empty.png")
        b.add_files("shots", str(src / "*"), root=str(src))

        pages = laceleaf_tools.read_pages(b, "shots", ocr=blank_engine)
        assert pages.rows() == []
        assert b["page_text_pending"].rows() == []
        assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 1, "embedded": 0, "ocr_done": 1, "pending": 0}

        # Explicit redo with another engine replaces the empty OCR row
        pages2 = laceleaf_tools.ocr(b, "shots", engine=ENGINE2, pages=b["shots"])
        assert [(r["file"], r["method"], r["text"]) for r in pages2.rows()] == [
            ("empty.png", f"ocr:{ENGINE2}", "REOCR SECOND ENGINE")
        ]
        assert len(ocr_engine2) == 1
    finally:
        laceleaf_tools.unregister_ocr_engine(blank_engine)


def test_read_pages_projected_unit_ref_and_narrowed_rerun(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    """Projected unit_ref selections resolve images on fresh runs and scope both sides on narrowed reruns (#15033)."""
    src = tmp_path / "proj"
    src.mkdir()
    _make_png(src / "receipt.png")
    b.add_files("files", str(src / "*"), root=str(src))

    # Fresh bucket: projected unit_ref over one image still finds and OCRs it
    pages = laceleaf_tools.read_pages(b, b["files"].project("unit_ref"), ocr=ENGINE)
    assert [(r["file"], r["page"], r["method"]) for r in pages.rows()] == [
        ("receipt.png", None, f"ocr:{ENGINE}"),
    ]
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 1, "embedded": 0, "ocr_done": 1, "pending": 0}
    assert len(ocr_calls) == 1

    # Add a PDF and second image, read all three together
    make_pdf(src / "memo.pdf", ["Harbor memo text"])
    _make_png(src / "other.png")
    b.add_files("files", str(src / "*"), root=str(src))
    all_pages = laceleaf_tools.read_pages(b, "files", ocr=ENGINE)
    assert sorted((r["file"], r["page"]) for r in all_pages.rows()) == [
        ("memo.pdf", 1),
        ("other.png", None),
        ("receipt.png", None),
    ]
    assert len(ocr_calls) == 2  # receipt.png reused, only other.png ran

    # Narrowed rerun into same target over PDF-only projected unit_ref excludes images
    pdf_only = laceleaf_tools.read_pages(
        b, b["files"].filter("file LIKE '%.pdf'").project("unit_ref"), ocr=ENGINE
    )
    assert [(r["file"], r["page"], r["method"]) for r in pdf_only.rows()] == [
        ("memo.pdf", 1, "embedded"),
    ]
    # The saved views still cover the whole project; only the returned relation is narrowed.
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 3, "embedded": 1, "ocr_done": 2, "pending": 0}
    assert b["page_text_pending"].rows() == []

    # Narrowed rerun over a single image projected unit_ref returns only that image (reusing cached OCR)
    one_img = laceleaf_tools.read_pages(
        b, b["files"].filter("file = 'receipt.png'").project("unit_ref"), ocr=ENGINE
    )
    assert [(r["file"], r["page"], r["method"]) for r in one_img.rows()] == [
        ("receipt.png", None, f"ocr:{ENGINE}"),
    ]
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 3, "embedded": 1, "ocr_done": 2, "pending": 0}
    assert len(ocr_calls) == 2

    # Whole-collection rerun restores all three with full cache reuse
    restored = laceleaf_tools.read_pages(b, "files", ocr=ENGINE)
    assert sorted((r["file"], r["page"]) for r in restored.rows()) == [
        ("memo.pdf", 1),
        ("other.png", None),
        ("receipt.png", None),
    ]
    assert len(ocr_calls) == 2


def test_narrowed_read_pages_does_not_ocr_excluded_pdfs_or_images(
    b: laceleaf.Bucket,
    tmp_path: Path,
    ocr_calls: list[tuple[int, int]],
    lang_engine: list[tuple[str | None, tuple[int, int]]],
) -> None:
    """Narrowed read_pages(..., ocr=...) only sends selected units to the OCR engine, including :auto (#15044)."""
    src = tmp_path / "narrow_calls"
    src.mkdir()
    _make_png(src / "frame.png", size=(200, 100))
    make_pdf(src / "scan.pdf", [""])
    b.add_files("files", str(src / "*"), root=str(src))

    # Gate all files without OCR
    laceleaf_tools.read_pages(b, "files", ocr=None)
    assert ocr_calls == []

    # Narrowed PNG-only run must OCR ONLY frame.png, never scan.pdf
    png_only = laceleaf_tools.read_pages(
        b, b["files"].filter("file LIKE '%.png'").project("unit_ref"), ocr=ENGINE
    )
    assert [(r["file"], r["page"]) for r in png_only.rows()] == [("frame.png", None)]
    assert ocr_calls == [(200, 100)]

    # Narrowed :auto PNG-only run on a fresh target must probe/OCR ONLY frame.png, never scan.pdf
    laceleaf_tools.read_pages(b, "files", into="auto_t", ocr=None)
    auto_png = laceleaf_tools.read_pages(
        b, b["files"].filter("file LIKE '%.png'").project("unit_ref"), into="auto_t", ocr=f"{LANG_ENGINE}:auto"
    )
    assert [(r["file"], r["page"], r["method"]) for r in auto_png.rows()] == [
        ("frame.png", None, f"ocr:{LANG_ENGINE}:cyrillic"),
    ]
    assert all(size == (200, 100) for _lang, size in lang_engine)

    # Symmetric reverse: narrowed PDF-only run must OCR ONLY scan.pdf, never frame.png
    laceleaf_tools.read_pages(b, "files", into="pdf_t", ocr=None)
    ocr_calls.clear()
    pdf_only = laceleaf_tools.read_pages(
        b, b["files"].filter("file LIKE '%.pdf'").project("unit_ref"), into="pdf_t", ocr=ENGINE
    )
    assert [(r["file"], r["page"]) for r in pdf_only.rows()] == [("scan.pdf", 1)]
    assert len(ocr_calls) == 1
    assert ocr_calls[0] != (200, 100)





def test_read_pages_on_a_subset_keeps_every_earlier_file_in_the_saved_views(
    b: laceleaf.Bucket, tmp_path: Path, ocr_calls: list[tuple[int, int]]
) -> None:
    """A narrowed call returns only its selection but must not shrink <into>, <into>_pending or <into>_coverage."""
    from conftest import scan_pdf

    src = tmp_path / "docs"
    src.mkdir()
    make_pdf(src / "a.pdf", ["Harbor memo one"])
    make_pdf(src / "b.pdf", ["Harbor memo two", "Harbor memo two again"])
    _make_png(src / "receipt.png")
    b.add_files("files", str(src / "*"), root=str(src))
    laceleaf_tools.read_pages(b, "files", ocr=ENGINE)
    assert len(ocr_calls) == 1  # receipt.png

    make_pdf(src / "c.pdf", ["Canal memo three"])
    scan_pdf(src / "scan.pdf", 2)
    b.add_files("files", str(src / "*"), root=str(src))

    # Read only the new text PDF, without OCR.
    only_c = laceleaf_tools.read_pages(b, b["files"].filter("file = 'c.pdf'"), ocr=None)
    assert sorted(r["file"] for r in only_c.rows()) == ["c.pdf"]
    every = sorted((r["file"], r["page"]) for r in b["page_text"].rows())
    assert every == [("a.pdf", 1), ("b.pdf", 1), ("b.pdf", 2), ("c.pdf", 1), ("receipt.png", None)]
    assert b.search("page_text", "harbor").count() == 3

    # OCR only the scan: earlier files stay visible, and only the scan's pages reach the engine.
    only_scan = laceleaf_tools.read_pages(b, b["files"].filter("file = 'scan.pdf'"), ocr=ENGINE)
    assert sorted({r["file"] for r in only_scan.rows()}) == ["scan.pdf"]
    assert len(ocr_calls) == 3  # receipt once, then the scan's two pages
    files_now = sorted({r["file"] for r in b["page_text"].rows()})
    assert files_now == ["a.pdf", "b.pdf", "c.pdf", "receipt.png", "scan.pdf"]
    assert dict(b["page_text_coverage"].rows()[0]) == {"pages": 7, "embedded": 4, "ocr_done": 3, "pending": 0}
