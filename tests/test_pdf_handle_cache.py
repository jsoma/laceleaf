"""The per-file PDFium document cache: one open per file across page reads, stale handles, and eviction."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest

import laceleaf
from laceleaf.media.byte_facts import BYTE_FACTS
from laceleaf.pdfs import ops as pdf_ops
from tests.conftest import make_pdf


def _count_docs(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Count `PdfDocument` constructions and closes where the cache constructs them."""
    seen: dict[str, list[str]] = {"opened": [], "closed": []}
    real = pdfium.PdfDocument

    class Counting(real):  # type: ignore[misc,valid-type]
        def __init__(self, src: Any, *args: Any, **kwargs: Any) -> None:
            seen["opened"].append(str(src))
            self._counted_src: str | None = str(src)
            super().__init__(src, *args, **kwargs)

        def close(self) -> None:
            if self._counted_src is not None:
                seen["closed"].append(self._counted_src)
                self._counted_src = None
            super().close()

    pdf_ops.close_pdf_docs()
    BYTE_FACTS.clear()
    monkeypatch.setattr(pdf_ops.pdfium, "PdfDocument", Counting)
    return seen


def _file(b: laceleaf.Bucket, path: Path, *, copy: bool = True) -> laceleaf.File:
    b.add_files("files", [path], copy=copy)
    ref = b.sql("SELECT unit_ref FROM files WHERE file = ?", [path.name]).fetchone()[0]
    return b["files"].row(ref)


def test_page_loop_opens_the_pdf_once(b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = _file(b, make_pdf(tmp_path / "long.pdf", 200))
    seen = _count_docs(monkeypatch)
    for n in range(1, 201):
        page = f.page(n)
        assert page.text().strip() == f"Page {n} content"
        assert page.image(dpi=10).size[0] > 0
    assert len(seen["opened"]) == 1


def test_copy_false_original_replaced_mid_loop_is_gone(b: laceleaf.Bucket, tmp_path: Path) -> None:
    original = make_pdf(tmp_path / "linked.pdf", ["First page", "Second page"])
    f = _file(b, original, copy=False)
    pdf_ops.close_pdf_docs()
    BYTE_FACTS.clear()
    assert f.page(1).text().strip() == "First page"

    replacement = make_pdf(tmp_path / "other.pdf", ["A replacement that is longer than the original", "Two"])
    st = original.stat()
    os.replace(replacement, original)
    os.utime(original, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    for read in (lambda p: p.text(), lambda p: p.image(dpi=10), lambda p: p.ocr_gate()):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            read(f.page(2))
        assert exc.value.code == "gone"


def test_replaced_file_is_reopened_not_served_from_the_stale_handle(tmp_path: Path) -> None:
    """`copy=True` blobs are content-addressed and never rewritten in place, so the stat check guards any other path
    the helpers read; a replaced file reads its new bytes."""
    path = make_pdf(tmp_path / "doc.pdf", ["Old one", "Old two"])
    assert pdf_ops.pdf_page_text(str(path), 1).strip() == "Old one"
    os.replace(make_pdf(tmp_path / "new.pdf", ["New page one, longer", "New two"]), path)
    assert pdf_ops.pdf_page_text(str(path), 2).strip() == "New two"
    assert pdf_ops.pdf_page_text(str(path), 1).strip() == "New page one, longer"


def test_reading_more_pdfs_than_the_bound_closes_the_oldest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [str(make_pdf(tmp_path / f"f{i}.pdf", [f"File {i}"])) for i in range(pdf_ops.PDF_DOC_CACHE_SIZE + 3)]
    seen = _count_docs(monkeypatch)
    for path in paths:
        assert pdf_ops.pdf_page_text(path, 1).strip().startswith("File")
    assert len(seen["opened"]) == len(paths)
    assert seen["closed"] == paths[:3]
    assert len(seen["opened"]) - len(seen["closed"]) == pdf_ops.PDF_DOC_CACHE_SIZE
    pdf_ops.close_pdf_docs()
    assert sorted(seen["closed"]) == sorted(paths)
