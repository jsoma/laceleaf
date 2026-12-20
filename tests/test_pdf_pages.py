"""Page counts, page-range documents and page readers, with and without pypdf importable."""
import json

from conftest import make_pdf, pdf_bytes

import laceleaf


def _files(b):
    return {f: (pc, err) for f, pc, err in b.sql("SELECT file, page_count, error FROM inbox").fetchall()}


def test_page_counts_and_unreadable_pdfs_fail_as_corrupt_file(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_pdf(drop / "five.pdf", 5)
    (drop / "empty.pdf").write_bytes(pdf_bytes([]))
    (drop / "locked.pdf").write_bytes(pdf_bytes([b"BT /F1 12 Tf 72 720 Td (secret) Tj ET"], encrypted=True))
    (drop / "broken.pdf").write_bytes(b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog")
    assert b.sync_folder("inbox", drop).summary.added == 4

    files = _files(b)
    assert files["five.pdf"] == (5, None)
    # PDFium 4.30 reports an empty page tree as unreadable; later versions count 0 pages.
    empty_unreadable = files["empty.pdf"][0] is None
    assert files["empty.pdf"] == (0, None) or files["empty.pdf"][1] is not None
    for name in ("locked.pdf", "broken.pdf"):
        assert files[name][0] is None and files[name][1] is not None

    @laceleaf.tool(columns={"pages": int})
    def count(file: laceleaf.File):
        return {"pages": file.page_count}

    res = b["inbox"].run(count, into="counted")
    codes = dict(b.sql("SELECT i.file, s.code FROM inbox i JOIN counted_status s USING (unit_ref)").fetchall())
    empty_code = "corrupt_file" if empty_unreadable else None
    assert codes == {"five.pdf": None, "empty.pdf": empty_code, "locked.pdf": "corrupt_file", "broken.pdf": "corrupt_file"}
    assert res.summary.failed == 2 + empty_unreadable


def test_page_ranges_become_documents_with_their_pages(b, tmp_path):
    pdf = make_pdf(tmp_path / "packet.pdf", [f"Packet page {i}" for i in range(1, 6)])
    b.add_files("packets", [pdf])

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def split(file):
        for key, first, last in (("head", 1, 1), ("middle", 2, 4), ("tail", 5, 5)):
            yield {"key": key, "doc": file.pages(first, last)}

    assert b.run(split, over="packets", into="parts").summary.with_results == 1

    @laceleaf.tool(columns={"pages": int, "texts": str})
    def read(file: laceleaf.File):
        texts = [file.text(n) for n in range(1, file.page_count + 1)]
        return {"pages": file.page_count, "texts": json.dumps(texts)}

    assert b.run(read, over="parts.doc", into="read").summary.with_results == 3
    got = sorted((pages, tuple(json.loads(texts))) for pages, texts in b.sql("SELECT pages, texts FROM read").fetchall())
    assert got == [
        (1, ("Packet page 1",)),
        (1, ("Packet page 5",)),
        (3, ("Packet page 2", "Packet page 3", "Packet page 4")),
    ]
    assert [r[0] for r in b.sql('SELECT page_count FROM "parts.doc" ORDER BY page_count').fetchall()] == [1, 1, 3]


_WITHOUT_PYPDF = """
import json, sys
sys.modules["pypdf"] = None
import laceleaf
pdf, folder = sys.argv[1], sys.argv[2]
with laceleaf.open(folder, create=True) as b:
    b.add_files("packets", [pdf])

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def split(file):
        yield {"key": "middle", "doc": file.pages(2, 3)}

    assert b.run(split, over="packets", into="parts").summary.with_results == 1
    (ref, count), = b.sql('SELECT unit_ref, page_count FROM "parts.doc"').fetchall()
    path = str(b.file_path(ref))
    print(json.dumps([count, b._page_text(path, 1), b._page_text(path, 2)]))
"""


