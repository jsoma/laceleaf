"""Shared pytest fixtures and self-contained synthetic PDF/WAV helpers."""
import json
import os
import struct
import sys
import wave
from pathlib import Path

import pytest

# Tests and the subprocesses they start (cwd=tmp_path) import the laceleaf in this tree, not an installed checkout.
_SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, _SRC)
os.environ["PYTHONPATH"] = os.pathsep.join([_SRC, *(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)])

# One DuckDB and one numpy (BLAS) thread per pytest-xdist worker: otherwise each worker uses every core. numpy reads
# these when it is first imported.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for _threads in ("LACELEAF_DUCKDB_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(_threads, "1")


@pytest.fixture(autouse=True)
def _fresh_byte_facts():
    """Each test starts with an empty process-wide byte-facts cache, so call counts do not depend on test order."""
    from laceleaf.media.byte_facts import BYTE_FACTS
    BYTE_FACTS.clear()


@pytest.fixture
def b(tmp_path):
    import laceleaf
    bucket = laceleaf.open(tmp_path / "bucket", create=True)
    yield bucket
    bucket.close()


def pdf_bytes(contents, *, width=612, height=792, cropbox=None, rotate=0, encrypted=False):
    """Bytes of a minimal PDF with one page per content stream, all sharing a Helvetica font as /F1."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(contents)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(contents)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    extra = (f" /CropBox [{' '.join(map(str, cropbox))}]" if cropbox else "") + (f" /Rotate {rotate}" if rotate else "")
    for i, content in enumerate(contents):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}]{extra}"
            f" /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content))
    trailer = b""
    if encrypted:
        objects.append(b"<< /Filter /Standard /V 1 /R 2 /O <" + b"ab" * 32 + b"> /U <" + b"cd" * 32 + b"> /P -4 >>")
        trailer = b" /Encrypt %d 0 R /ID [<%s> <%s>]" % (len(objects), b"01" * 16, b"01" * 16)
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R%s >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, trailer, xref)
    return bytes(out)


def make_pdf(path, pages):
    """Write a small real PDF whose pages extract as the given strings (or default page labels)."""
    path = Path(path)
    if isinstance(pages, int):
        pages = [f"Page {i} content" for i in range(1, pages + 1)]
    contents = []
    for text in pages:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        contents.append(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
    path.write_bytes(pdf_bytes(contents))
    return path


def scan_pdf(path, pages):
    """Write a PDF of `pages` text-free pages, each filled with a gray `scan_page_number` reads back from its image,
    so a fake OCR engine, which sees only the image, can tell the pages apart."""
    path = Path(path)
    path.write_bytes(pdf_bytes([b"%.2f g 0 0 10000 10000 re f" % (1 - 0.02 * n) for n in range(1, pages + 1)]))
    return path


def scan_page_number(image):
    """The page number of a `scan_pdf` page image (or a crop of one)."""
    return round((255 - image.convert("L").getpixel((0, 0))) / 5.1)


def make_wav(path, seconds, rate=8000):
    """Write a silent mono 16-bit PCM WAV of the given duration in seconds."""
    path = Path(path)
    frames = round(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<h", 0) * frames)
    return path


def found_fields(item):
    out = []
    for name, raw in item.items():
        entry = {"field": name, **raw} if isinstance(raw, dict) and "value" in raw else {"field": name, "value": raw}
        if entry.get("value") is not None:
            out.append(entry)
    return {"found": out}


def flat_reply(obj):
    """A per-field reply (`{field: value}` or `{field: {"value", "quote", ...}}`, or `{"items": [...]}` of them) as
    extract's flat wire JSON, the only shape the model path accepts."""
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        return json.dumps({"items": [found_fields(item) for item in obj["items"]]})
    return json.dumps(found_fields(obj))
