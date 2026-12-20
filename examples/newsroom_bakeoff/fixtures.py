"""Small real fixtures for the newsroom examples: PDFs, PyAV media, Pillow images, and ZIPs."""
from __future__ import annotations

import wave
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import av
import pypdfium2 as pdfium
from PIL import Image


def pdf_bytes(pages: list[str], *, encrypted: bool = False) -> bytes:
    """Minimal valid PDF whose pages extract as the given Helvetica text lines."""
    contents = []
    for text in pages:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        contents.append(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(contents)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(contents)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, content in enumerate(contents):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >>"
            f" /Contents {5 + 2 * i} 0 R >>".encode()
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


def pdf(path: Path, pages: int | list[str] = 3) -> Path:
    texts = [f"{path.stem} page {i}" for i in range(1, pages + 1)] if isinstance(pages, int) else pages
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pdf_bytes(texts))
    return path


def blank_pdf(path: Path, pages: int) -> Path:
    with closing(pdfium.PdfDocument.new()) as doc:
        for _ in range(pages):
            doc.new_page(100, 100).close()
        doc.save(path)
    return path


def video(
    path: Path,
    frames: int,
    *,
    audio: bool = False,
    pts: list[int] | None = None,
    rate: int = 4,
    b_frames: int = 0,
) -> Path:
    """MPEG-4 video at `rate` fps (32x32). `pts` sets explicit timestamps in 1/rate units."""
    with av.open(str(path), "w") as media:
        stream = media.add_stream("mpeg4", rate=rate)
        stream.width = stream.height = 32
        stream.time_base = Fraction(1, rate)
        if b_frames:
            stream.codec_context.max_b_frames = b_frames
        sound = media.add_stream("aac", rate=8000) if audio else None
        for index in range(frames):
            frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (index * 40 % 256, 8, 9)))
            if pts is not None:
                frame.pts = pts[index]
                frame.time_base = Fraction(1, rate)
            media.mux(stream.encode(frame))
        media.mux(stream.encode())
        if sound is not None:
            aframe = av.AudioFrame(format="s16", layout="mono", samples=1024)
            aframe.sample_rate = 8000
            aframe.planes[0].update(bytes(aframe.planes[0].buffer_size))
            media.mux(sound.encode(aframe))
            media.mux(sound.encode())
    return path


def covered_audio(path: Path, container: str) -> Path:
    """MP3 or M4A audio carrying attached_pic cover art (still classified as audio)."""
    with av.open(str(path), "w", format=container) as out:
        audio = out.add_stream("aac" if container == "mp4" else "mp3", rate=44100)
        cover = out.add_stream("mjpeg", rate=1)
        cover.width = cover.height = 32
        cover.pix_fmt = "yuvj420p"
        cover.disposition = av.stream.Disposition.attached_pic
        out.mux(cover.encode(av.VideoFrame.from_image(Image.new("RGB", (32, 32), "red"))))
        out.mux(cover.encode())
        for _ in range(4):
            samples = av.AudioFrame(format="s16", layout="mono", samples=1152)
            samples.sample_rate = 44100
            samples.planes[0].update(bytes(samples.planes[0].buffer_size))
            out.mux(audio.encode(samples))
        out.mux(audio.encode())
    return path


def wav(path: Path, seconds: float = 0.5, rate: int = 8000) -> Path:
    with wave.open(str(path), "wb") as sound:
        sound.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        sound.writeframes(bytes(2 * round(seconds * rate)))
    return path


def archive(path: Path, members: dict[str, str]) -> Path:
    with ZipFile(path, "w") as out:
        for name, body in members.items():
            out.writestr(name, body)
    return path
