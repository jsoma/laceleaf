"""PR 1 tests: byte-first media probing, restricted PyAV opener, scoped sync, format views, and zero-churn add_table."""
from __future__ import annotations

import os
import stat
import struct
import wave
import zipfile
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from PIL import Image

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.media import blobs
from laceleaf.media import formats as media


def _make_pdf(path: Path, texts: list[str]) -> Path:
    """Write a minimal valid multi-page PDF using pypdfium2-compatible raw PDF syntax."""
    objs: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    for txt in texts:
        esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET".encode("latin-1")
        content_id = add_obj(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        page_ids.append(
            add_obj(
                f"<< /Type /Page /Parent __PAGES__ 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
            )
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    pages_id = add_obj(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode())
    objs = [o.replace(b"__PAGES__", str(pages_id).encode()) for o in objs]
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objs, 1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode())
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(out))
    return path


def _make_wav(path: Path, seconds: float = 0.5) -> Path:
    rate = 8000
    n = int(rate * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack("<" + "h" * n, *([0] * n)))
    return path


def _make_mp4(path: Path, *, with_audio: bool, seconds: float = 0.5) -> Path:
    with av.open(str(path), mode="w") as out:
        vstream = out.add_stream("mpeg4", rate=4)
        vstream.width = 16
        vstream.height = 16
        vstream.pix_fmt = "yuv420p"
        astream = out.add_stream("aac", rate=16000) if with_audio else None
        for i in range(max(1, int(seconds * 4))):
            arr = np.full((16, 16, 3), (i * 50) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in vstream.encode(frame):
                out.mux(pkt)
        for pkt in vstream.encode():
            out.mux(pkt)
        if astream is not None:
            aframe = av.AudioFrame.from_ndarray(np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono")
            aframe.sample_rate = 16000
            for _ in range(8):
                for pkt in astream.encode(aframe):
                    out.mux(pkt)
            for pkt in astream.encode():
                out.mux(pkt)
    return path


def _make_mp3_with_cover_art(path: Path) -> Path:
    """Write a real MP3 with an ID3v2.3 APIC attached_pic cover image."""
    import io

    raw_mp3 = path.with_suffix(".raw.mp3")
    try:
        with av.open(str(raw_mp3), mode="w", format="mp3") as out:
            astream = out.add_stream("mp3", rate=16000)
            aframe = av.AudioFrame.from_ndarray(np.zeros((1, 1152), dtype=np.float32), format="fltp", layout="mono")
            aframe.sample_rate = 16000
            for _ in range(8):
                for pkt in astream.encode(aframe):
                    out.mux(pkt)
            for pkt in astream.encode():
                out.mux(pkt)
        mp3_bytes = raw_mp3.read_bytes()
    finally:
        raw_mp3.unlink(missing_ok=True)

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(200, 10, 10)).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    # ID3v2.3 APIC frame: encoding(0) + mime\0 + pic_type(3=cover) + desc\0 + image_bytes
    apic_body = b"\x00image/png\x00\x03\x00" + png_bytes
    apic_frame = b"APIC" + struct.pack(">I", len(apic_body)) + b"\x00\x00" + apic_body
    # Syncsafe 28-bit size for ID3v2.3 header
    sz = len(apic_frame)
    syncsafe = bytes([(sz >> 21) & 0x7F, (sz >> 14) & 0x7F, (sz >> 7) & 0x7F, sz & 0x7F])
    id3_header = b"ID3\x03\x00\x00" + syncsafe + apic_frame
    path.write_bytes(id3_header + mp3_bytes)
    return path


def test_media_probe_edge_cases_and_extensionless_page_image(tmp_path: Path) -> None:  # noqa: PLR0915
    drop = tmp_path / "drop"
    drop.mkdir()

    # 1. Extensionless valid PDF
    _make_pdf(drop / "noext_pdf", ["Filing page one"])
    # 2. BOM + leading comment HTML-404 disguised as .pdf (mentioning %PDF- inside body)
    (drop / "err_404.pdf").write_bytes(
        b"\xef\xbb\xbf<!-- cached error -->\n<!DOCTYPE html><html><body>404: Expected %PDF-1.4</body></html>"
    )
    # 3. Plain .txt starting with %PDF- prose
    (drop / "starts_pdf.txt").write_text("%PDF-1.4 is the header discussed in our memo.\n", encoding="utf-8")
    # 4. Plain .txt mentioning %PDF- later
    (drop / "mentions_pdf.txt").write_text("See appendix: %PDF-1.7 magic bytes.\n", encoding="utf-8")
    # 5. Extensionless 1x1 PNG (must be image, NOT video via png_pipe, and must work with page_image())
    Image.new("RGB", (1, 1), color=(10, 20, 30)).save(drop / "pixel", format="PNG")
    # 6. Multi-page TIFF and WebP
    im1 = Image.new("RGB", (10, 12), color=(1, 2, 3))
    im2 = Image.new("RGB", (10, 12), color=(4, 5, 6))
    im1.save(drop / "scan.tiff", save_all=True, append_images=[im2])
    im1.save(drop / "photo.webp", format="WEBP")
    # 7. Real ZIP disguised as .pdf
    with zipfile.ZipFile(drop / "export.pdf", "w") as zf:
        zf.writestr("data.csv", "id,val\n1,ok\n")
    # 8. Arbitrary binary .bin (must NOT crash PyAV)
    (drop / "rand.bin").write_bytes(bytes(range(256)) * 10)
    # 9. Multi-byte UTF-8 straddling byte 4096
    (drop / "utf8_boundary.txt").write_bytes(b"a" * 4095 + "東京".encode() + b"\n")
    # 10. Silent MP4 video + AV MP4 video + MP3 with attached_pic cover art
    _make_mp4(drop / "silent.mp4", with_audio=False)
    _make_mp4(drop / "hearing.mp4", with_audio=True)
    _make_mp3_with_cover_art(drop / "voice_cover.mp3")
    # 11. 0-byte PDF (must be corrupt PDF with error, NOT valid text/plain)
    (drop / "empty.pdf").write_bytes(b"")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", drop, prefix="foia")
        views_map = b.format_views("files")
        assert set(views_map) == {"pdfs", "images", "audio", "video", "text"}

        rows = {
            r[0]: r[1:]
            for r in b.sql(
                "SELECT file, kind, mime, page_count, has_audio, has_video, error, blob FROM files"
            ).fetchall()
        }
        assert rows["foia/noext_pdf"][:3] == ("pdf", "application/pdf", 1)
        assert rows["foia/noext_pdf"][5] is None
        assert rows["foia/noext_pdf"][6].endswith(".pdf")

        assert rows["foia/err_404.pdf"][:2] == ("text", "text/html")
        assert rows["foia/err_404.pdf"][5] is None

        assert rows["foia/starts_pdf.txt"][:2] == ("text", "text/plain")
        assert rows["foia/mentions_pdf.txt"][:2] == ("text", "text/plain")
        assert rows["foia/utf8_boundary.txt"][:2] == ("text", "text/plain")

        assert rows["foia/pixel"][:2] == ("image", "image/png")
        assert rows["foia/pixel"][6].endswith(".png")
        assert rows["foia/scan.tiff"][:2] == ("image", "image/tiff")
        assert rows["foia/photo.webp"][:2] == ("image", "image/webp")

        assert rows["foia/export.pdf"][:2] == ("other", "application/zip")
        assert rows["foia/rand.bin"][0] == "other"

        assert rows["foia/silent.mp4"][:2] == ("video", "video/mp4")
        assert rows["foia/silent.mp4"][3:5] == (False, True)
        assert rows["foia/hearing.mp4"][:2] == ("video", "video/mp4")
        assert rows["foia/hearing.mp4"][3:5] == (True, True)

        assert rows["foia/voice_cover.mp3"][0] == "audio"
        assert rows["foia/voice_cover.mp3"][3:5] == (True, False)

        assert rows["foia/empty.pdf"][:3] == ("pdf", "application/pdf", None)
        assert rows["foia/empty.pdf"][5] is not None

        # Extensionless PNG bbox citation must resolve page_image() cleanly
        @laceleaf.tool(columns={"tag": str})
        def box_img(f: laceleaf.File) -> dict[str, Any]:
            return {"tag": "ok", "cite": f.cite(bbox=(0.0, 0.0, 1.0, 1.0))}

        b["images"].filter("file = 'foia/pixel'").run(box_img, into="img_boxes")
        cite_ref = b.sql("SELECT cite FROM img_boxes").fetchone()[0]
        img_path = b.read(cite_ref).page_image()
        assert img_path.is_file() and img_path.suffix == ".png"

        # Corrupt 0-byte replacement invalidates prior PDF citation
        @laceleaf.tool(columns={"txt": str})
        def read_p(p: laceleaf.Page) -> dict[str, Any]:
            first_word = p.text().split()[0]
            return {"txt": p.text(), "cite": p.cite(first_word)}

        b.pages("files").run(read_p, into="p_txt")
        old_cite = b.sql("SELECT cite FROM p_txt").fetchone()[0]
        assert b.read(old_cite).quote == "Filing"
        (drop / "noext_pdf").write_bytes(b"corrupt pdf bytes")
        # Rename or replace with .pdf-named corrupt bytes to verify corrupt replacement
        _make_pdf(drop / "docket.pdf", ["Docket text"])
        b.sync_folder("files", drop, prefix="foia")
        b.pages("files").run(read_p, into="p_txt")
        docket_cite = b.sql("SELECT cite FROM p_txt WHERE file = 'foia/docket.pdf'").fetchone()[0]
        (drop / "docket.pdf").write_bytes(b"")
        b.sync_folder("files", drop, prefix="foia")
        with pytest.raises(LaceleafError) as exc_info:
            b.read(docket_cite)
        assert exc_info.value.code == "gone"
        docket_row = b.sql("SELECT kind, page_count, error FROM files WHERE file = 'foia/docket.pdf'").fetchone()
        assert docket_row is not None and docket_row[0] == "pdf" and docket_row[1] is None and docket_row[2]


def test_probe_duration_uses_restricted_av_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _make_wav(tmp_path / "clip.wav", 0.5)
    seen_options: list[dict[str, Any]] = []
    real_open = av.open

    def spy_open(file_obj: Any, *args: Any, **kwargs: Any) -> Any:
        seen_options.append(dict(kwargs.get("options") or {}))
        assert not hasattr(file_obj, "name")
        return real_open(file_obj, *args, **kwargs)

    monkeypatch.setattr(av, "open", spy_open)
    dur = blobs.probe_duration(wav, "clip.wav")
    assert dur > 0
    assert seen_options and seen_options[-1] == {"protocol_whitelist": ""}

    seen_options.clear()
    probe = media.inspect_file(wav, "clip.wav")
    assert probe.kind == "audio" and probe.has_audio is True and probe.has_video is False
    assert seen_options and seen_options[-1] == {"protocol_whitelist": ""}


def test_scoped_sync_invariants_symlinks_eacces_and_single_folder_contract(tmp_path: Path) -> None:
    other_dir = tmp_path / "other"
    county_dir = tmp_path / "county"
    outside_dir = tmp_path / "outside"
    for d in (other_dir, county_dir, outside_dir):
        d.mkdir(parents=True)

    (other_dir / "o.txt").write_text("other\n", encoding="utf-8")
    (county_dir / "c1.txt").write_text("county one\n", encoding="utf-8")
    ext_file = outside_dir / "ext.txt"
    ext_file.write_text("external target\n", encoding="utf-8")
    (other_dir / "link.txt").symlink_to(ext_file)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        # 1. External symlink works in sync_folder
        b.sync_folder("files", other_dir, prefix="other")
        assert sorted(r[0] for r in b.sql("SELECT file FROM files").fetchall()) == ["other/link.txt", "other/o.txt"]

        # 2. A second folder or manual add_files into the same synced collection is refused
        with pytest.raises(LaceleafError, match="already mirrors") as err_second:
            b.sync_folder("files", county_dir, prefix="county")
        assert err_second.value.code == "invalid_argument"

        manual_file = tmp_path / "manual_note.txt"
        manual_file.write_text("manual\n", encoding="utf-8")
        with pytest.raises(LaceleafError, match="synced collection") as err_manual:
            b.add_files("files", {"manual/memo.txt": manual_file})
        assert err_manual.value.code == "invalid_argument"

        # 3. Unreadable symlink target (EACCES) fails closed and preserves existing rows (when non-root)
        if os.geteuid() != 0:
            os.chmod(outside_dir, 0)
            try:
                with pytest.raises(LaceleafError, match="could not read"):
                    b.sync_folder("files", other_dir, prefix="other")
                assert "other/link.txt" in dict(b.sql("SELECT file, scope FROM files").fetchall())
            finally:
                os.chmod(outside_dir, stat.S_IRWXU)

        # 4. add_files(directory) with external symlink works in a manual collection, and refuses sync_folder
        b.add_files("manual_dir", other_dir)
        assert sorted(r[0] for r in b.sql("SELECT file FROM manual_dir").fetchall()) == ["link.txt", "o.txt"]
        with pytest.raises(LaceleafError, match="manually added") as err_sync:
            b.sync_folder("manual_dir", other_dir)
        assert err_sync.value.code == "invalid_argument"


def test_single_folder_resync_and_format_views_are_zero_churn(tmp_path: Path) -> None:
    root_dir = tmp_path / "root"
    sub_dir = root_dir / "sub"
    sub_dir.mkdir(parents=True)
    (root_dir / "top.txt").write_text("top\n", encoding="utf-8")
    (sub_dir / "nested.txt").write_text("nested\n", encoding="utf-8")

    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.sync_folder("files", root_dir)
        with pytest.raises(LaceleafError, match="already mirrors"):
            b.sync_folder("files", sub_dir, prefix="sub")
        s = b.sync_folder("files", root_dir).summary
        assert s.added == 0 and s.changed == 0 and s.removed == 0 and s.unchanged == 2

        # Idempotent no-op sync + format_views do NOT bump the catalog revision
        b.format_views("files")
        v_before = b.catalog.head_revision()
        b.sync_folder("files", root_dir)
        b.format_views("files")
        assert b.catalog.head_revision() == v_before


def test_add_table_noop_holds_manifest_version_next_id_and_inode_steady(tmp_path: Path) -> None:
    """Regression for #4161/#4166: repeated identical keyed add_table must be a zero-churn no-op."""
    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("items", [{"id": 1, "value": "unchanged"}], key="id")
        ref_before = b.sql("SELECT unit_ref FROM items").fetchone()[0]
        v_before = b.catalog.head_revision()
        with b.catalog.read() as rev:
            parts_before = rev.relations["items"].parts
        data_files_before = sorted(p.name for p in (bdir / "data" / "items").iterdir())

    with laceleaf.open(bdir) as b2:
        s = b2.add_table("items", [{"id": 1, "value": "unchanged"}], key="id").summary
        assert s.added == 0 and s.changed == 0 and s.unchanged == 1 and s.removed == 0
        assert b2.sql("SELECT unit_ref FROM items").fetchone()[0] == ref_before
        assert b2.catalog.head_revision() == v_before
        with b2.catalog.read() as rev:
            assert rev.relations["items"].parts == parts_before
        assert sorted(p.name for p in (bdir / "data" / "items").iterdir()) == data_files_before

        # Subsequent changed value still upserts normally and bumps revision once
        s2 = b2.add_table("items", [{"id": 1, "value": "updated"}], key="id").summary
        assert s2.changed == 1
        assert b2.sql("SELECT unit_ref, value FROM items").fetchone() == ("items:1.1", "updated")
        assert b2.catalog.head_revision() == v_before + 1

        # Next new row gets id 2 (confirming the row counter did not advance during the no-op)
        s3 = b2.add_table("items", [{"id": 2, "value": "second"}], key="id").summary
        assert s3.added == 1
        assert b2.sql("SELECT unit_ref FROM items WHERE id = 2").fetchone() == ("items:2.0",)


def test_separate_collections_keep_synced_folders_independent(tmp_path: Path) -> None:
    """Two synced folders use separate collections; syncing a second folder into an existing collection is refused."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    (dir_a / "courts").mkdir(parents=True)
    dir_b.mkdir()
    (dir_a / "courts" / "a.txt").write_text("from A\n", encoding="utf-8")
    (dir_b / "b.txt").write_text("from B\n", encoding="utf-8")

    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.sync_folder("county_files", dir_a, prefix="county")
        with pytest.raises(LaceleafError, match="already mirrors"):
            b.sync_folder("county_files", dir_b, prefix="county/courts")

        b.sync_folder("court_files", dir_b, prefix="county/courts")
        v_before = b.catalog.head_revision()
        s = b.sync_folder("county_files", dir_a, prefix="county").summary
        assert s.added == 0 and s.changed == 0 and s.removed == 0 and s.unchanged == 1
        assert b.catalog.head_revision() == v_before

        (dir_a / "courts" / "a.txt").unlink()
        s2 = b.sync_folder("county_files", dir_a, prefix="county").summary
        assert s2.removed == 1
        assert dict(b.sql("SELECT file, scope FROM county_files").fetchall()) == {}
        assert dict(b.sql("SELECT file, scope FROM court_files").fetchall()) == {
            "county/courts/b.txt": "county/courts",
        }

def test_format_views_is_atomic_and_protects_existing_views(tmp_path: Path) -> None:
    """Codex PR 1 repro (2): format_views validates all targets under one lock and commits atomically."""
    doc = tmp_path / "note.txt"
    doc.write_text("hello\n", encoding="utf-8")
    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.add_files("files", [doc])
        b.save_view("pdfs", "SELECT 777 AS important")
        b.add_table("images", [{"id": 1, "name": "img"}], key="id")

        v_before = b.catalog.head_revision()
        with pytest.raises(LaceleafError) as exc_info:
            b.format_views("files")
        assert exc_info.value.code == "name_collision"
        # User's pdfs view must be untouched, no partial views created, and the catalog unchanged
        assert b.sql("SELECT important FROM pdfs").fetchall() == [(777,)]
        assert set(b.names("view")) == {"pdfs"}
        assert b.catalog.head_revision() == v_before

        # Drop the colliding table: the last declaration wins over the user's differing pdfs view, and all
        # 5 format views commit atomically in a single version bump
        b.drop("images")
        v_before3 = b.catalog.head_revision()
        out = b.format_views("files")
        assert set(out) == {"pdfs", "images", "audio", "video", "text"}
        assert b.catalog.head_revision() == v_before3 + 1
        assert b.sql("SELECT file FROM text").fetchall() == [("note.txt",)]

        # Re-running format_views("files") with identical generated views is a zero-churn no-op
        v_after = b.catalog.head_revision()
        b.format_views("files")
        assert b.catalog.head_revision() == v_after


def test_ascii_junk_pdf_is_sniffed_as_corrupt_file(tmp_path: Path) -> None:
    """Plain-ASCII junk bytes named .pdf must probe as corrupt PDF (code='corrupt_file'), not text/plain."""
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "junk.pdf").write_bytes(b"not a real pdf file")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [drop / "junk.pdf"])
        row = b.sql("SELECT file, kind, mime, page_count, error, code FROM files").fetchone()
        assert row is not None
        assert row[:4] == ("junk.pdf", "pdf", "application/pdf", None)
        assert row[4] == "could not be read as a PDF (no %PDF- header)"
        assert row[5] == "corrupt_file"

        errs = b.errors().rows()
        assert len(errs) == 1
        assert errs[0]["layer"] == "files"
        assert errs[0]["code"] == "corrupt_file"
        assert "no %PDF- header" in errs[0]["message"]
