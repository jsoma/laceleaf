"""RED/acceptance tests for Round 3 Laceleaf fixes (items 1, 2, 3, 5 + Codex #3566)."""
from __future__ import annotations

import functools
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_pdf, make_wav, pdf_bytes
from PIL import Image, ImageDraw, ImageFont

import laceleaf
import laceleaf_tools


def _make_scanned_pdf(path: Path, lines: list[str], *, width: int = 1200, height: int = 360) -> Path:
    """Create a self-contained image-only scanned PDF with crisp dark text lines on white."""
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    y = 60
    for text in lines:
        draw.text((60, y), text, fill="black", font=font)
        y += 90
    img.save(path, "PDF", resolution=150.0)
    return path


# ---- 1. Viewer helper page_boxes (OCR line boxes + PDFium cropped/rotated search) -----


def test_scanned_ocr_typed_lines_and_page_boxes_zero_reocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan = _make_scanned_pdf(
        tmp_path / "scanned.pdf",
        ["NORTHSTAR WATER ALLIANCE CONTRACT", "SECOND WATER ALLIANCE NOTICE"],
    )
    bucket_dir = tmp_path / "bucket"

    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_files("inbox", [scan], root=tmp_path)
        b.pages("inbox").run(laceleaf_tools.ocr_pages, into="page_text")
        txt, lines = b.sql("SELECT text, lines FROM page_text").fetchone()
        assert "WATER ALLIANCE" in txt
        assert isinstance(lines, list) and len(lines) >= 2
        # Typed lines column must be queryable natively via DuckDB unnest(lines) with no computed offsets.
        unnested = b.sql("SELECT l.text, l.x0, l.y0, l.x1, l.y1 FROM page_text, unnest(lines) AS t(l)").fetchall()
        assert len(unnested) == len(lines)
        for l_text, x0, y0, x1, y1 in unnested:
            assert isinstance(l_text, str) and l_text
            assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0
        file_ref = b.sql("SELECT unit_ref FROM inbox").fetchone()[0]

    # Reopen bucket with RapidOCR disabled: page_boxes MUST read stored line detections with zero OCR calls.
    ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")

    def _forbid_ocr(*args, **kwargs):
        raise AssertionError("OCR must not be invoked during page_boxes() after reopen")

    monkeypatch.setattr(ocr_mod, "_get_rapidocr", _forbid_ocr)

    with laceleaf.open(bucket_dir) as b2:
        stored_lines = b2.sql("SELECT lines FROM page_text").fetchone()[0]
        blob = b2.file_path(file_ref)
        boxes = laceleaf_tools.page_boxes(blob, "water alliance", page=1, lines=stored_lines)
        assert len(boxes) == 2
        assert all(isinstance(bx, laceleaf.Box) and bx.page == 1 for bx in boxes)
        assert boxes[0].y0 < boxes[1].y0


def _make_cropped_pdf(path: Path, *, rotate: int = 0) -> Path:
    content = b"BT /F1 12 Tf 72 720 Td (BUDGET) Tj ET BT /F1 12 Tf 72 500 Td (OUTSIDE) Tj ET"
    path.write_bytes(pdf_bytes([content], cropbox=[60, 600, 360, 760], rotate=rotate))
    return path


# ---- 2. Bundled transcribe_audio tool + [audio] extra + cross-process layer reuse ----------


def test_transcribe_audio_recipe_validation_and_cross_process_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_a = make_wav(tmp_path / "meeting_a.wav", 6.0)
    wav_b = tmp_path / "meeting_b.wav"
    shutil.copyfile(wav_a, wav_b)
    pdf_other = make_pdf(tmp_path / "notes.pdf", ["Non-audio document"])

    calls: list[tuple[str, str | None]] = []

    def fake_asr_v1(path: str, *, model: str = "base", language: str | None = None):
        calls.append((model, language))
        return [
            {"t0": 0.5, "t1": 2.5, "text": "Committee called to order."},
            {"t0": 3.0, "t1": 5.5, "text": "Water alliance budget review."},
        ]

    def fake_asr_v2(path: str, *, model: str = "base", language: str | None = None):
        calls.append((model, language))
        return [
            {"t0": 0.5, "t1": 2.5, "text": "Revised transcript opening."},
            {"t0": 3.0, "t1": 5.5, "text": "Revised water alliance budget."},
        ]

    laceleaf_tools.register_transcriber("test_asr", fake_asr_v1, version="1")
    try:
        bucket_dir = tmp_path / "audio_bucket"
        with laceleaf.open(bucket_dir, create=True) as b:
            b.add_files("media", [wav_a, wav_b, pdf_other], root=tmp_path)
            res = b["media"].run(
                laceleaf_tools.transcribe_audio(engine="test_asr", model="base", language="en"),
                into="transcripts",
            )
            # 2 audio files produced 4 timed segments; non-audio PDF skipped cleanly (nothing_found).
            assert res.summary.with_results == 2
            assert res.summary.nothing_found == 1
            # Each named recording is transcribed once.
            assert len(calls) == 2

            rows = b.sql(
                "SELECT file, segment, t0, t1, text, method, cite FROM transcripts ORDER BY file, segment"
            ).fetchall()
            assert len(rows) == 4
            assert rows[0][5] == "asr:test_asr"
            c_a = b.read(rows[0][6])
            c_b = b.read(rows[2][6])
            assert isinstance(c_a.location, laceleaf.TimeRange)
            assert c_a.found_in == "meeting_a.wav" and (c_a.t0, c_a.t1) == (0.5, 2.5)
            assert c_b.found_in == "meeting_b.wav" and (c_b.t0, c_b.t1) == (0.5, 2.5)

            # Dropping first copy leaves second copy's citations readable.
            b.drop_files("media", "meeting_a.wav")
            assert b.read(rows[2][6]).found_in == "meeting_b.wav"

        # Registering v2 under the same name changes the outer recipe: the existing copy reruns with the new one.
        laceleaf_tools.register_transcriber("test_asr", fake_asr_v2, version="2")
        wav_c = tmp_path / "meeting_c.wav"
        shutil.copyfile(wav_a, wav_c)
        with laceleaf.open(bucket_dir) as b2:
            b2.add_files("media", [wav_c], root=tmp_path)
            calls.clear()
            plan_v2 = b2["media"].plan(
                laceleaf_tools.transcribe_audio(engine="test_asr", model="base", language="en"),
                into="transcripts",
            )
            assert plan_v2.rerun == {"tool changed": 2} and plan_v2.reused == 0
            assert len(calls) == 0

            res_v2 = b2["media"].run(
                laceleaf_tools.transcribe_audio(engine="test_asr", model="base", language="en"),
                into="transcripts",
            )
            assert res_v2.summary.with_results == 2
            assert len(calls) == 2
            assert all("Revised" in t for t, in b2.sql("SELECT text FROM transcripts").fetchall())
    finally:
        laceleaf_tools.unregister_transcriber("test_asr")

    # On restart only the new copy requires transcription.
    proc_bucket = tmp_path / "proc_audio_bucket"
    log_file = tmp_path / "asr_calls.jsonl"
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    script = f"""
import json, sys
from pathlib import Path
import laceleaf, laceleaf_tools

log_path = Path({str(log_file)!r})

def stable_asr(path: str, *, model: str = "base"):
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"model": model}}) + "\\n")
    return [{{"t0": 0.0, "t1": 2.0, "text": "Cross process cue."}}]

laceleaf_tools.register_transcriber("proc_asr", stable_asr, version="1")
mode = sys.argv[1]
with laceleaf.open({str(proc_bucket)!r}, create=(mode == "first")) as b:
    target = {str(wav_a)!r} if mode == "first" else {str(wav_b)!r}
    b.add_files("media", [target], root={str(tmp_path)!r})
    b["media"].run(laceleaf_tools.transcribe_audio(engine="proc_asr", model="base"), into="tx")
"""
    script_path = tmp_path / "run_asr.py"
    script_path.write_text(script, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": src_dir}
    p1 = subprocess.run([sys.executable, str(script_path), "first"], env=env, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, p1.stderr
    p2 = subprocess.run([sys.executable, str(script_path), "second"], env=env, capture_output=True, text=True, check=False)
    assert p2.returncode == 0, p2.stderr
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 2
    assert not (proc_bucket / "cache" / "audio").exists()

    # Unsupported language= is rejected before execution when engine does not declare language.
    def no_lang_asr(path: str):
        return [{"t0": 0.0, "t1": 1.0, "text": "Hi"}]

    def bad_seg_asr(path: str):
        return [{"t0": 3.0, "t1": 1.0, "text": "Inverted range"}]

    laceleaf_tools.register_transcriber("no_lang_asr", no_lang_asr, version="1")
    laceleaf_tools.register_transcriber("bad_seg_asr", bad_seg_asr, version="1")
    try:
        with pytest.raises(laceleaf.LaceleafError) as exc_lang:
            laceleaf_tools.transcribe_audio(engine="no_lang_asr", language="fr")
        assert exc_lang.value.code == "invalid_argument"

        with laceleaf.open(tmp_path / "bad_seg_bucket", create=True) as b_bad:
            b_bad.add_files("media", [wav_a, wav_b], root=tmp_path)
            r_bad = b_bad["media"].run(laceleaf_tools.transcribe_audio(engine="bad_seg_asr"), into="bad_tx")
            assert r_bad.summary.failed == 2 and r_bad.summary.with_results == 0
            assert b_bad.sql("SELECT DISTINCT code FROM bad_tx_status").fetchall() == [("invalid_result",)]
            cache_dir = b_bad.path / "cache" / "audio"
            assert not cache_dir.exists() or list(cache_dir.rglob("*.json")) == []
    finally:
        laceleaf_tools.unregister_transcriber("no_lang_asr")
        laceleaf_tools.unregister_transcriber("bad_seg_asr")


# ---- 3. Public cached page renderer b.render_page(ref, dpi) shared with OCR ----------


# ---- 5. Interactive reads: save_view no-op, thread-safe reads, cold vs warm speed ----


def test_line_only_ocr_returns_exact_line_box_via_page_boxes(tmp_path: Path) -> None:
    """Line-only OCR engines store their exact line boxes and page_boxes returns them unchanged."""
    scan = _make_scanned_pdf(tmp_path / "line_only.pdf", ["PLACEHOLDER"])

    def line_only_engine(_image: Image.Image) -> list[dict[str, object]]:
        return [{"text": "III WIDE END", "x0": 0.1, "y0": 0.2, "x1": 0.9, "y1": 0.4}]

    laceleaf_tools.register_ocr_engine("test_line_only", line_only_engine, version="1")
    try:
        bdir = tmp_path / "bucket_test_line_only"
        with laceleaf.open(bdir, create=True) as b:
            b.add_files("docs", [scan], root=tmp_path)
            b.pages("docs").run(laceleaf_tools.ocr_pages(engine="test_line_only"), into="ocr")
            file_ref = b.sql("SELECT unit_ref FROM docs").fetchone()[0]
        with laceleaf.open(bdir) as b2:
            lines = b2.sql("SELECT lines FROM ocr").fetchone()[0]
            boxes = laceleaf_tools.page_boxes(b2.file_path(file_ref), "END", page=1, lines=lines)
            assert len(boxes) == 1
            assert boxes[0].rect == pytest.approx((0.1, 0.2, 0.9, 0.4), abs=1e-6)
    finally:
        laceleaf_tools.unregister_ocr_engine("test_line_only")


def test_highly_compressible_parquet_respects_in_memory_table_budget(tmp_path: Path) -> None:
    """Highly compressible Parquet parts that expand past the memory cap must stay views, not blow past 64 MiB."""
    import pyarrow as pa

    def query_connection_state(b: laceleaf.Bucket) -> tuple[int, set[str]]:
        """IN_MEMORY_TABLE bytes and the `_laceleaf` tables on the connection `b.sql` runs on."""
        con = b._cursor()
        (mem,) = con.execute(
            "SELECT coalesce(sum(memory_usage_bytes), 0) FROM duckdb_memory() WHERE tag = 'IN_MEMORY_TABLE'"
        ).fetchone()
        tables = {t for (t,) in con.execute("SELECT table_name FROM duckdb_tables() WHERE schema_name = '_laceleaf'").fetchall()}
        return int(mem), tables

    bdir = tmp_path / "compressible_bucket"
    pad = "A" * 3480
    rows = 24_000
    tbl = pa.table({"k": pa.array(range(rows)), "payload": pa.array([f"{i:06d}:{pad}" for i in range(rows)])})
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("big_strings", tbl, key="k")
        b.add_table("small", [{"id": 1}], key="id")

    with laceleaf.open(bdir) as b2:
        assert b2.sql("SELECT count(*) FROM big_strings").fetchone() == (rows,)
        mem, tables = query_connection_state(b2)
        assert mem <= 64 * 1024 * 1024
        assert "big_strings$mat" not in tables
        assert "small$mat" in tables   # the same connection does cache a table that fits

    # Dictionary-encoded Parquet (Codex #3585): small Parquet footer (~416 KB) expanding past 16 MiB per-relation cap.
    dict_dir = tmp_path / "dict_compressible_bucket"
    dict_rows = 10_000
    dict_tbl = pa.table({
        "k": pa.array(range(dict_rows)),
        "txt": pa.array([str(i % 8).zfill(6) + "a" * 3500 for i in range(dict_rows)]),
    })
    with laceleaf.open(dict_dir, create=True) as b3:
        b3.add_table("longtexts", dict_tbl, key="k")

    with laceleaf.open(dict_dir) as b4:
        assert b4.sql("SELECT count(*) FROM longtexts").fetchone() == (dict_rows,)
        mem2, tables2 = query_connection_state(b4)
        assert mem2 <= 16 * 1024 * 1024
        assert "longtexts$mat" not in tables2


def test_asr_cpu_threads_reaches_model_and_partitions_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import laceleaf_tools.media.audio as audio

    created = []

    class Whisper:
        def __init__(self, model, *, cpu_threads, **kwargs):
            created.append(cpu_threads)

        def transcribe(self, path, **kwargs):
            return [SimpleNamespace(start=0, end=1, text="hello")], None

    monkeypatch.setattr(audio, "_whisper_model", functools.cache(audio._whisper_model.__wrapped__))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Whisper))
    wav = make_wav(tmp_path / "test.wav", 2)
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        files = b.add_files("media", [wav])
        result = files.run(laceleaf_tools.transcribe_audio(), into="tx", strict=True)
        assert result.summary.processed == 1
        tuned = laceleaf_tools.transcribe_audio(cpu_threads=3)
        assert files.run(tuned, into="tx", strict=True).summary.reused == 1
        for name in ("next.wav", "last.wav"):
            files = b.add_files("media", [make_wav(tmp_path / name, 2)])
            assert files.run(tuned, into="tx", strict=True).summary.processed == 1
    assert created == [0, 3]
    for invalid in (True, -1, "2"):
        with pytest.raises(laceleaf.LaceleafError, match="cpu_threads"):
            laceleaf_tools.transcribe_audio(cpu_threads=invalid)
