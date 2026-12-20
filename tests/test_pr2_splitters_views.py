"""PR 2 and D5: pages()/clips()/frames()/chunks()/units() as lazy selections over views, filtered Relations and SELECTs."""
from fractions import Fraction

import av
import numpy as np
import pytest
from conftest import make_pdf, make_wav
from PIL import Image, TiffImagePlugin

import laceleaf
import laceleaf_tools

# ---- fixtures ---------------------------------------------------------------------------------------------

def make_video(path, pts, *, rate=4, b_frames=0, gop=None, audio_seconds=0.0):
    """32x32 MPEG-4 video. `pts` are display timestamps in 1/rate units (gaps make it variable-rate, a first
    value above zero gives a nonzero start_time). Frame n is filled with grey level `shade(n)`."""
    tb = Fraction(1, rate)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=rate)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        if b_frames:
            stream.codec_context.max_b_frames = b_frames
        if gop:
            stream.codec_context.gop_size = gop
        sound = out.add_stream("aac", rate=8000) if audio_seconds else None
        for n, p in enumerate(pts):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), shade(n), np.uint8), format="rgb24")
            frame.pts, frame.time_base = p, tb
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
        if sound is not None:
            for i in range(int(audio_seconds * 8000 / 1024)):
                samples = av.AudioFrame(format="fltp", layout="mono", samples=1024)
                samples.sample_rate, samples.pts = 8000, i * 1024
                for plane in samples.planes:
                    plane.update(bytes(plane.buffer_size))
                for packet in sound.encode(samples):
                    out.mux(packet)
            for packet in sound.encode():
                out.mux(packet)
    return path


def shade(n):
    return (n * 29 + 20) % 240


def geotiff_bytes(path):
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (1.0, 1.0, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, 10.0, 42.0, 0.0)
    Image.new("L", (8, 4)).save(path, format="TIFF", tiffinfo=tags)
    return path


def spans(rel):
    return [(round(t0, 6), round(t1, 6)) for t0, t1 in rel.order("t0").project("t0, t1").fetchall()]


# ---- pages() and clips() over views, filtered Relations and SELECTs ----------------------------------------

def test_pages_accept_views_filtered_relations_and_selects(b, tmp_path):
    make_pdf(tmp_path / "a.pdf", ["a one", "a two"])
    make_pdf(tmp_path / "b.pdf", ["b one"])
    (tmp_path / "n.txt").write_text("notes")
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "n.txt"])
    b.format_views()

    def pages(target):
        return sorted(b.pages(target).project("file, page").fetchall())

    everything = [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]
    assert pages("files") == pages("pdfs") == pages(b["pdfs"]) == everything
    assert pages(b["files"].filter("file = 'a.pdf'")) == [("a.pdf", 1), ("a.pdf", 2)]
    assert pages(b["pdfs"].filter("file = ?", params=["b.pdf"])) == [("b.pdf", 1)]
    assert pages("SELECT * FROM files WHERE file = 'b.pdf'") == [("b.pdf", 1)]
    assert pages(b.sql("SELECT unit_ref FROM pdfs WHERE file = 'a.pdf'")) == [("a.pdf", 1), ("a.pdf", 2)]
    assert pages(b.pages("pdfs").filter("page = 2")) == [("a.pdf", 2)]   # a page selection keeps its pages
    assert pages(b["text"]) == []
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.pages("no_such_view")
    assert exc.value.code == "unknown_name"
    b.add_table("notes", [{"id": 1, "text": "x"}], key="id")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.pages("notes")
    assert exc.value.code == "invalid_argument" and "notes" in str(exc.value)


def test_clips_accept_views_and_filtered_relations(b, tmp_path):
    make_wav(tmp_path / "long.wav", 1.0)
    make_wav(tmp_path / "short.wav", 0.5)
    b.add_files("files", [tmp_path / "long.wav", tmp_path / "short.wav"])
    b.format_views()
    assert len(b.clips("audio", seconds=0.5).fetchall()) == 3
    picked = b.clips(b["audio"].filter("file = 'short.wav'"), seconds=0.25)
    assert sorted(picked.project("file, t0, t1").fetchall()) == [("short.wav", 0.0, 0.25), ("short.wav", 0.25, 0.5)]


# ---- frames() ---------------------------------------------------------------------------------------------

def frame_rows(rel):
    """(sample time, display interval) of each decoded frame of a video_frames layer, by sample time."""
    bucket = rel
    return [(round(s, 6), round(t0, 6), round(t1, 6)) for s, t0, t1 in bucket.order("clip_t0").project(
        "clip_t0, t0, t1").fetchall()]


def test_frames_are_a_lazy_selection_of_sample_units(b, tmp_path):
    make_video(tmp_path / "clip.mp4", list(range(8)))   # 2 s at 4 fps
    b.add_files("files", tmp_path / "clip.mp4")
    calls = []

    @laceleaf.tool(columns={"t": float})
    def look(clip):
        calls.append(clip.ref)
        return {"t": clip.t0}

    frames = b.frames("files", every=0.5)
    assert [t for t, in frames.order("t0").project("t0").fetchall()] == [0.0, 0.5, 1.0, 1.5]
    # A sample is a clip unit of the file: no new kind of reference.
    assert sorted(frames.project("unit_ref").fetchall()) == sorted(b.clips("files", seconds=0.5).project("unit_ref").fetchall())
    assert sorted(frames.project("unit_ref").fetchall()) == sorted(b.frames("files", fps=2).project("unit_ref").fetchall())
    plan = frames.plan(laceleaf_tools.video_frames, into="sampled")
    assert plan.to_run == 4 and str(plan).startswith("4 clips from 1 file")
    assert frames.plan(look, into="looked").to_run == 4
    assert calls == [] and "sampled" not in b.names() and "looked" not in b.names()

    out = frames.run(laceleaf_tools.video_frames, into="sampled")
    assert frame_rows(out) == [(0.0, 0.0, 0.25), (0.5, 0.5, 0.75), (1.0, 1.0, 1.25), (1.5, 1.5, 1.75)]
    for (doc, t0) in out.project("image, t0").fetchall():
        with Image.open(b.file_path(doc)) as image:
            assert image.format == "JPEG"
            assert abs(image.convert("L").getpixel((16, 16)) - shade(round(t0 * 4))) <= 12, t0
    assert frames.plan(laceleaf_tools.video_frames, into="sampled").to_run == 0   # every sample is reused


def test_a_held_frame_gives_one_image_per_sample_citing_its_display_interval(b, tmp_path):
    # Variable frame rate with B-frames: the second frame is on screen from 0.25 s to 2.25 s.
    make_video(tmp_path / "held.mp4", [0, 1, 9, 10], b_frames=2)
    b.add_files("files", tmp_path / "held.mp4")
    out = b.frames("files", fps=2).run(laceleaf_tools.video_frames, into="sampled")
    assert frame_rows(out) == [
        (0.0, 0.0, 0.25), (0.5, 0.25, 2.25), (1.0, 0.25, 2.25), (1.5, 0.25, 2.25), (2.0, 0.25, 2.25),
        (2.5, 2.5, 2.75)]
    for cite, t0, t1 in out.project("cite, t0, t1").fetchall():
        read = b.read(cite)
        assert (read.found_in, read.t0, read.t1) == ("held.mp4", t0, t1)
    held = {doc for doc, in out.filter("t0 = 0.25").project("image").fetchall()}
    for doc in held:
        with Image.open(b.file_path(doc)) as image:
            assert abs(image.convert("L").getpixel((16, 16)) - shade(1)) <= 12


def test_frames_vfr_with_nonzero_start_are_display_intervals(b, tmp_path):
    # Timestamps start at 10 s; the second frame stays on screen for a whole second.
    make_video(tmp_path / "vfr.mp4", [40, 41, 45, 46], b_frames=2)
    b.add_files("files", tmp_path / "vfr.mp4")
    every = b.run(laceleaf_tools.video_frames, over="files", into="every_frame")
    assert spans(every) == [(0.0, 0.25), (0.25, 1.25), (1.25, 1.5), (1.5, 1.75)]
    for cite, t0, t1 in every.project("cite, t0, t1").fetchall():
        read = b.read(cite)
        assert (read.found_in, read.t0, read.t1) == ("vfr.mp4", t0, t1)
    # Samples at 0, 0.5, 1.0, 1.5: 0.5 and 1.0 both show the long frame and both cite it.
    sampled = b.frames("files", every=0.5).run(laceleaf_tools.video_frames, into="sampled")
    assert frame_rows(sampled) == [(0.0, 0.0, 0.25), (0.5, 0.25, 1.25), (1.0, 0.25, 1.25), (1.5, 1.5, 1.75)]


def test_video_frames_over_a_file_gives_every_frame_in_display_order(b, tmp_path):
    make_video(tmp_path / "b.mp4", list(range(8)), b_frames=2)
    b.add_files("files", tmp_path / "b.mp4")
    frames = b.run(laceleaf_tools.video_frames, over="files", into="frames")
    assert spans(frames) == [(k / 4, (k + 1) / 4) for k in range(8)]
    for n, (doc,) in enumerate(frames.order("t0").project("image").fetchall()):
        with Image.open(b.file_path(doc)) as image:
            assert abs(image.convert("L").getpixel((16, 16)) - shade(n)) <= 12, n


def test_frames_sampling_seeks_through_b_frames_and_matches_full_decode(b, tmp_path):
    # 30 s, 4 fps, keyframe every 8 frames, B-frames: sampling must seek and still land on the shown frame.
    make_video(tmp_path / "long.mp4", list(range(120)), b_frames=2, gop=8)
    b.add_files("files", tmp_path / "long.mp4")
    every = b.frames("files", every=7.3).run(laceleaf_tools.video_frames, into="every")
    assert spans(every) == [(0.0, 0.25), (7.25, 7.5), (14.5, 14.75), (21.75, 22.0), (29.0, 29.25)]
    for n, (t0, doc) in enumerate(b.sql("SELECT t0, image FROM every ORDER BY t0").fetchall()):
        with Image.open(b.file_path(doc)) as image:
            assert abs(image.convert("L").getpixel((16, 16)) - shade(round(t0 * 4))) <= 12, (n, t0)


def test_frames_arguments(b, tmp_path):
    make_video(tmp_path / "clip.mp4", list(range(8)))
    b.add_files("files", tmp_path / "clip.mp4")
    assert len(b.frames("files", every=1.0).fetchall()) == len(b.frames("files", fps=1).fetchall()) == 2
    assert len(b.frames("files", fps=2).fetchall()) == 4
    with pytest.raises(laceleaf.LaceleafError, match="not both"):
        b.frames("files", every=1, fps=1)
    for bad in ({}, {"every": 0}, {"every": -1}, {"fps": float("nan")}, {"every": True}, {"fps": "2"},
                {"fps": 1e7}, {"every": 1e13}):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.frames("files", **bad)
        assert exc.value.code == "invalid_argument", bad
    with pytest.raises(TypeError):
        b.frames("files", into="frames", every=1)


def test_frames_of_short_and_unreadable_videos(b, tmp_path):
    make_video(tmp_path / "one.mp4", [0])   # a single frame: 0.25 s
    (tmp_path / "junk.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100)   # no duration
    b.add_files("files", [tmp_path / "one.mp4", tmp_path / "junk.mp4"])
    assert b.sql("SELECT duration FROM files WHERE file = 'junk.mp4'").fetchone() == (None,)
    frames = b.frames("files", every=1.0)
    assert frames.project("file, t0, t1").fetchall() == [("one.mp4", 0.0, 0.25)]
    assert frames.plan(laceleaf_tools.video_frames, into="f").to_run == 1
    assert frame_rows(frames.run(laceleaf_tools.video_frames, into="f")) == [(0.0, 0.0, 0.25)]
    assert b.frames(b["files"].filter("file = 'junk.mp4'"), every=1.0).fetchall() == []


def test_frames_stop_where_the_video_stream_ends(b, tmp_path):
    # One second of video muxed with three seconds of audio: samples cover the file, frames only the video.
    make_video(tmp_path / "short_video.mp4", [0, 1, 2, 3], audio_seconds=3.0)
    b.add_files("files", tmp_path / "short_video.mp4")
    assert b["files"].project("kind").fetchone() == ("video",)
    frames = b.frames("files", every=0.5)
    assert frames.plan(laceleaf_tools.video_frames, into="sampled").to_run == 6
    out = frames.run(laceleaf_tools.video_frames, into="sampled")
    assert frame_rows(out) == [(0.0, 0.0, 0.25), (0.5, 0.5, 0.75)]
    assert b.sql("SELECT count(*) FROM sampled_status WHERE state = 'failed'").fetchone() == (0,)
    assert spans(b.run(laceleaf_tools.video_frames, over="files", into="all")) == [
        (0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]


def test_frames_refuse_audio_only_files_cleanly(b, tmp_path):
    make_wav(tmp_path / "talk.wav", 1.0)
    b.add_files("files", tmp_path / "talk.wav")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.frames("files", every=0.5)
    assert exc.value.code == "invalid_argument" and "talk.wav" in str(exc.value)
    b.run(laceleaf_tools.video_frames, over="files", into="raw_frames")
    assert b.sql("SELECT state, code FROM raw_frames_status").fetchall() == [("failed", "no_video")]
    b.clips("files", seconds=0.5).run(laceleaf_tools.video_frames, into="clip_frames")
    assert set(b.sql("SELECT state, code FROM clip_frames_status").fetchall()) == {("failed", "no_video")}


def test_frames_on_a_filtered_selection_a_view_and_a_select(b, tmp_path):
    make_video(tmp_path / "a.mp4", [0, 1])
    make_video(tmp_path / "b.mp4", [0, 1, 2])
    make_wav(tmp_path / "talk.wav", 1.0)
    b.add_files("files", [tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "talk.wav"])
    b.format_views()

    def files(rel):
        return sorted({f for f, in rel.project("file").fetchall()})

    picked = b.frames(b["files"].filter("file = 'a.mp4'"), every=0.25)
    assert files(picked) == ["a.mp4"]
    assert len(picked.run(laceleaf_tools.video_frames, into="fa").fetchall()) == 2
    assert files(b.frames("video", every=0.25)) == ["a.mp4", "b.mp4"]
    assert files(b.frames("SELECT * FROM files WHERE file = 'b.mp4'", every=0.25)) == ["b.mp4"]
    assert files(b.frames(b["video"].filter("file = ?", params=["b.mp4"]), every=0.25)) == ["b.mp4"]


def test_frame_recipes_and_citations_survive_reopening(tmp_path):
    make_video(tmp_path / "clip.mp4", list(range(8)))
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_files("files", tmp_path / "clip.mp4")
        b.format_views()
        b.define("sampled", laceleaf_tools.video_frames, over=b.frames("video", every=1.0))
        b.refresh()
        cites = b.sql("SELECT cite FROM sampled ORDER BY t0").fetchall()
    assert len(cites) == 2
    with laceleaf.open(tmp_path / "bucket") as b:
        assert b.plan()["sampled"].to_run == 0
        assert {s for s, in b.sql("SELECT state FROM sampled_status").fetchall()} == {"done"}
        assert [b.read(c).t0 for c, in cites] == [0.0, 1.0]


# ---- chunks() ---------------------------------------------------------------------------------------------

def _assert_chunks_read_back(b, rel, source):
    rows = rel.order("char_start").project("text, char_start, char_end, cite").fetchall()
    assert rows
    for text, start, end, cite in rows:
        read = b.read(cite)
        assert (read.quote, read.start, read.end, read.found_in) == (text, start, end, source)
    return rows


def windows(rel):
    return rel.order("char_start").project("text, char_start, char_end").fetchall()


def test_chunks_are_a_lazy_selection_over_text_files(b, tmp_path):
    (tmp_path / "memo.txt").write_text("abcdefghij")
    b.add_files("files", tmp_path / "memo.txt")
    b.format_views()
    rel = b.chunks("files", chars=4)
    assert rel.columns == ["unit_ref", "parent_ref", "chunk_field", "char_start", "char_end", "text"]
    assert windows(rel) == [("abcd", 0, 4), ("efgh", 4, 8), ("ij", 8, 10)]
    parent = b.sql("SELECT unit_ref FROM files").fetchone()[0]
    assert {(p, f) for p, f in rel.project("parent_ref, chunk_field").fetchall()} == {(parent, "text")}
    plan = rel.plan(laceleaf.text_chunks, into="c")
    assert plan.to_run == 3 and str(plan).startswith("3 chunks from 1 file")
    assert "c" not in b.names()
    out = rel.run(laceleaf.text_chunks, into="c")
    assert {"char_start", "char_end", "chunk_field", "text", "cite", "file"} <= set(out.columns)
    assert windows(out) == [("abcd", 0, 4), ("efgh", 4, 8), ("ij", 8, 10)]
    _assert_chunks_read_back(b, out, "memo.txt")


def test_chunk_windows_overlap_without_a_redundant_last_window(b):
    b.add_table("notes", [{"id": 1, "text": "abcdefghij"}, {"id": 2, "text": "abcdef"}, {"id": 3, "text": ""},
                          {"id": 4, "text": None}], key="id")

    def of(note, **kw):
        return [w for w, in b.chunks("notes", where=f"id = {note}", **kw).order("char_start").project(
            "text").fetchall()]

    assert of(1, chars=4, overlap=1) == ["abcd", "defg", "ghij"]   # not a fourth window "j"
    assert of(1, chars=5) == ["abcde", "fghij"]
    assert of(2, chars=4, overlap=2) == ["abcd", "cdef"]
    assert of(2, chars=10) == ["abcdef"]
    assert of(3, chars=4) == [] and of(4, chars=4) == []
    for bad in ({"chars": 0}, {"chars": 4, "overlap": 4}, {"chars": 4, "overlap": 5}, {"chars": 4, "overlap": -1},
                {"chars": 2.5}, {"chars": True}):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.chunks("notes", **bad)
        assert exc.value.code == "invalid_argument", bad
    with pytest.raises(laceleaf.LaceleafError, match="overlap"):
        b.chunks("notes", chars=4, overlap=4)
    with pytest.raises(TypeError):
        b.chunks("notes", into="pieces")


def test_chunks_of_a_text_file_keep_unicode_offsets(b, tmp_path):
    body = "Café — 東京\r\n🙂 budget line ñ"
    (tmp_path / "memo.txt").write_bytes(body.encode("utf-8"))
    b.add_files("files", tmp_path / "memo.txt")
    b.format_views()
    sel = b.chunks("files", chars=5, overlap=2)
    for text, start, end in windows(sel):
        assert body[start:end] == text
    rows = _assert_chunks_read_back(b, sel.run(laceleaf.text_chunks, into="memo_chunks"), "memo.txt")
    for text, start, end, _cite in rows:
        assert body[start:end] == text
    assert rows[0][:3] == ("Café ", 0, 5) and rows[-1][2] == len(body)


def test_chunks_of_raw_pdf_pages_say_to_extract_text_first(b, tmp_path):
    make_pdf(tmp_path / "report.pdf", ["Bridge inspection report", "Second page"])
    b.add_files("files", tmp_path / "report.pdf")
    b.format_views()
    for target in (b.pages("pdfs"), b.pages("pdfs").filter("page = 1"), b.pages("files")):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.chunks(target, chars=6)
        message = str(exc.value)
        assert exc.value.code == "invalid_argument"
        assert "ocr_pages" in message and "b.chunks(" in message, message


def test_chunks_over_a_layer_chain_back_to_the_page(b, tmp_path):
    make_pdf(tmp_path / "report.pdf", ["Bridge inspection report"])
    b.add_files("files", tmp_path / "report.pdf")

    @laceleaf.tool(columns={"text": str})
    def ocr(page):
        text = page.text()
        return {"text": text, "cite": page.cite(text, start=0, end=len(text))}

    b.run(ocr, over=b.pages("files"), into="ocr")
    rel = b.chunks("ocr", chars=6).run(laceleaf.text_chunks, into="ocr_chunks")
    cite = rel.filter("char_start = 6").project("cite").fetchone()[0]
    chain = b.read(cite).chain()
    assert chain[0].quote == " inspe" and chain[-1].found_in == "report.pdf" and chain[-1].page == 1


def test_chunks_of_a_table_filtered_with_where(b, tmp_path):
    b.add_table("notes", [{"id": 1, "text": "alpha beta"}, {"id": 2, "text": "gamma"}, {"id": 3, "text": "skip"}],
                key="id")
    sel = b.chunks("notes", chars=5, where="id < 3")
    assert sorted(sel.project("text").fetchall()) == [(" beta",), ("alpha",), ("gamma",)]
    rel = sel.run(laceleaf.text_chunks, into="note_chunks")
    assert sorted(rel.project("id, char_start").fetchall()) == [(1, 0), (1, 5), (2, 0)]   # the parent's key
    _assert_chunks_read_back(b, rel, "notes")
    assert b.chunks(b["notes"], chars=5, where="id = 3").project("text").fetchall() == [("skip",)]
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.chunks("notes", chars=5, field="nope")
    assert exc.value.code == "invalid_argument" and "nope" in str(exc.value)


def test_chunks_take_a_stored_source_by_name_and_refuse_selections(b):
    b.add_table("docs", [{"id": 1, "text": "abc"}], key="id")
    b.save_view("loud", "SELECT unit_ref, upper(text) AS text FROM docs")
    refused = ["SELECT * FROM docs WHERE id > 1", "SELECT unit_ref, upper(text) AS text FROM docs", "loud",
               b["loud"], b["docs"].filter("id > 1"), b["docs"].project("unit_ref, text"),
               b.sql("SELECT unit_ref FROM docs")]
    for source in refused:
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.chunks(name=source, chars=3)
        assert exc.value.code == "invalid_argument" and "where=" in str(exc.value), source
    # A held selection stays at the revision it was bound to; a fresh call sees rows that match later.
    held = b.chunks("docs", chars=3, where="id > 1")
    assert held.fetchall() == []
    b.add_table("docs", [{"id": 2, "text": "abcdef"}, {"id": 3, "text": "DEF"}], key="id")
    assert held.fetchall() == []
    fresh = b.chunks("docs", chars=3, where="id > 1")
    assert sorted(t for t, in fresh.project("text").fetchall()) == ["DEF", "abc", "def"]


def test_chunks_where_may_read_another_table(b):
    b.add_table("docs", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], key="id")
    b.add_table("picks", [{"id": 2}], key="id")
    held = b.chunks("docs", chars=10, where="id IN (SELECT id FROM picks)")
    assert held.project("text").fetchall() == [("two",)]
    b.add_table("picks", [{"id": 1}], key="id")
    assert held.project("text").fetchall() == [("two",)]
    fresh = b.chunks("docs", chars=10, where="id IN (SELECT id FROM picks)")
    assert sorted(fresh.project("text").fetchall()) == [("one",), ("two",)]
    b.define("picked", laceleaf.text_chunks, over=b.chunks("docs", chars=10, where="id IN (SELECT id FROM picks)"))
    assert sorted(b.refresh()["picked"].project("text").fetchall()) == [("one",), ("two",)]


def test_a_chunk_recipe_picks_up_rows_its_where_matches_later(tmp_path):
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("docs", [{"id": 1, "text": "abc"}], key="id")
        b.define("late", laceleaf.text_chunks, over=b.chunks("docs", chars=3, where="id > 1"))
        assert b.refresh()["late"].fetchall() == []
    with laceleaf.open(tmp_path / "bucket") as b:
        b.add_table("docs", [{"id": 2, "text": "abcdef"}], key="id")
        assert b.plan()["late"].to_run == 2
        assert b.refresh()["late"].order("char_start").project("text").fetchall() == [("abc",), ("def",)]


def test_the_chunked_field_is_part_of_the_chunk(b):
    b.add_table("docs", [{"id": 1, "title": "ACME", "body": "DEBT"}], key="id")
    title = b.chunks("docs", chars=4, field="title")
    body = b.chunks("docs", chars=4, field="body")
    assert title.project("char_start, char_end").fetchall() == body.project("char_start, char_end").fetchall() == [(0, 4)]
    [(t_ref,)], [(b_ref,)] = title.project("unit_ref").fetchall(), body.project("unit_ref").fetchall()
    assert t_ref != b_ref
    both = b.sql(f"SELECT unit_ref FROM (VALUES ('{t_ref}'), ('{b_ref}')) v(unit_ref)")
    out = both.run(laceleaf.text_chunks, into="pieces")
    assert sorted(out.project("chunk_field, text").fetchall()) == [("body", "DEBT"), ("title", "ACME")]
    for field, text, cite in out.project("chunk_field, text, cite").fetchall():
        read = b.read(cite)
        assert (read.field, read.quote, read.found_in) == (field, text, "docs")

    # Switching the field of a recipe's chunks changes what it reads and what it reuses.
    b.define("words", laceleaf.text_chunks, over=b.chunks("docs", chars=4, field="title"))
    assert b.refresh()["words"].project("text").fetchall() == [("ACME",)]
    b.define("words", laceleaf.text_chunks, over=b.chunks("docs", chars=4, field="body"))
    assert b.plan()["words"].to_run == 1
    assert b.refresh()["words"].project("text").fetchall() == [("DEBT",)]


def test_a_changed_parent_puts_its_chunks_out_of_date(b):
    b.add_table("notes", [{"id": 1, "text": "alpha beta"}, {"id": 2, "text": "gamma"}], key="id")
    b.chunks("notes", chars=5).run(laceleaf.text_chunks, into="pieces")
    assert {s for s, in b.sql("SELECT state FROM pieces_status").fetchall()} == {"done"}
    b.add_table("notes", [{"id": 1, "text": "alpha delta"}], key="id")
    states = b.status().filter("layer = 'pieces'").project("unit_ref, state").fetchall()
    stale = sorted(r for r, s in states if s == "out_of_date")   # the windows that still fit the new text
    assert stale == ["notes:1~text:0-5.1", "notes:1~text:5-10.1"]
    assert b.chunks("notes", chars=5).plan(laceleaf.text_chunks, into="pieces").to_run == 3   # alpha, " delt", "a"
    assert b.chunks("notes", chars=5).run(laceleaf.text_chunks, into="pieces").order("id, char_start").project(
        "text").fetchall() == [("alpha",), (" delt",), ("a",), ("gamma",)]


def test_chunk_recipes_and_citations_survive_reopening(tmp_path):
    (tmp_path / "memo.txt").write_text("Bridge repair contracts approved.")
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_files("files", tmp_path / "memo.txt")
        b.add_table("notes", [{"id": 1, "text": "alpha beta"}], key="id")
        b.format_views()
        b.define("passages", laceleaf.text_chunks, over=b.chunks("files", chars=10, overlap=2))
        b.define("note_parts", laceleaf.text_chunks, over=b.chunks("notes", chars=5))
        b.refresh()
        cites = b.sql("SELECT text, cite FROM passages UNION ALL SELECT text, cite FROM note_parts").fetchall()
    assert len(cites) == 6
    with laceleaf.open(tmp_path / "bucket") as b:
        plan = b.plan()
        assert plan["passages"].to_run == plan["note_parts"].to_run == 0
        assert {s for s, in b.sql("SELECT state FROM passages_status UNION ALL SELECT state FROM note_parts_status")
                .fetchall()} == {"done"}
        assert all(b.read(c).quote == text for text, c in cites)
        (tmp_path / "memo2.txt").write_text("Library hours extended.")
        b.add_files("files", tmp_path / "memo2.txt")
        assert b.plan()["passages"].to_run == 3


# ---- units() ----------------------------------------------------------------------------------------------

def test_units_match_extensionless_geotiff_by_mime_through_a_filtered_view(b, tmp_path):
    def tiles(path):
        with Image.open(path) as image:
            tie = image.tag_v2.get(33922)
        return [] if tie is None else [("tile-0", {"west": float(tie[3]), "north": float(tie[4])})]

    laceleaf.register_unit_adapter("test_tile", suffixes=[".tif"], enumerate_file=tiles)
    try:
        geotiff_bytes(tmp_path / "scan")          # no extension: only its bytes say TIFF
        geotiff_bytes(tmp_path / "other.tif")
        make_pdf(tmp_path / "a.pdf", ["x"])
        b.add_files("files", [tmp_path / "scan", tmp_path / "other.tif", tmp_path / "a.pdf"])
        b.format_views()
        assert b["files"].filter("file = 'scan'").project("kind, mime").fetchone() == ("image", "image/tiff")
        picked = b.parts(b["images"].filter("file = 'scan'"), "test_tile")
        assert picked.project("file, unit_id, west, north").fetchall() == [("scan", "tile-0", 10.0, 42.0)]
        assert sorted(f for f, in b.parts("images", "test_tile").project("file").fetchall()) == ["other.tif", "scan"]
        assert b.parts("SELECT * FROM files WHERE kind = 'pdf'", "test_tile").fetchall() == []
    finally:
        laceleaf.unregister_unit_adapter("test_tile")


# ---- review fixes: foreign handles and empty selections ----------------------------------------------------

def test_splitters_refuse_relations_of_another_bucket(b, tmp_path):
    other = laceleaf.open(tmp_path / "other", create=True)
    try:
        for bucket, text in ((b, "local text"), (other, "foreign text")):
            bucket.add_table("news", [{"id": 1, "text": text}], key="id")
            make_pdf(tmp_path / f"{text[:5]}.pdf", [text])
            bucket.add_files("files", tmp_path / f"{text[:5]}.pdf")
        laceleaf.register_unit_adapter("test_any", suffixes=[".pdf"], enumerate_file=lambda path: [("u", {})])
        calls = {
            "chunks": lambda rel: b.chunks(rel, chars=10),
            "frames": lambda rel: b.frames(rel, every=1.0),
            "pages": lambda rel: b.pages(rel),
            "clips": lambda rel: b.clips(rel, seconds=1.0),
            "units": lambda rel: b.parts(rel, "test_any"),
        }
        for label, call in calls.items():
            for rel in (other["news"], other["files"], other["files"].filter("true")):
                with pytest.raises(laceleaf.LaceleafError) as exc:
                    call(rel)
                assert exc.value.code == "invalid_argument" and "another bucket" in str(exc.value), label
        assert set(b.names()) == {"news", "files"}
    finally:
        laceleaf.unregister_unit_adapter("test_any")
        other.close()


def test_splitters_on_an_empty_selection_before_any_import(b):
    empty = b.sql("SELECT NULL::VARCHAR AS unit_ref WHERE false")
    pages = b.pages(empty)
    assert pages.columns == ["unit_ref", "file", "page", "page_count"] and pages.fetchall() == []
    clips = b.clips(empty, seconds=10)
    assert clips.columns == ["unit_ref", "file", "t0", "t1", "duration"] and clips.fetchall() == []
    frames = b.frames(empty, every=1.0)
    assert frames.columns == ["unit_ref", "file", "t0", "t1", "duration"] and frames.fetchall() == []
    b.add_table("notes", [{"id": 1, "text": ""}], key="id")
    chunks = b.chunks("notes", chars=10)
    assert chunks.columns == ["unit_ref", "parent_ref", "chunk_field", "char_start", "char_end", "text"]
    assert chunks.fetchall() == []
    laceleaf.register_unit_adapter("test_any", suffixes=[".pdf"], enumerate_file=lambda path: [("u", {})])
    try:
        units = b.parts(empty, "test_any")
        assert units.columns == ["unit_ref", "file", "unit_id", "data_json"] and units.fetchall() == []
    finally:
        laceleaf.unregister_unit_adapter("test_any")


def test_page_run_over_an_empty_selection_carries_the_page_keys(b, tmp_path):
    b.add_files("docs", make_pdf(tmp_path / "a.pdf", 2))
    b.run(laceleaf_tools.page_text(), over=b.pages("docs"), into="gate")
    b.pages("docs").run(laceleaf_tools.ocr_pages(), into="ocr_full")
    none = b["gate"].filter("false").project("input_unit_ref AS unit_ref")
    for into, empty in (("ocr_none", b.pages(none)), ("ocr_filtered", b.pages("docs").filter("false"))):
        b.run(laceleaf_tools.ocr_pages(), over=empty, into=into)
        assert b[into].columns == b["ocr_full"].columns, into
        assert b.save_view(f"{into}_keys", f"SELECT file, page FROM {into}").fetchall() == [], into
        b.pages("docs").run(laceleaf_tools.ocr_pages(), into=into)
        assert sorted(b[f"{into}_keys"].fetchall()) == [("a.pdf", 1), ("a.pdf", 2)], into


def test_chunks_of_a_recipe_by_name_and_by_handle(b):
    b.add_table("notes", [{"id": 1, "text": "alpha beta"}], key="id")

    @laceleaf.tool(columns={"text": str})
    def shout(row):
        return {"text": row["text"].upper()}

    desk = b.project("desk")
    desk.define("loud", shout, over="notes")
    b.define("plain", shout, over="notes")
    b.refresh()
    for source in ("desk.loud", desk["loud"], "plain", b["plain"]):
        assert sorted(t for t, in b.chunks(name=source, chars=5).project("text").fetchall()) == [(" BETA"), ("ALPHA")], source
    b.define("loud_parts", laceleaf.text_chunks, over=b.chunks("desk.loud", chars=5, where="text LIKE 'ALPHA%'"))
    assert sorted(t for t, in b.refresh()["loud_parts"].project("text").fetchall()) == [" BETA", "ALPHA"]


def test_chunks_take_only_text_fields_the_source_stores(b):
    b.add_table("docs", [{"slug": "city-budget", "body": "abcde"}], key="slug")

    @laceleaf.tool(columns={"v": str})
    def copy(row):
        return {"v": row["body"]}

    b.run(copy, over="docs", into="notes")
    assert "slug" in b["notes"].columns   # carried as the source's key, not stored by the tool
    b.define("later", copy, over="docs")   # a recipe that has not run yet
    refused = [("notes", "slug", "'v'"), ("notes", "unit_ref", "'v'"), ("notes", "input_unit_ref", "'v'"),
               ("notes", "made_by", "'v'"), ("notes", "key", "'v'"), ("docs", "unit_ref", "'body', 'slug'"),
               ("later", "slug", "'v'")]
    for source, field, eligible in refused:
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.chunks(name=source, field=field, chars=4)
        message = str(exc.value)
        assert exc.value.code == "invalid_argument" and repr(field) in message and eligible in message, message
    # The fields it does store round-trip: nothing is stale.
    for source, field, texts in (("notes", "v", ["abcd", "e"]), ("docs", "slug", ["-bud", "city", "get"])):
        out = b.chunks(name=source, field=field, chars=4).run(laceleaf.text_chunks, into=f"{source}_{field}")
        assert sorted(t for t, in out.project("text").fetchall()) == sorted(texts)
        assert {s for s, in b.sql(f"SELECT state FROM {source}_{field}_status").fetchall()} == {"done"}
    b.refresh()
    assert sorted(t for t, in b.chunks("later", field="v", chars=4).project("text").fetchall()) == ["abcd", "e"]
