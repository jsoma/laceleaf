"""Row-defined clips: b.clips(source) over a table or layer whose rows carry t0, t1 and their file."""
import pytest
from conftest import make_wav

import laceleaf


@pytest.fixture
def sections(b, tmp_path):
    b.add_files("audio", [make_wav(tmp_path / "talk.wav", 10.0), make_wav(tmp_path / "other.wav", 4.0)])
    b.add_table("sections", [
        {"sid": 1, "file": "talk.wav", "t0": 0.5, "t1": 3.0, "voice": "A"},
        {"sid": 2, "file": "talk.wav", "t0": 2.0, "t1": 12.0, "voice": "B"},   # overlaps 1, runs past the end
        {"sid": 3, "file": "other.wav", "t0": 1.0, "t1": 2.0, "voice": "A"},
    ], key="sid")
    return b


def test_one_clip_per_row_with_file_range_and_columns(sections):
    b = sections
    rows = b.clips("sections").rows()
    assert [(r["sid"], r["file"], r["t0"], r["t1"], r["voice"]) for r in rows] == [
        (1, "talk.wav", 0.5, 3.0, "A"),
        (2, "talk.wav", 2.0, 10.0, "B"),   # clamped to the file's duration
        (3, "other.wav", 1.0, 2.0, "A"),
    ]
    assert [r["sid"] for r in b["sections"].filter("voice = 'A'").clips().rows()] == [1, 3]
    fixed = b.clips("audio", seconds=4).filter("file = 'talk.wav'").rows()
    assert [(r["t0"], r["t1"]) for r in fixed] == [(0.0, 4.0), (4.0, 8.0), (8.0, 10.0)]


def test_tool_runs_over_row_ranges_reruns_changed_rows_and_cites(sections):
    b = sections
    calls = []

    @laceleaf.tool(columns={"label": str})
    def hear(clip):
        assert isinstance(clip, laceleaf.Clip)
        calls.append((clip.file, clip.t0, clip.t1))
        return {"label": f"{clip.t0}-{clip.t1}", "cite": clip.cite("words", t0=clip.t0, t1=clip.t1)}

    out = b.run(hear, over=b.clips("sections"), into="heard", strict=True)
    assert sorted(calls) == [("other.wav", 1.0, 2.0), ("talk.wav", 0.5, 3.0), ("talk.wav", 2.0, 10.0)]
    by_sid = {r["sid"]: r for r in out.rows()}
    assert (by_sid[1]["clip_t0"], by_sid[1]["clip_t1"], by_sid[1]["file"]) == (0.5, 3.0, "talk.wav")

    ev = b.read(by_sid[2]["cite"][0].ref)
    assert (ev.t0, ev.t1, ev.quote, ev.to_dict()["file"]) == (2.0, 10.0, "words", "talk.wav")
    clip = b.clips("sections").filter("sid = 1").rows()[0]
    again = b.cite(clip["_target_ref"], t0=clip["t0"], t1=clip["t1"])
    assert (again.unit_ref, again.to_dict()["location"]) == (ev.unit_ref, {"t0": 0.5, "t1": 3.0})

    plan = b.plan(hear, over=b.clips("sections"), into="heard")
    assert (plan.to_run, plan.reused) == (0, 3)
    assert str(plan).startswith("3 clips from 3 rows of sections")
    b.add_table("sections", [{"sid": 2, "file": "talk.wav", "t0": 2.0, "t1": 4.0, "voice": "B"}],
                key="sid", mode="append")
    plan = b.plan(hear, over=b.clips("sections"), into="heard")
    assert (plan.to_run, plan.reused, plan.rerun) == (1, 2, {"input changed": 1})
    calls.clear()
    out = b.run(hear, over=b.clips("sections"), into="heard", strict=True)
    assert calls == [("talk.wav", 2.0, 4.0)]
    assert {r["sid"]: r["label"] for r in out.rows()} == {1: "0.5-3.0", 2: "2.0-4.0", 3: "1.0-2.0"}

    @laceleaf.tool(columns={"label": str})
    def outside(clip):
        return {"label": "x", "cite": clip.cite("x", t0=clip.t0, t1=clip.t1 + 1.0)}

    with pytest.warns(UserWarning, match="citation_mismatch"):
        assert b.run(outside, over=b.clips("sections"), into="outside").summary.failed == 3


def test_layer_rows_find_their_file_by_input_unit_ref(sections):
    b = sections

    @laceleaf.tool(columns={"t0": float, "t1": float, "voice": str})
    def diarize(file):
        for i, (t0, t1) in enumerate([(0.0, 1.5), (1.5, 3.0)]):
            yield {"key": f"{i}", "t0": t0, "t1": t1, "voice": f"S{i}", "cite": file.cite(t0=t0, t1=t1)}

    b.run(diarize, over=b["audio"].filter("file = 'other.wav'"), into="speakers", strict=True)
    rows = b.clips("speakers").rows()
    assert [(r["file"], r["t0"], r["t1"], r["voice"]) for r in rows] == [
        ("other.wav", 0.0, 1.5, "S0"), ("other.wav", 1.5, 3.0, "S1")]

    @laceleaf.tool(columns={"span": str})
    def span(clip):
        return {"span": f"{clip.file}@{clip.t0}", "cite": clip.cite(t0=clip.t0, t1=clip.t1)}

    out = b.run(span, over=b.clips("speakers"), into="spans", strict=True).rows()
    assert sorted(r["span"] for r in out) == ["other.wav@0.0", "other.wav@1.5"]


@pytest.mark.parametrize(("row", "message"), [
    ({"t0": 3.0, "t1": 3.0}, "row 0 time range"),
    ({"t0": 4.0, "t1": 2.0}, "row 0 time range"),
    ({"t0": -1.0, "t1": 2.0}, "row 0 time range"),
    ({"t0": None, "t1": 2.0}, "row 0 has no t0"),
    ({"t0": 1.0, "t1": None}, "row 0 has no t1"),
    ({"t0": 11.0, "t1": 12.0}, "past the end"),
    ({"file": "missing.wav", "t0": 1.0, "t1": 2.0}, "'missing.wav' in row 0 was not found"),
])
def test_invalid_rows_name_the_row(sections, row, message):
    b = sections
    b.add_table("bad", [{"id": 1, "file": "talk.wav", **row}], key="id")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.clips("bad")
    assert e.value.code == "invalid_argument"
    assert message in str(e.value)


def test_mode_errors(sections):
    b = sections
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.clips("sections", seconds=2)
    assert e.value.code == "invalid_argument" and "not both" in str(e.value)
    b.add_table("plain", [{"id": 1, "file": "talk.wav"}], key="id")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.clips("plain")
    assert e.value.code == "invalid_argument" and "t0, t1" in str(e.value)
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.clips("audio")
    assert e.value.code == "invalid_argument" and "seconds" in str(e.value)


def _tone(path, seconds, rate=8000):
    """A mono 16-bit WAV whose samples encode their own time: amplitude rises linearly from 0 to 0.9."""
    import struct
    import wave
    n = round(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", round(29000 * i / n)) for i in range(n)))
    return path


def test_transcribe_audio_over_row_and_fixed_clips(b, tmp_path):
    import wave

    import numpy as np

    import laceleaf_tools

    pytest.importorskip("av")
    b.add_files("audio", [_tone(tmp_path / "tone.wav", 6.0)])
    b.add_table("sections", [{"sid": 1, "file": "tone.wav", "t0": 2.0, "t1": 3.5, "voice": "A"}], key="sid")
    heard = []

    def fake_asr(path):
        with wave.open(path, "rb") as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            heard.append((w.getframerate(), len(samples), int(samples[len(samples) // 2])))
        return [{"t0": 0.25, "t1": 1.0, "text": "said"}, {"t0": 1.2, "t1": 9.0, "text": "more"}]

    laceleaf_tools.register_transcriber("row_clip_asr", fake_asr, version="1")
    try:
        asr = laceleaf_tools.transcribe_audio(engine="row_clip_asr")
        out = b.run(asr, over=b.clips("sections"), into="section_text", strict=True).rows()
        rate, n, mid = heard[0]
        assert rate == 16000 and abs(n - 1.5 * 16000) < 400
        assert abs(mid / 29000 - 2.75 / 6.0) < 0.02   # the middle sample is the file's 2.75 s
        assert [(r["sid"], r["clip_t0"], r["segment"], r["t0"], r["t1"], r["text"])
                for r in sorted(out, key=lambda r: r["segment"])] == [
            (1, 2.0, 0, 2.25, 3.0, "said"), (1, 2.0, 1, 3.2, 3.5, "more")]   # offset by t0, clamped to t1
        ev = b.read(out[0]["cite"][0].ref)
        assert (ev.t0, ev.t1) in {(2.25, 3.0), (3.2, 3.5)} and ev.to_dict()["file"] == "tone.wav"
        heard.clear()
        assert b.plan(asr, over=b.clips("sections"), into="section_text").to_run == 0
        assert b.run(asr, over=b.clips("sections"), into="section_text", strict=True).summary.reused == 1
        assert heard == []

        fixed = b.run(asr, over=b.clips("audio", seconds=4), into="fixed_text", strict=True).rows()
        assert sorted((r["t0"], r["t1"]) for r in fixed) == [(0.25, 1.0), (1.2, 4.0), (4.25, 5.0), (5.2, 6.0)]
        whole = b.run(asr, over="audio", into="whole_text", strict=True).rows()
        assert sorted((r["t0"], r["t1"]) for r in whole) == [(0.25, 1.0), (1.2, 6.0)]
        def array_asr(audio):
            heard.append(audio)
            return [{"t0": 0.0, "t1": 0.5, "text": "array"}]

        array_asr.accepts_audio = True
        laceleaf_tools.register_transcriber("row_clip_array_asr", array_asr, version="1")
        heard.clear()
        rows = b.run(laceleaf_tools.transcribe_audio(engine="row_clip_array_asr"), over=b.clips("sections"),
                     into="array_text", strict=True).rows()
        assert isinstance(heard[0], np.ndarray) and heard[0].dtype == np.float32 and abs(len(heard[0]) - 24000) < 400
        assert (rows[0]["t0"], rows[0]["t1"]) == (2.0, 2.5)
    finally:
        laceleaf_tools.unregister_transcriber("row_clip_asr")
        laceleaf_tools.unregister_transcriber("row_clip_array_asr")


def test_rows_with_boxes_and_times_are_clips(sections):
    b = sections
    b.add_table("faces", [{"fid": 1, "file": "talk.wav", "t0": 1.0, "t1": 2.0,
                           "x0": 0.1, "y0": 0.1, "x1": 0.4, "y1": 0.4}], key="fid")

    @laceleaf.tool(columns={"label": str})
    def when(clip):
        return {"label": "seen", "cite": clip.cite(t0=clip.t0, t1=clip.t1)}

    rows = b.run(when, over=b.clips("faces"), into="seen", strict=True).rows()
    assert (rows[0]["fid"], b.read(rows[0]["cite"][0].ref).t0) == (1, 1.0)


def test_transcribed_times_stay_inside_clips_with_unrounded_bounds(b, tmp_path):
    import random

    import laceleaf_tools

    pytest.importorskip("av")
    b.add_files("audio", [make_wav(tmp_path / "talk.wav", 10.0)])

    def asr(path):
        import wave
        with wave.open(path, "rb") as w:
            length = w.getnframes() / w.getframerate()
        # from the clip's start, up to its end, and past its end
        return [{"t0": 0.0, "t1": 0.2, "text": "a"}, {"t0": 0.1, "t1": length, "text": "b"},
                {"t0": 0.05, "t1": 50.0, "text": "c"}]

    rng = random.Random(13002)
    rows = [{"id": 0, "t0": 1 / 3, "t1": 2 / 3}]
    for i in range(1, 200):
        t0 = rng.uniform(0, 9.5) if i % 4 else rng.randrange(0, 285) / 30.0
        rows.append({"id": i, "t0": t0, "t1": min(t0 + rng.uniform(0.25, 1.0), 10.0)})
    b.add_table("spans", [{**r, "file": "talk.wav"} for r in rows], key="id")
    bounds = {r["id"]: (r["t0"], r["t1"]) for r in rows}
    laceleaf_tools.register_transcriber("row_clip_bounds_asr", asr, version="1")
    try:
        out = b.run(laceleaf_tools.transcribe_audio(engine="row_clip_bounds_asr"), over=b.clips("spans"),
                    into="spans_text", strict=True).rows()
    finally:
        laceleaf_tools.unregister_transcriber("row_clip_bounds_asr")
    assert {r["id"] for r in out} == set(bounds)
    for r in out:
        t0, t1 = bounds[r["id"]]
        assert t0 <= r["t0"] < r["t1"] <= t1
    first = {r["id"]: r for r in out if r["segment"] == 0}
    assert (first[0]["t0"], first[0]["t1"]) == (1 / 3, round(1 / 3 + 0.2, 6))
    assert max(r["t1"] for r in out if r["id"] == 0) == 2 / 3
    for r in rng.sample(out, 20) + [first[0]]:
        ev = b.read(r["cite"][0].ref)
        assert (ev.t0, ev.t1) == (r["t0"], r["t1"])


def test_empty_clip_selection_then_rows_keeps_clip_keys(sections):
    b = sections
    b.add_table("faces", [{"fid": 1, "file": "talk.wav", "t0": 1.0, "t1": 2.0,
                           "x0": 0.1, "y0": 0.1, "x1": 0.4, "y1": 0.4}], key="fid")

    @laceleaf.tool(columns={"label": str})
    def when(clip):
        return {"label": "seen", "cite": clip.cite(t0=clip.t0, t1=clip.t1)}

    empty = b.run(when, over=b.clips("faces").filter("fid = 2"), into="seen", strict=True)
    assert {"clip_t0", "clip_t1"} <= set(empty.columns) and "x0" not in empty.columns
    full = b.run(when, over=b.clips("faces"), into="seen", strict=True)
    assert "x0" not in full.columns
    assert [(r["fid"], r["clip_t0"], r["clip_t1"]) for r in full.rows()] == [(1, 1.0, 2.0)]


def test_decoder_takes_one_sided_ranges(tmp_path):
    pytest.importorskip("av")
    from laceleaf_tools.media.audio import decode_audio_16k_mono

    path = str(make_wav(tmp_path / "talk.wav", 3.0))
    assert len(decode_audio_16k_mono(path)) == 48000
    assert len(decode_audio_16k_mono(path, 1.0, 2.5)) == 24000
    assert len(decode_audio_16k_mono(path, 1.0)) == 32000
    assert len(decode_audio_16k_mono(path, t1=1.0)) == 16000
