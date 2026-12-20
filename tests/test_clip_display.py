"""`display(clip)` and a time-range citation's `.show()` play the window inline as a data URI."""
import base64
import io
import re
import wave

import numpy as np

import laceleaf

_AUDIO = re.compile(r'<audio\b[^>]*\bsrc="data:(audio/(?:mpeg|wav));base64,([A-Za-z0-9+/=]+)"')


def _tone(path, seconds, rate=16000):
    t = np.arange(round(seconds * rate)) / rate
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def _embedded_seconds(markup):
    import av

    mime, b64 = _AUDIO.search(markup).groups()
    with av.open(io.BytesIO(base64.b64decode(b64))) as media:
        return mime, media.duration / 1_000_000


def test_a_clip_and_a_time_range_citation_play_their_window(b, tmp_path):
    b.add_files("audio", [_tone(tmp_path / "talk.wav", 75.0)])
    held = []

    @laceleaf.tool(columns={"n": int})
    def keep(clip: laceleaf.Clip):
        held.append(clip)
        return {"n": 1}

    b.run(keep, over=b.clips("audio", seconds=70), into="kept")
    first, last = sorted(held, key=lambda c: c.t0)

    markup = last._repr_html_()
    mime, seconds = _embedded_seconds(markup)
    assert mime == "audio/mpeg" and abs(seconds - 5.0) < 0.2
    assert "talk.wav 1:10–1:15" in markup

    long_markup = first._repr_html_()
    assert "talk.wav 0:00–1:10 (first 1:00 embedded)" in long_markup
    assert abs(_embedded_seconds(long_markup)[1] - 60.0) < 0.2

    file_ref = b["audio"].project("unit_ref").fetchone()[0]
    cite = b.read(b.cite(file_ref, "the budget vote", t0=12.0, t1=32.0).ref)
    shown = cite._repr_html_()
    assert abs(_embedded_seconds(shown)[1] - 20.0) < 0.2
    assert "talk.wav 0:12–0:32" in shown and "<blockquote>the budget vote</blockquote>" in shown
    assert str(cite.show()) == "talk.wav 0:12–0:32\nthe budget vote"


def test_without_pyav_the_caption_says_what_to_install(b, tmp_path, monkeypatch):
    b.add_files("audio", [_tone(tmp_path / "talk.wav", 3.0)])
    cite = b.read(b.cite(b["audio"].project("unit_ref").fetchone()[0], t0=1.0, t1=2.0).ref)
    monkeypatch.setitem(__import__("sys").modules, "av", None)
    markup = cite._repr_html_()
    assert "<audio" not in markup and "talk.wav 0:01–0:02 (" in markup and "laceleaf[media]" in markup
