"""Video frame decoding tool (`video_frames`) built outside laceleaf core."""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from io import BytesIO
from typing import Any

from laceleaf import tool
from laceleaf.errors import LaceleafError
from laceleaf.media.blobs import import_av, open_av_stream
from laceleaf.units import Clip, Document, File, _time_cite

__all__ = ["video_frames"]

_EPS = 1e-6
# Sampling jumps further ahead than this are made by seeking instead of decoding every frame in between.
_SEEK_AHEAD = 1.0


class _VideoCursor:
    """Frames of one video stream in display order, as `(frame, start)` with `start` in seconds from the start
    of the file. Holds at most two decoded frames; jumps ahead by seeking."""

    def __init__(self, media: Any, stream: Any) -> None:
        self.media, self.stream = media, stream
        self.tb = float(stream.time_base)
        self.origin = media.start_time / 1_000_000 if media.start_time is not None else (
            float(stream.start_time) * self.tb if stream.start_time is not None else 0.0)
        self._frames = self._decode()
        self.cur: tuple[Any, float] | None = None
        self.nxt = next(self._frames, None)

    def _decode(self) -> Iterator[tuple[Any, float]]:
        last: float | None = None
        for frame in self.media.decode(self.stream):
            if frame.pts is None:
                continue
            start = max(0.0, frame.pts * self.tb - self.origin)
            if last is not None and start <= last + _EPS:
                continue   # a repeated timestamp shows nothing new
            last = start
            yield frame, start

    def _seek(self, t: float) -> None:
        # Seeking lands on a keyframe by decode time, which can be displayed after `t` when B-frames reorder:
        # back off until the first frame shown is at or before `t`.
        back = 0.0
        while True:
            target = t - back
            if target <= 0:
                offset = (self.stream.start_time or 0) - (1 << 31)
            else:
                offset = math.floor((target + self.origin) / self.tb)
            self.media.seek(offset, stream=self.stream, backward=True, any_frame=False)
            self._frames = self._decode()
            first = next(self._frames, None)
            if target <= 0 or (first is not None and first[1] <= t + _EPS):
                self.cur, self.nxt = None, first
                return
            back = max(1.0, back * 2)

    def end_of(self, frame: Any, start: float) -> float:
        """When the last frame stops being shown: its own duration, else the stream's end, else one frame."""
        if frame.duration:
            return start + float(frame.duration) * self.tb
        if self.stream.duration and self.stream.start_time is not None:
            end = (self.stream.start_time + self.stream.duration) * self.tb - self.origin
            if end > start:
                return float(end)
        rate = float(self.stream.average_rate or 0)
        return start + (1.0 / rate if rate else 0.0)

    def shown(self) -> Iterator[tuple[Any, float, float]]:
        """Every frame with its display interval `[t0, t1)`."""
        while self.nxt is not None:
            self.cur, self.nxt = self.nxt, next(self._frames, None)
            frame, start = self.cur
            yield frame, start, self.nxt[1] if self.nxt is not None else self.end_of(frame, start)

    def at(self, t: float) -> tuple[Any, float, float] | None:
        """The frame on screen at `t`, or None when no frame is (before the video starts or after it ends)."""
        if (self.cur is not None and t < self.cur[1]) or (self.nxt is not None and t - self.nxt[1] > _SEEK_AHEAD):
            self._seek(t)
        while self.nxt is not None and self.nxt[1] <= t + _EPS:
            self.cur, self.nxt = self.nxt, next(self._frames, None)
        if self.cur is None:
            return None
        frame, start = self.cur
        end = self.nxt[1] if self.nxt is not None else self.end_of(frame, start)
        return (frame, start, end) if t < end else None


def _frame_cite(unit: File | Clip, name: str, path: str, duration: float, t0: float, t1: float) -> Any:
    if not isinstance(unit, Clip):
        return unit.cite(t0=t0, t1=t1)
    cite = _time_cite(unit._file_ref, name, duration, (0.0, duration), None, (t0, t1), (), path=path)
    run_ctx = getattr(unit, "_run", None)
    if run_ctx is not None:
        b_ref = getattr(run_ctx, "bucket", None)
        if b_ref is not None:
            b_obj = b_ref() if callable(b_ref) else b_ref
            if b_obj is not None and cite._bucket_id is None:
                cite = replace(cite, _bucket_id=getattr(b_obj, "core", b_obj).bucket_id)
        note = getattr(run_ctx, "note_cite", None)
        if note is not None:
            note(cite)
    return cite


_DEFAULT_QUALITY = 85


def _frame_row(
    unit: File | Clip,
    name: str,
    path: str,
    duration: float,
    frame: Any,
    t0: float,
    t1: float,
    *,
    quality: int = _DEFAULT_QUALITY,
) -> dict[str, Any] | None:
    t1 = min(t1, duration)
    if t1 <= t0:
        return None
    buffer = BytesIO()
    frame.to_image().convert("RGB").save(buffer, format="JPEG", quality=quality)
    cite = _frame_cite(unit, name, path, duration, t0, t1)
    return {"key": f"{t0:.6f}", "t0": t0, "t1": t1, "cite": cite,
            "image": unit.new_document(buffer.getvalue(), "frame.jpg", cite=cite)}


@tool(columns={"t0": float, "t1": float, "image": Document})
def video_frames(unit: File | Clip, *, quality: int = _DEFAULT_QUALITY) -> Iterator[dict[str, Any]]:
    """Over a video file, each displayed frame as a JPEG, cited by the interval `[t0, t1)` it is on screen
    (seconds from the start of the file). Over a sample of `b.frames()` (or any clip), the frame on screen at
    the sample's time `t0`, cited by that whole display interval, which can reach past the sample; none when
    the video shows nothing then. A frame held over several samples is cited by each of them."""
    av = import_av()
    if type(quality) is not int or not 1 <= quality <= 95:
        raise LaceleafError("invalid_argument", f"quality must be a whole number from 1 to 95, not {quality!r}")

    if isinstance(unit, Clip):
        duration, path, name = unit.file_duration, unit.path, unit.file
    else:
        duration, path, name = unit.duration or 0.0, unit.path, unit.file
    with open_av_stream(path) as media:
        stream = next((s for s in media.streams.video if not s.disposition & av.stream.Disposition.attached_pic), None)
        if stream is None:
            raise LaceleafError("no_video", f"{name} has no video stream")
        cursor = _VideoCursor(media, stream)
        if isinstance(unit, Clip):
            hit = cursor.at(unit.t0)
            if hit is not None and (out := _frame_row(unit, name, path, duration, *hit, quality=quality)) is not None:
                yield out
            return
        for frame, t0, t1 in cursor.shown():
            if (out := _frame_row(unit, name, path, duration, frame, t0, t1, quality=quality)) is not None:
                yield out
