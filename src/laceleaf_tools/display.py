"""Rich HTML and PIL visual highlight rendering for Laceleaf citations, relations, and run previews."""
from __future__ import annotations

import base64
import html
import io
import math
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from laceleaf.errors import LaceleafError
from laceleaf.media.blobs import check_linked, ensure, open_av_stream, render_pdf_page_image, render_pdf_page_png
from laceleaf.media.formats import import_av
from laceleaf.units import Box, Citation, TextSpan, TimeRange, _surface_from_chain
from laceleaf.units.display import DisplayView, as_display_view

if TYPE_CHECKING:
    from laceleaf.bucket import Bucket
    from laceleaf.units import Clip

DEFAULT_SHOW_DPI: int = 150
MEDIA_EMBED_SECONDS: float = 60.0   # a data URI is held in the notebook file; longer windows embed their start
_TEXT_CONTEXT_CHARS: int = 120
_HIGHLIGHT_FILL: tuple[int, int, int, int] = (253, 224, 71, 95)
_HIGHLIGHT_OUTLINE: tuple[int, int, int, int] = (180, 83, 9, 220)
_IMG_STYLE: str = (
    "max-width:100%;height:auto;border:1px solid #d6d3d1;border-radius:4px;display:block;margin-bottom:0.5rem;"
)


def _check_dpi(dpi: Any) -> int:
    if type(dpi) is not int or dpi <= 0:
        raise LaceleafError("invalid_argument", "dpi must be a positive whole number")
    return dpi


def _cell_text(value: Any) -> str:
    return "" if value is None else str(value)


def render_table(columns: list[str], rows: list[tuple[Any, ...]], caption: str | None = None) -> DisplayView:
    """Render a tabular Relation or Preview as plain text and an HTML table."""
    header = " | ".join(columns)
    body_lines = [" | ".join(_cell_text(v) for v in row) for row in rows]
    text_lines = ([caption] if caption else []) + ([header, "-" * len(header)] if columns else []) + body_lines
    th = "".join(f"<th>{html.escape(col)}</th>" for col in columns)
    tr_rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_cell_text(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    cap_html = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    markup = f"<table>{cap_html}<thead><tr>{th}</tr></thead><tbody>{tr_rows}</tbody></table>"
    return DisplayView("\n".join(text_lines), markup)


def _live_bucket(citation: Citation) -> Bucket | None:
    ref = citation._bucket
    bucket = ref() if ref is not None else None
    return None if bucket is None or getattr(bucket, "_closed", False) else bucket


def _visual_surface(
    citation: Citation, *, chain: tuple[Citation, ...] | None = None
) -> tuple[Bucket, Citation] | None:
    bucket = _live_bucket(citation)
    if bucket is None:
        return None
    surface = _surface_from_chain(chain) if chain is not None else citation._surface()
    if surface is None or surface._path is None:
        return None
    return bucket, surface


def _visual_surface_key(citation: Citation) -> tuple[int, str, str, int | None] | None:
    found = _visual_surface(citation)
    if found is None:
        return None
    bucket, surface = found
    assert surface._path is not None
    return (id(bucket), surface.unit_ref, surface._path, surface.page)


def _safe_highlights(citation: Citation) -> tuple[Box, ...]:
    try:
        return citation.highlights()
    except (LaceleafError, OSError, ValueError):
        return ()


def _render_highlighted_png_b64(img: Path | Any, boxes: Sequence[Box]) -> str | None:
    from PIL import Image, ImageDraw, ImageOps

    try:
        if isinstance(img, Path):
            with Image.open(img) as raw_img:
                oriented = ImageOps.exif_transpose(raw_img)
                base = oriented.convert("RGBA")
        else:
            base = img.convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    w, h = base.size
    if w <= 0 or h <= 0:
        return None
    if boxes:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        border_w = max(2, round(min(w, h) / 450))
        for box in boxes:
            x0 = max(0, min(w - 1, int(box.x0 * w)))
            y0 = max(0, min(h - 1, int(box.y0 * h)))
            x1 = max(x0, min(w - 1, math.ceil(box.x1 * w) - 1))
            y1 = max(y0, min(h - 1, math.ceil(box.y1 * h) - 1))
            draw.rectangle(
                (x0, y0, x1, y1),
                fill=_HIGHLIGHT_FILL,
                outline=_HIGHLIGHT_OUTLINE,
                width=border_w,
            )
        base = Image.alpha_composite(base, overlay)
    buf = io.BytesIO()
    base.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _page_image(bucket: Any, surface: Citation, dpi: int) -> Path | Any:
    """The PNG of the cited PDF page from the bucket's page cache, rendered into it when the bucket may be
    written; a snapshot or an unwritable bucket uses a cached PNG if there is one, else renders in memory."""
    if dpi > 600:
        raise LaceleafError("invalid_argument", f"dpi must be an integer between 1 and 600, not {dpi!r}")
    assert surface._path is not None and surface.page is not None
    root, path = Path(getattr(bucket, "core", bucket).root), ensure(surface._path)
    if not getattr(bucket, "_read_only", False) and getattr(bucket, "_snapshot", None) is None:
        try:
            return render_pdf_page_png(root, path, surface.page, dpi)
        except PermissionError:
            pass
    cached = root / "cache" / "pages" / f"{Path(path).stem}_p{surface.page}_d{dpi}.png"
    if Path(path).parent == root / "blobs" and cached.is_file() and cached.stat().st_size > 0:
        return cached
    return render_pdf_page_image(path, surface.page, dpi)


def _render_visual_img_tag(
    citations: Sequence[Citation], dpi: int, *, anchor_chain: tuple[Citation, ...] | None = None
) -> str | None:
    anchor = citations[0]
    found = _visual_surface(anchor, chain=anchor_chain)
    if found is None:
        return None
    bucket, surface = found
    assert surface._path is not None
    try:
        if type(surface).page_image is not Citation.page_image:   # a citation that renders its own page
            img_path = surface.page_image(dpi=dpi)
        elif surface.page is not None:
            img_path = _page_image(bucket, surface, dpi)
        else:
            img_path = Path(ensure(surface._path))
    except LaceleafError as exc:
        if exc.code == "invalid_argument" and "dpi" in str(exc).lower():
            raise
        return None
    except (OSError, ValueError, RuntimeError):   # an unreadable, missing or corrupt PDF shows as text
        return None
    boxes = [box for cite in citations for box in _safe_highlights(cite)]
    b64 = _render_highlighted_png_b64(img_path, boxes)
    if b64 is None:
        return None
    alt = f"{surface.found_in} page {surface.page}" if surface.page is not None else surface.found_in
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}" style="{_IMG_STYLE}">'


def _text_span_excerpt_html(item: Citation) -> str | None:
    loc = item.location
    if not isinstance(loc, TextSpan) or item.text is None:
        return None
    if not (0 <= loc.start < loc.end <= len(item.text)):
        return None
    ctx_start = max(0, loc.start - _TEXT_CONTEXT_CHARS)
    ctx_end = min(len(item.text), loc.end + _TEXT_CONTEXT_CHARS)
    prefix = "…" if ctx_start > 0 else ""
    suffix = "…" if ctx_end < len(item.text) else ""
    parts = [html.escape(item.text[ctx_start:loc.start])]
    pos = loc.start
    for start, end in loc.ranges:
        parts.append(html.escape(item.text[pos:start]))
        parts.append(f"<mark>{html.escape(item.text[start:end])}</mark>")
        pos = end
    parts.append(html.escape(item.text[loc.end:ctx_end]))
    return f"{prefix}{''.join(parts)}{suffix}"


def _clock(seconds: float) -> str:
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def _media_surface(chain: Sequence[Citation]) -> Citation | None:
    """The first citation in `chain` into a file, when it is a time range of that file; None otherwise."""
    for cite in chain:
        if cite._path is not None:
            return cite if isinstance(cite.location, TimeRange) else None
    return None


def _has_video(path: str) -> bool:
    import av

    with open_av_stream(path) as media:
        return any(not (s.disposition & av.stream.Disposition.attached_pic) for s in media.streams.video)


def _encode_audio(audio: Any) -> tuple[str, bytes]:
    """16 kHz mono float PCM as MP3 at 32 kbit/s through PyAV's bundled LAME, or as 16-bit WAV when that encoder
    is not in the PyAV build."""
    import av

    from .media.audio import write_wav_16k

    buf = io.BytesIO()
    try:
        av.codec.Codec("libmp3lame", "w")
    except ValueError:
        write_wav_16k(buf, audio)
        return "audio/wav", buf.getvalue()
    with av.open(buf, "w", format="mp3") as out:
        stream = out.add_stream("libmp3lame", rate=16000, layout="mono")
        stream.bit_rate = 32000
        frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = 16000
        for packet in (*stream.encode(frame), *stream.encode(None)):
            out.mux(packet)
    return "audio/mpeg", buf.getvalue()


def _media_view(path: str | None, file: str, t0: float, t1: float, quote: str | None) -> DisplayView:
    """`[t0, t1)` of a recording as an `<audio controls>` element with the audio inline as a data URI (at most
    MEDIA_EMBED_SECONDS of it), captioned with the file and time range and, when given, the quote."""
    end = min(t1, t0 + MEDIA_EMBED_SECONDS)
    caption = f"{file} {_clock(t0)}–{_clock(t1)}"
    notes: list[str] = []
    if end < t1:
        notes.append(f"first {_clock(end - t0)} embedded")
    player = ""
    try:
        if path is None:
            raise LaceleafError("gone", "the recording is not on disk")
        from .media.audio import decode_audio_16k_mono

        import_av()
        audio = decode_audio_16k_mono(path, t0, end)
        if len(audio) == 0:
            notes.append("no audio track")
        else:
            mime, data = _encode_audio(audio)
            if _has_video(path):
                notes.append("audio only")
            player = (
                f'<audio controls preload="auto" style="width:100%;max-width:640px;display:block" '
                f'src="data:{mime};base64,{base64.b64encode(data).decode("ascii")}"></audio>'
            )
    except LaceleafError as exc:
        notes.append(exc.message if exc.code == "missing_dependency" else f"cannot play it here: {exc.message}")
    except Exception as exc:   # an unreadable or corrupt recording shows as its caption
        notes.append(f"cannot play it here: {exc}")
    if notes:
        caption += f" ({'; '.join(notes)})"
    text = caption if quote is None else f"{caption}\n{quote}"
    quote_html = "" if quote is None else f"<blockquote>{html.escape(quote)}</blockquote>"
    markup = f"<figure>{player}<figcaption>{html.escape(caption)}{quote_html}</figcaption></figure>"
    return DisplayView(text, markup)


def render_clip(clip: Clip) -> DisplayView:
    """A clip as a player for its `[t0, t1)` window, captioned with its file and time range."""
    path: str | None = clip.path
    try:
        check_linked(clip.path)
    except LaceleafError:
        path = None
    return _media_view(path, clip.file, clip.t0, clip.t1, None)


def _media_citation_view(citation: Citation, media: Citation) -> DisplayView:
    assert isinstance(media.location, TimeRange)
    try:
        path = media.path
    except LaceleafError:
        path = None
    file = citation.file or media.found_in
    return _media_view(path, file, media.location.t0, media.location.t1, citation.quote or media.quote)


def _citation_item_text_and_html(item: Citation, *, allow_text_mark: bool = False) -> tuple[str, str]:
    loc_desc = repr(item.location)
    head = f"{item.found_in} [{item.label}]" if item.label else item.found_in
    meta_txt = f" meta={item.meta}" if item.meta is not None else ""
    meta_html = f"<pre>{html.escape(str(item.meta))}</pre>" if item.meta is not None else ""
    if item.quote is not None:
        text = f"{head} ({loc_desc}){meta_txt}: {item.quote}"
        quote_html = (_text_span_excerpt_html(item) if allow_text_mark else None) or html.escape(item.quote)
        body = (
            f"<strong>{html.escape(head)}</strong>"
            f"<blockquote>{quote_html}</blockquote>"
            f"<p>{html.escape(loc_desc)}</p>{meta_html}"
        )
        return text, body
    text = f"{head} ({loc_desc}){meta_txt}"
    body = f"<strong>{html.escape(head)}</strong><p>{html.escape(loc_desc)}</p>{meta_html}"
    return text, body


def _render_citation_group(citations: Sequence[Citation], **kwargs: Any) -> DisplayView:
    dpi = _check_dpi(kwargs.get("dpi", DEFAULT_SHOW_DPI))
    chains = [cite.chain() for cite in citations]
    media = _media_surface(chains[0]) if len(citations) == 1 else None
    if media is not None:
        return _media_citation_view(citations[0], media)
    img_tag = _render_visual_img_tag(citations, dpi, anchor_chain=chains[0])
    if img_tag is None:
        text_blocks: list[str] = []
        html_blocks: list[str] = []
        for chain in chains:
            items = [_citation_item_text_and_html(item, allow_text_mark=True) for item in chain]
            text_blocks.append("\n".join(t for t, _ in items))
            html_blocks.append("".join(f"<figure>{body}</figure>" for _, body in items))
        return DisplayView("\n\n".join(text_blocks), "".join(html_blocks))

    text_blocks = []
    caption_parts: list[str] = []
    for chain in chains:
        items = [_citation_item_text_and_html(item, allow_text_mark=False) for item in chain]
        text_blocks.append("\n".join(t for t, _ in items))
        caption_parts.append("".join(f"<div>{body}</div>" for _, body in items))
    markup = f"<figure>{img_tag}<figcaption>{''.join(caption_parts)}</figcaption></figure>"
    return DisplayView("\n\n".join(text_blocks), markup)


def render_citation(citation: Citation, **kwargs: Any) -> DisplayView:
    """Render a single citation with PDF/image highlight compositing or inline text excerpt markup."""
    return _render_citation_group([citation], dpi=kwargs.get("dpi", DEFAULT_SHOW_DPI))


def render_citations(
    citations: Sequence[Citation],
    *,
    render_custom: Callable[[Citation], Callable[..., Any] | None] | None = None,
    **kwargs: Any,
) -> Any:
    """Render citations together, grouping visual citations that share a PDF page or image canvas."""
    items = list(citations)
    if not items:
        if "dpi" in kwargs:
            _check_dpi(kwargs["dpi"])
        return DisplayView("(no citations)", "<p><em>(no citations)</em></p>")
    groups: list[tuple[Callable[..., Any] | None, list[Citation]]] = []
    by_surface: dict[Hashable, list[Citation]] = {}
    for citation in items:
        custom = render_custom(citation) if render_custom is not None else None
        if custom is not None:
            groups.append((custom, [citation]))
            continue
        visual_key = _visual_surface_key(citation)
        if visual_key is not None:
            bucket_list = by_surface.get(visual_key)
            if bucket_list is None:
                bucket_list = []
                by_surface[visual_key] = bucket_list
                groups.append((None, bucket_list))
            bucket_list.append(citation)
        else:
            groups.append((None, [citation]))
    rendered_parts: list[Any] = [
        renderer(group_cites[0], **kwargs) if renderer is not None else _render_citation_group(group_cites, **kwargs)
        for renderer, group_cites in groups
    ]
    if len(rendered_parts) == 1:
        return rendered_parts[0]
    views = [as_display_view(part) for part in rendered_parts]
    return DisplayView(
        "\n\n".join(v.text for v in views),
        "".join(f"<div class='laceleaf-citation-group'>{v.markup}</div>" for v in views),
    )
