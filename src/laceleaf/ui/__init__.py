"""laceleaf.ui: framework-agnostic HTTP routes and zero-build web components for laceleaf buckets.

Serve page images, source files, waveform peaks, citations and UI assets from any Python server:

    from http.server import BaseHTTPRequestHandler
    from laceleaf import ui

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if ui.handle_http(self, bucket):   # serves /laceleaf/page, /laceleaf/file, /laceleaf/peaks, /laceleaf/citation, /laceleaf/ui
                return
            ...

    # URL builders for API JSON payloads:
    #   ui.page_url(hit["unit_ref"], page=hit["page"]) -> "/laceleaf/page/..."
    #   ui.file_url(unit_ref)                          -> "/laceleaf/file/..." (HTTP Range seeking for audio/video)
    #   ui.peaks_url(unit_ref)                         -> "/laceleaf/peaks/..." (cached waveform JSON)
    #   ui.citation_url(ref)                           -> "/laceleaf/citation?ref=..."
    #   ui.crop_url(ref, pad=0.35)                     -> "/laceleaf/crop?ref=..." (cropped PNG around cited box)
    # Also available: ui.dispatch(...), ui.wsgi_app(bucket), ui.asgi_app(bucket), ui.copy_assets(dest).

In HTML (no build step; both components also work standalone from plain URLs and JSON with zero server fetches):

    <link rel="stylesheet" href="/laceleaf/ui/laceleaf-ui.css">
    <script type="module" src="/laceleaf/ui/index.js"></script>
    <laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>
    <laceleaf-player id="player" audio></laceleaf-player>
    <script>
      viewer.show(hit);   // a search(..., highlights=True).to_records() row as JSON, or a citation
      // standalone (no Laceleaf server needed): viewer.src = url; viewer.citation = citeDict; (or viewer.highlights = boxes)
      // audio/video: player.src = ui.file_url(ref); player.setAttribute("peaks-src", ui.peaks_url(ref)); player.rows = segs;
    </script>

Run help(ui.PageViewer) or help(ui.Player), or read ELEMENTS.md next to this file, for full properties and events.
"""
from __future__ import annotations

from .components import (
    Citation,
    Entry,
    Filter,
    Gallery,
    Inspector,
    Map,
    PageViewer,
    Player,
    Table,
    TextView,
    Transcript,
)
from .routes import (
    Response,
    asgi_app,
    asset_names,
    citation_url,
    copy_assets,
    crop_url,
    dispatch,
    file_url,
    handle_http,
    map_meta_url,
    map_points_url,
    map_tile_url,
    page_text_url,
    page_url,
    peaks_url,
    ui_url,
    wsgi_app,
)
from .serve import ActionRunner, ServedApp, serve

__all__ = [
    "ActionRunner",
    "PageViewer",
    "Player",
    "Response",
    "ServedApp",
    "asgi_app",
    "asset_names",
    "citation_url",
    "copy_assets",
    "crop_url",
    "dispatch",
    "file_url",
    "handle_http",
    "map_meta_url",
    "map_points_url",
    "map_tile_url",
    "page_text_url",
    "page_url",
    "peaks_url",
    "serve",
    "ui_url",
    "wsgi_app",
    "Transcript",
    "TextView",
    "Gallery",
    "Table",
    "Filter",
    "Entry",
    "Citation",
    "Inspector",
    "Map",
]


def __dir__() -> list[str]:
    return sorted(set(__all__))
