"""Non-PDF file readers: HTML parsing, plain text decoding, and zipped CSV streaming."""
from .html import (
    HtmlBlock,
    HtmlDocument,
    HtmlLink,
    HtmlMark,
    decode_html_bytes,
    html_links,
    html_marks,
    html_passages,
    html_text,
    parse_html,
    resolve_href,
)
from .text import plain_text
from .zipcsv import ZipRow, unzip_csv

__all__ = [
    "HtmlBlock",
    "HtmlDocument",
    "HtmlLink",
    "HtmlMark",
    "ZipRow",
    "decode_html_bytes",
    "html_links",
    "html_marks",
    "html_passages",
    "html_text",
    "parse_html",
    "plain_text",
    "resolve_href",
    "unzip_csv",
]
