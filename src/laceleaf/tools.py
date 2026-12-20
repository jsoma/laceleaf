"""Public alias for ``laceleaf_tools`` (read_pages, ocr, extract, transcribe_audio, html_text, ...)."""
from __future__ import annotations

import sys

import laceleaf_tools as _laceleaf_tools

sys.modules[__name__] = _laceleaf_tools
