"""laceleaf_tools: bundled PDF text, OCR, extraction, audio, similarity and HTML tools for laceleaf buckets.

Start PDFs with `laceleaf_tools.read_pages(b, "files")` (searchable via `.search(..., highlights=True)`)
or re-OCR scans/garbled pages with `laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")`.
Add your own OCR with `register_ocr_engine(name, fn)`; `unregister_ocr_engine(name)` removes it.
Other tools: `extract`, `find_mentions`, `extract_form`, `embed`, `cluster_pages`, `transcribe_audio`,
`video_frames`, `html_text`, `plain_text`, `unzip_csv`. See `help(laceleaf_tools.<name>)`, `help(laceleaf)`,
`help(laceleaf.ui)`, and `AGENTS.md`.
"""
# Types the tools return and the register_* functions are re-exported `as` themselves: importable and typed, but off
# `__all__`, so help(laceleaf_tools) and dir(laceleaf_tools) list the tools.
from .extraction import (
    ExtractorRef as ExtractorRef,
)
from .extraction import (
    Template as Template,
)
from .extraction import (
    extract,
    extract_columns,
    find_mentions,
)
from .extraction import (
    register_extractor as register_extractor,
)
from .extraction import (
    unregister_extractor as unregister_extractor,
)
from .files import (
    HtmlBlock as HtmlBlock,
)
from .files import (
    HtmlDocument as HtmlDocument,
)
from .files import (
    HtmlLink as HtmlLink,
)
from .files import (
    HtmlMark as HtmlMark,
)
from .files import (
    ZipRow as ZipRow,
)
from .files import (
    decode_html_bytes,
    html_links,
    html_marks,
    html_passages,
    html_text,
    parse_html,
    plain_text,
    resolve_href,
    unzip_csv,
)
from .geo import GEOCODE_KEYS, GEOCODE_PROVIDERS, geocode
from .media import (
    TranscriberRef as TranscriberRef,
)
from .media import (
    register_transcriber as register_transcriber,
)
from .media import (
    transcribe_audio,
    video_frames,
)
from .media import (
    unregister_transcriber as unregister_transcriber,
)
from .pdfs import (
    FormField as FormField,
)
from .pdfs import (
    FormSection as FormSection,
)
from .pdfs import (
    FormTemplate as FormTemplate,
)
from .pdfs import (
    OcrEngineRef as OcrEngineRef,
)
from .pdfs import (
    build_form_template,
    extract_form,
    inspect_form,
    ocr,
    ocr_engines,
    ocr_pages,
    page_boxes,
    page_text,
    read_pages,
)
from .pdfs import (
    register_ocr_engine as register_ocr_engine,
)
from .pdfs import (
    unregister_ocr_engine as unregister_ocr_engine,
)
from .vectors import (
    Embedder as Embedder,
)
from .vectors import (
    LabellerRef as LabellerRef,
)
from .vectors import (
    LabelSample as LabelSample,
)
from .vectors import (
    cluster,
    cluster_pages,
    embed,
    label_clusters,
    page_fingerprint,
)
from .vectors import (
    e5 as _e5,  # noqa: F401  # registers the "e5" model bundle with laceleaf.register_model
)
from .vectors import (
    register_embedder as register_embedder,
)
from .vectors import (
    register_labeller as register_labeller,
)
from .vectors import (
    unregister_embedder as unregister_embedder,
)
from .vectors import (
    unregister_labeller as unregister_labeller,
)

__all__ = [
    "GEOCODE_KEYS",
    "GEOCODE_PROVIDERS",
    "build_form_template",
    "cluster",
    "cluster_pages",
    "decode_html_bytes",
    "embed",
    "extract",
    "extract_columns",
    "extract_form",
    "find_mentions",
    "geocode",
    "html_links",
    "html_marks",
    "html_passages",
    "html_text",
    "inspect_form",
    "label_clusters",
    "ocr",
    "ocr_engines",
    "ocr_pages",
    "page_boxes",
    "page_fingerprint",
    "page_text",
    "parse_html",
    "plain_text",
    "read_pages",
    "resolve_href",
    "transcribe_audio",
    "unzip_csv",
    "video_frames",
]


def __dir__() -> list[str]:
    return sorted(set(__all__))
