"""PDF reading, OCR engines, and geometry-preserving form extraction."""
from .forms import (
    BoxLike,
    FormField,
    FormSection,
    FormTemplate,
    build_form_template,
    extract_form,
    inspect_form,
)
from .ocr import (
    OcrEngineRef,
    ocr_engines,
    ocr_pages,
    page_boxes,
    page_text,
    register_ocr_engine,
    unregister_ocr_engine,
)
from .read_pages import ocr, read_pages

__all__ = [
    "BoxLike",
    "FormField",
    "FormSection",
    "FormTemplate",
    "OcrEngineRef",
    "build_form_template",
    "extract_form",
    "inspect_form",
    "ocr",
    "ocr_engines",
    "ocr_pages",
    "page_boxes",
    "page_text",
    "read_pages",
    "register_ocr_engine",
    "unregister_ocr_engine",
]
