"""`laceleaf_tools.ocr_engines()` lists the OCR engines registered in this process."""
import laceleaf_tools


def _fake(image):
    return [{"text": "text", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}]


def test_ocr_engines_lists_builtin_and_registered_names():
    assert "rapidocr" in laceleaf_tools.ocr_engines()
    laceleaf_tools.register_ocr_engine("listed_ocr", _fake, version="1")
    try:
        names = laceleaf_tools.ocr_engines()
        assert "listed_ocr" in names and names == tuple(sorted(names))
    finally:
        laceleaf_tools.unregister_ocr_engine("listed_ocr")
    assert "listed_ocr" not in laceleaf_tools.ocr_engines()
