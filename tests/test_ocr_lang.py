"""Tests for RapidOCR `lang=` model selection and RTL visual-to-logical reordering."""
from __future__ import annotations

import functools
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

import laceleaf
import laceleaf.offline as offline_mod
import laceleaf_tools

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")


def test_normalize_rapidocr_lang_aliases_and_rejects_unsupported() -> None:
    assert ocr_mod.normalize_rapidocr_lang("ar") == "arabic"
    assert ocr_mod.normalize_rapidocr_lang("Persian") == "arabic"
    assert ocr_mod.normalize_rapidocr_lang("ru") == "cyrillic"
    assert ocr_mod.normalize_rapidocr_lang("thai") == "th"
    assert ocr_mod.normalize_rapidocr_lang("hi") == "devanagari"
    assert ocr_mod.normalize_rapidocr_lang("ko") == "korean"
    assert ocr_mod.normalize_rapidocr_lang("greek") == "el"
    assert ocr_mod.normalize_rapidocr_lang("zh-Hant") == "chinese_cht"
    assert ocr_mod.normalize_rapidocr_lang("chinese-cht") == "chinese_cht"
    assert ocr_mod.normalize_rapidocr_lang("ka") == "ka"
    assert ocr_mod.normalize_rapidocr_lang("kannada") == "ka"
    for alias, expected in (
        ("dutch", "latin"),
        ("polish", "latin"),
        ("vietnamese", "latin"),
        ("indonesian", "latin"),
        ("bulgarian", "cyrillic"),
        ("serbian", "cyrillic"),
        ("belarusian", "cyrillic"),
        ("kazakh", "cyrillic"),
        ("marathi", "devanagari"),
        ("nepali", "devanagari"),
        ("sanskrit", "devanagari"),
    ):
        assert ocr_mod.normalize_rapidocr_lang(alias) == expected

    for bad in ("hebrew", "he", "klingon"):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            laceleaf_tools.ocr_pages(lang=bad)
        assert exc.value.code == "invalid_argument"


def test_reverse_rtl_visual_text_preserves_embedded_ltr_runs_and_brackets() -> None:
    # Pure visual Arabic -> logical Arabic.
    assert ocr_mod._reverse_rtl_visual_text("ةدحتملا ممألا") == "الأمم المتحدة"
    # Mixed Arabic + year + Latin acronym keeps LTR runs forward while reversing RTL flow.
    assert ocr_mod._reverse_rtl_visual_text("2026 ماع ةدحتملا ممألا") == "الأمم المتحدة عام 2026"
    assert ocr_mod._reverse_rtl_visual_text("2026/05/12 (ىلوألا) ةداملا") == "المادة (الأولى) 2026/05/12"
    assert ocr_mod._reverse_rtl_visual_text("UN ةدحتملا ممألا") == "الأمم المتحدة UN"
    # Comma-separated Western and Arabic-Indic numbers and percentages stay intact.
    assert ocr_mod._reverse_rtl_visual_text("1,234.50 غلبملا") == "المبلغ 1,234.50"
    assert ocr_mod._reverse_rtl_visual_text("1,234,567 غلبملا") == "المبلغ 1,234,567"
    assert ocr_mod._reverse_rtl_visual_text("١٬٢٣٤٫٥٠ غلبملا") == "المبلغ ١٬٢٣٤٫٥٠"
    assert ocr_mod._reverse_rtl_visual_text("50% ةبسن") == "نسبة 50%"
    # Multi-word LTR phrases and accented Latin letters stay forward left-to-right.
    assert ocr_mod._reverse_rtl_visual_text("United Nations ةدحتملا ممألا") == "الأمم المتحدة United Nations"
    assert ocr_mod._reverse_rtl_visual_text("USD 1200 غلبملا") == "المبلغ USD 1200"
    assert ocr_mod._reverse_rtl_visual_text("Café ىهقم") == "مقهى Café"
    # Trailing sentence punctuation and paired brackets mirror properly in RTL context.
    assert ocr_mod._reverse_rtl_visual_text(".2026 ماع") == "عام 2026."
    assert ocr_mod._reverse_rtl_visual_text("«ىلوألا» ةداملا") == "المادة «الأولى»"
    assert ocr_mod._reverse_rtl_visual_text("‹ىلوألا› ةداملا") == "المادة ‹الأولى›"
    # Purely Latin/numeric lines on a bilingual page remain untouched.
    assert ocr_mod._reverse_rtl_visual_text("Page 12 - UN 2026") == "Page 12 - UN 2026"


def test_reorder_rtl_words_matches_line_text_for_ltr_runs_brackets_and_boundary_punct() -> None:
    def _mk_words(tokens: list[str]) -> list[dict[str, Any]]:
        return [
            {"text": tok, "x0": round(i * 0.1, 2), "y0": 0.1, "x1": round(i * 0.1 + 0.08, 2), "y1": 0.3}
            for i, tok in enumerate(tokens)
        ]

    # Multi-word LTR runs preserve internal left-to-right word order while reversing overall RTL flow.
    un_words = ocr_mod._reorder_rtl_words(_mk_words(["United", "Nations", "ةدحتملا", "ممألا"]))
    assert [w["text"] for w in un_words] == ["الأمم", "المتحدة", "United", "Nations"]
    assert [w["x0"] for w in un_words] == [0.3, 0.2, 0.0, 0.1]
    assert " ".join(w["text"] for w in un_words) == ocr_mod._reverse_rtl_visual_text("United Nations ةدحتملا ممألا")

    usd_words = ocr_mod._reorder_rtl_words(_mk_words(["USD", "1200", "غلبملا"]))
    assert [w["text"] for w in usd_words] == ["المبلغ", "USD", "1200"]
    assert " ".join(w["text"] for w in usd_words) == ocr_mod._reverse_rtl_visual_text("USD 1200 غلبملا")

    # Standalone bracket tokens mirror from visual-LTR to logical-RTL while preserving their boxes.
    bracket_words = ocr_mod._reorder_rtl_words(_mk_words(["(", "ىلوألا", ")"]))
    assert [w["text"] for w in bracket_words] == ["(", "الأولى", ")"]
    assert [w["x0"] for w in bracket_words] == [0.2, 0.1, 0.0]
    assert "".join(w["text"] for w in bracket_words) == ocr_mod._reverse_rtl_visual_text("(ىلوألا)")

    # Attached boundary punctuation on non-RTL tokens flips consistently with line["text"].
    punct_words = ocr_mod._reorder_rtl_words(_mk_words([".2026", "ماع"]))
    assert [w["text"] for w in punct_words] == ["عام", "2026."]
    assert " ".join(w["text"] for w in punct_words) == ocr_mod._reverse_rtl_visual_text(".2026 ماع")

    # Accented Latin and comma-separated numbers stay forward.
    num_words = ocr_mod._reorder_rtl_words(_mk_words(["1,234.50", "Café", "غلبملا"]))
    assert [w["text"] for w in num_words] == ["المبلغ", "1,234.50", "Café"]
    assert " ".join(w["text"] for w in num_words) == ocr_mod._reverse_rtl_visual_text("1,234.50 Café غلبملا")


def test_rapidocr_arabic_online_uses_rec_model_path_and_reorders_lines_and_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    downloaded: list[tuple[str, Path]] = []

    class StubRapidOCR:
        def __init__(self, params: dict[str, Any] | None = None) -> None:
            calls.append(dict(params or {}))

        def __call__(self, image: Any, *, return_word_box: bool = False) -> Any:
            return SimpleNamespace(
                boxes=[
                    [[10, 10], [200, 10], [200, 30], [10, 30]],
                    [[10, 40], [100, 40], [100, 60], [10, 60]],
                ],
                txts=["2026 ماع ةدحتملا ممألا", "Page 1"],
                word_results=[
                    [
                        ("2026", 0.99, [[10, 10], [50, 10], [50, 30], [10, 30]]),
                        ("ماع", 0.98, [[60, 10], [100, 10], [100, 30], [60, 30]]),
                        ("ةدحتملا", 0.97, [[110, 10], [155, 10], [155, 30], [110, 30]]),
                        ("ممألا", 0.97, [[160, 10], [200, 10], [200, 30], [160, 30]]),
                    ],
                    [
                        ("Page", 0.99, [[10, 40], [55, 40], [55, 60], [10, 60]]),
                        ("1", 0.99, [[60, 40], [90, 40], [90, 60], [60, 60]]),
                    ],
                ],
            )

    class StubDownloadFile:
        @classmethod
        def run(cls, inp: Any) -> None:
            save_path = Path(inp.save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_bytes(b"onnx-arabic")
            downloaded.append((str(inp.file_url), save_path))

    class StubDownloadFileInput:
        def __init__(self, *, file_url: str, sha256: str | None, save_path: Path, logger: Any) -> None:
            self.file_url = file_url
            self.sha256 = sha256
            self.save_path = save_path
            self.logger = logger

    model_url = "https://example.invalid/arabic_PP-OCRv5_rec_mobile.onnx"
    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setattr(ocr_mod, "_resolve_local_rapidocr_params", lambda *a, **kw: ())
    monkeypatch.setattr(ocr_mod, "_rapidocr_cache_dir", lambda _mod: tmp_path)
    monkeypatch.setattr(
        ocr_mod,
        "_rapidocr_rec_spec_for_lang",
        lambda _mod, lang: {"model_dir": model_url, "SHA256": "abc123"} if lang == "arabic" else None,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=StubRapidOCR))
    monkeypatch.setitem(sys.modules, "rapidocr.utils", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "rapidocr.utils.download_file",
        SimpleNamespace(DownloadFile=StubDownloadFile, DownloadFileInput=StubDownloadFileInput),
    )
    monkeypatch.setitem(sys.modules, "rapidocr.utils.log", SimpleNamespace(logger=None))

    img = Image.new("RGB", (220, 80), "white")
    lines = ocr_mod._rapidocr(img, lang="ar")
    assert [line["text"] for line in lines] == ["الأمم المتحدة عام 2026", "Page 1"]
    assert [w["text"] for w in lines[0]["words"]] == ["الأمم", "المتحدة", "عام", "2026"]
    assert [w["text"] for w in lines[1]["words"]] == ["Page", "1"]

    expected_path = tmp_path / "arabic_PP-OCRv5_rec_mobile.onnx"
    assert downloaded == [(model_url, expected_path)]
    assert calls[0]["Rec.model_path"] == str(expected_path)
    assert "Rec.lang_type" not in calls[0]
    assert "Rec.ocr_version" not in calls[0]
    assert "Rec.model_type" not in calls[0]


def test_rapidocr_default_lang_calls_get_rapidocr_with_single_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_threads: list[int | None] = []

    def fake_get_rapidocr(cpu_threads: int | None = None) -> Any:
        seen_threads.append(cpu_threads)
        return lambda _img, **_kw: SimpleNamespace(
            boxes=[[[10, 10], [90, 10], [90, 30], [10, 30]]],
            txts=["HELLO"],
        )

    monkeypatch.setattr(ocr_mod, "_get_rapidocr", fake_get_rapidocr)
    img = Image.new("RGB", (100, 40), "white")
    lines = ocr_mod._rapidocr(img, cpu_threads=2)
    assert seen_threads == [2]
    assert [line["text"] for line in lines] == ["HELLO"]


def test_rapidocr_offline_uncached_lang_fails_closed_with_prefetch_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_mod, "_resolve_local_rapidocr_params", lambda *a, **kw: ())
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=object))
    with offline_mod.offline_scope(True), pytest.raises(laceleaf.LaceleafError) as exc:
        ocr_mod._get_rapidocr(rec_lang="ar")
    assert exc.value.code == "offline"
    assert "laceleaf models prefetch <dir> rapidocr:arabic" in str(exc.value)


def test_rapidocr_local_first_loads_per_language_model_from_staged_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rapidocr_mod = pytest.importorskip("rapidocr")
    models_dir = tmp_path / "models" / "rapidocr"
    models_dir.mkdir(parents=True)
    monkeypatch.setenv("LACELEAF_MODELS_DIR", str(tmp_path / "models"))

    specs = ocr_mod._default_rapidocr_specs(rapidocr_mod, rec_lang="ru")
    for spec in specs.values():
        (models_dir / Path(str(spec["model_dir"])).name).write_bytes(b"onnx")

    resolved = dict(ocr_mod._resolve_local_rapidocr_params(rapidocr_mod, require_local=True, rec_lang="ru"))
    assert "cyrillic" in Path(resolved["Rec.model_path"]).name.lower()


def test_rapidocr_default_specs_memoized_and_model_caches_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    import laceleaf_tools.media.audio as audio_mod
    import laceleaf_tools.vectors.e5 as e5_mod

    rapidocr_mod = pytest.importorskip("rapidocr")
    orig_loader = rapidocr_mod.RapidOCR._load_config
    load_calls = 0

    @functools.wraps(orig_loader)
    def counting_loader(*args: Any, **kwargs: Any) -> Any:
        nonlocal load_calls
        load_calls += 1
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(rapidocr_mod.RapidOCR, "_load_config", staticmethod(counting_loader))
    s1 = ocr_mod._default_rapidocr_specs(rapidocr_mod)
    s2 = ocr_mod._default_rapidocr_specs(rapidocr_mod)
    assert s1 == s2
    assert load_calls == 1
    # Returned dicts are fresh copies so caller mutation cannot poison the cache.
    s1["Det"]["model_dir"] = "mutated"
    assert ocr_mod._default_rapidocr_specs(rapidocr_mod)["Det"]["model_dir"] != "mutated"

    # Aliases of the same language share one memoized entry.
    a1 = ocr_mod._default_rapidocr_specs(rapidocr_mod, rec_lang="ar")
    a2 = ocr_mod._default_rapidocr_specs(rapidocr_mod, rec_lang="arabic")
    assert a1 == a2
    assert load_calls == 2

    assert ocr_mod._rapidocr_engine.cache_info().maxsize == 4
    assert ocr_mod._rapid_orientation_classifier.cache_info().maxsize == 2
    assert e5_mod._session.cache_info().maxsize == 2
    assert audio_mod._whisper_model.cache_info().maxsize == 2


def test_ocr_pages_emits_rotation_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def stub_engine(image: Any) -> list[dict[str, Any]]:
        return [{"text": "ROTATED", "x0": 0.1, "y0": 0.1, "x1": 0.8, "y1": 0.2}]

    class StubOri:
        def __call__(self, _img: Any) -> tuple[str, float]:
            return "90", 0.99

    monkeypatch.setattr(
        ocr_mod,
        "_rapid_orientation_classifier",
        functools.lru_cache(maxsize=2)(ocr_mod._rapid_orientation_classifier.__wrapped__),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapid_orientation", SimpleNamespace(RapidOrientation=StubOri))

    pdf_path = tmp_path / "scan.pdf"
    Image.new("RGB", (200, 300), "white").save(pdf_path, "PDF", resolution=72.0)

    laceleaf_tools.register_ocr_engine("test_rot_col_ocr", stub_engine, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf_path])
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_rot_col_ocr", auto_rotate=False, dpi=72),
                into="ocr_off",
                strict=True,
            )
            b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_rot_col_ocr", auto_rotate=True, dpi=72),
                into="ocr_on",
                strict=True,
            )
            assert b.sql("SELECT rotation FROM ocr_off").fetchall() == [(0,)]
            assert b.sql("SELECT rotation FROM ocr_on").fetchall() == [(90,)]
    finally:
        laceleaf_tools.unregister_ocr_engine("test_rot_col_ocr")
