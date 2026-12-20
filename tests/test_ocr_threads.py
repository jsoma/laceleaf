"""Tests for card #5934: RapidOCR CPU thread control (`cpu_threads` and `ORT_NUM_THREADS`)."""
from __future__ import annotations

import functools
import importlib
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import make_pdf, pdf_bytes

import laceleaf
import laceleaf_tools
from laceleaf.pipeline import recipe_tools

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")


def _fake_rapidocr_module(created: list[dict[str, Any] | None]) -> SimpleNamespace:
    class FakeRapidOCR:
        def __init__(self, *, params: dict[str, Any] | None = None) -> None:
            created.append(params)

        def __call__(self, image: Any, **_kw: Any) -> Any:
            w, h = image.size
            return SimpleNamespace(
                boxes=[[(0, 0), (w / 2, 0), (w / 2, h / 4), (0, h / 4)]],
                txts=["SCANNED LINE"],
            )

    return SimpleNamespace(RapidOCR=FakeRapidOCR)


def test_ocr_pages_signature_includes_cpu_threads() -> None:
    sig = inspect.signature(laceleaf_tools.ocr_pages)
    assert "cpu_threads" in sig.parameters
    assert sig.parameters["cpu_threads"].default is None


@pytest.mark.parametrize("invalid", [True, False, 0, -1, -8, 1.5, "2", [2]])
def test_ocr_pages_rejects_invalid_cpu_threads(invalid: Any) -> None:
    with pytest.raises(laceleaf.LaceleafError, match="cpu_threads") as exc:
        laceleaf_tools.ocr_pages(cpu_threads=invalid)
    assert exc.value.code == "invalid_argument"


def test_custom_ocr_engine_cpu_threads_validation_and_forwarding(tmp_path: Path) -> None:
    seen: list[int | None] = []

    def plain_engine(image: Any) -> list[dict[str, Any]]:
        return [{"text": "plain", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    def threaded_engine(image: Any, *, cpu_threads: int | None = None) -> list[dict[str, Any]]:
        seen.append(cpu_threads)
        return [{"text": f"threaded:{cpu_threads}", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    laceleaf_tools.register_ocr_engine("test_plain_threads_ocr", plain_engine, version="1")
    laceleaf_tools.register_ocr_engine("test_threaded_ocr", threaded_engine, version="1")
    try:
        with pytest.raises(laceleaf.LaceleafError, match="cpu_threads") as exc:
            laceleaf_tools.ocr_pages(engine="test_plain_threads_ocr", cpu_threads=2)
        assert exc.value.code == "invalid_argument"

        pdf = make_pdf(tmp_path / "scan.pdf", [""])
        with laceleaf.open(tmp_path / "bucket", create=True) as b:
            b.add_files("docs", [pdf])
            res = b.pages("docs").run(
                laceleaf_tools.ocr_pages(engine="test_threaded_ocr", cpu_threads=3, force=True),
                into="ocr",
                strict=True,
            )
            assert res.summary.processed == 1
            assert b.sql("SELECT text FROM ocr").fetchall() == [("threaded:3",)]
        assert seen == [3]
    finally:
        laceleaf_tools.unregister_ocr_engine("test_plain_threads_ocr")
        laceleaf_tools.unregister_ocr_engine("test_threaded_ocr")


def test_rapidocr_params_forwarding_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, Any] | None] = []
    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", _fake_rapidocr_module(created))
    monkeypatch.delenv("ORT_NUM_THREADS", raising=False)

    pdf1 = make_pdf(tmp_path / "p1.pdf", [""])
    pdf2 = make_pdf(tmp_path / "p2.pdf", [""])
    pdf3 = make_pdf(tmp_path / "p3.pdf", [""])
    pdf4 = make_pdf(tmp_path / "p4.pdf", [""])

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        # 1. Default (unset ORT_NUM_THREADS, cpu_threads=None) uses bounded default threads
        b.add_files("d1", [pdf1])
        b.pages("d1").run(laceleaf_tools.ocr_pages(force=True), into="o1", strict=True)
        expected_default = min(4, os.cpu_count() or 1)
        assert created == [{
            "EngineConfig.onnxruntime.intra_op_num_threads": expected_default,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }]

        # 2. ORT_NUM_THREADS honored when cpu_threads is None
        monkeypatch.setenv("ORT_NUM_THREADS", "3")
        b.add_files("d2", [pdf2])
        b.pages("d2").run(laceleaf_tools.ocr_pages(force=True), into="o2", strict=True)
        assert created[-1] == {
            "EngineConfig.onnxruntime.intra_op_num_threads": 3,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }

        # 3. Explicit cpu_threads overrides ORT_NUM_THREADS
        b.add_files("d3", [pdf3])
        b.pages("d3").run(laceleaf_tools.ocr_pages(force=True, cpu_threads=1), into="o3", strict=True)
        assert created[-1] == {
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }

        # 4. Cache reuse: matching ORT_NUM_THREADS=1 reuses the cpu_threads=1 instance
        monkeypatch.setenv("ORT_NUM_THREADS", "1")
        b.add_files("d4", [pdf4])
        b.pages("d4").run(laceleaf_tools.ocr_pages(force=True), into="o4", strict=True)
        assert len(created) == 3


@pytest.mark.parametrize("bad_env", ["0", "-2", "abc", "1.5"])
def test_invalid_ort_num_threads_env_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_env: str,
) -> None:
    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setenv("ORT_NUM_THREADS", bad_env)
    with pytest.raises(laceleaf.LaceleafError, match="ORT_NUM_THREADS") as exc:
        ocr_mod._get_rapidocr()
    assert exc.value.code == "invalid_argument"


def test_rapidocr_cache_isolated_per_thread_setting_and_recipe_invariant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, Any] | None] = []
    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rapidocr", _fake_rapidocr_module(created))
    monkeypatch.delenv("ORT_NUM_THREADS", raising=False)

    # Recipe identity is invariant to cpu_threads, and portable kwargs preserve it.
    base_tool = laceleaf_tools.ocr_pages(dpi=150)
    t1_tool = laceleaf_tools.ocr_pages(dpi=150, cpu_threads=1)
    t2_tool = laceleaf_tools.ocr_pages(dpi=150, cpu_threads=2)
    assert recipe_tools.identity(base_tool) == recipe_tools.identity(t1_tool)
    assert recipe_tools.identity(base_tool) == recipe_tools.identity(t2_tool)
    port = recipe_tools.portable(t2_tool)
    assert port is not None
    assert port["settings"]["cpu_threads"] == 2

    bucket_path = tmp_path / "bucket"
    p1 = make_pdf(tmp_path / "one.pdf", [""])
    p2 = make_pdf(tmp_path / "two.pdf", [""])
    p3 = make_pdf(tmp_path / "three.pdf", [""])

    with laceleaf.open(bucket_path, create=True) as b:
        b.add_files("scans", [p1])
        res1 = b.pages("scans").run(laceleaf_tools.ocr_pages(force=True, cpu_threads=1), into="ocr", strict=True)
        assert res1.summary.processed == 1

        # Changing cpu_threads must reuse cached OCR results (no invalidation).
        res_reuse = b.pages("scans").run(laceleaf_tools.ocr_pages(force=True, cpu_threads=2), into="ocr", strict=True)
        assert res_reuse.summary.reused == 1
        assert res_reuse.summary.processed == 0

        # New pages processed under cpu_threads=2 instantiate a distinct cached engine once.
        b.add_files("scans", [p2])
        res2 = b.pages("scans").run(laceleaf_tools.ocr_pages(force=True, cpu_threads=2), into="ocr", strict=True)
        assert res2.summary.processed == 1 and res2.summary.reused == 1

        b.add_files("scans", [p3])
        res3 = b.pages("scans").run(laceleaf_tools.ocr_pages(force=True, cpu_threads=2), into="ocr", strict=True)
        assert res3.summary.processed == 1 and res3.summary.reused == 2

        # Recipe persistence across reopen with cpu_threads change.
        b.define("rec_ocr", laceleaf_tools.ocr_pages(force=True, cpu_threads=1), over=b.pages("scans"))
        b.refresh()

    assert [c["EngineConfig.onnxruntime.intra_op_num_threads"] for c in created if c is not None] == [1, 2]

    with laceleaf.open(bucket_path, create=False) as b:
        plan_reopen = b.plan()
        assert (plan_reopen["rec_ocr"].state, plan_reopen["rec_ocr"].to_run, plan_reopen["rec_ocr"].reused) == (
            "planned", 0, 3,
        )
        # Re-defining the recipe with a different cpu_threads keeps all 3 cached pages reusable.
        b.define("rec_ocr", laceleaf_tools.ocr_pages(force=True, cpu_threads=2), over=b.pages("scans"))
        plan_retuned = b.plan()
        assert (plan_retuned["rec_ocr"].state, plan_retuned["rec_ocr"].to_run, plan_retuned["rec_ocr"].reused) == (
            "planned", 0, 3,
        )


def test_real_rapidocr_caps_onnxruntime_session_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(ocr_mod, "_rapidocr_engine", functools.cache(ocr_mod._rapidocr_engine.__wrapped__))
    monkeypatch.delenv("ORT_NUM_THREADS", raising=False)

    pdf = tmp_path / "real.pdf"
    pdf.write_bytes(pdf_bytes([b"BT /F1 36 Tf 72 600 Td (Hello RapidOCR 2026) Tj ET"]))
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_files("docs", [pdf])
        res = b.pages("docs").run(
            laceleaf_tools.ocr_pages(force=True, cpu_threads=1),
            into="ocr",
            strict=True,
        )
        assert res.summary.processed == 1
        text = b.sql("SELECT text FROM ocr").fetchone()[0]
        assert "RapidOCR" in text or "Hello" in text

    engine = ocr_mod._rapidocr_engine(1)
    checked_stages = 0
    for stage_attr in ("text_det", "text_cls", "text_rec"):
        stage = getattr(engine, stage_attr, None)
        assert stage is not None, f"expected {stage_attr} session to be initialized"
        opts = stage.session.session.get_session_options()
        assert opts.intra_op_num_threads == 1
        assert opts.inter_op_num_threads == 1
        checked_stages += 1
    assert checked_stages == 3
