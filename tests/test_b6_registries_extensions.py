"""Tests for Lane B6: explicit plugin registration, EngineRegistry consolidation, and single media extension source."""
from __future__ import annotations

import gc
import importlib
import importlib.metadata
import inspect
import os
import subprocess
import sys
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import laceleaf
import laceleaf_tools
from laceleaf.core.spec import code_fingerprint
from laceleaf.errors import LaceleafError
from laceleaf.media import blobs
from laceleaf.media import formats as media
from laceleaf.pipeline import documents
from laceleaf.search import semantic
from laceleaf.units import plugins
from laceleaf_tools._common._registry import EngineRef, EngineRegistry
from laceleaf_tools.media import audio

ocr = importlib.import_module("laceleaf_tools.pdfs.ocr")
extract_mod = importlib.import_module("laceleaf_tools.extraction.extract")
embed_mod = importlib.import_module("laceleaf_tools.vectors.embed")


def test_unregistered_kinds_do_not_discover_installed_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(**kwargs: Any) -> None:
        pytest.fail("registry lookup triggered package discovery")

    monkeypatch.setattr(importlib.metadata, "entry_points", unexpected)
    assert plugins.location_spec_for_kind("missing_kind") is None
    assert plugins.get_unit_adapter("missing_kind") is None


def test_plugin_cannot_replace_or_unregister_a_builtin_location() -> None:
    for cls, kind in [(object, "box"), (laceleaf.Box, "custom_box")]:
        with pytest.raises(LaceleafError, match="built-in location"):
            laceleaf.register_location(cls, kind=kind, to_record=lambda loc: {}, from_record=lambda rec, version: cls())
    with pytest.raises(LaceleafError, match="built-in location"):
        laceleaf.unregister_location("box")
    spec = plugins.location_spec_for_kind("box")
    assert spec is not None and spec.cls is laceleaf.Box and spec.builtin


def test_all_bundled_tools_use_shared_engine_registry() -> None:
    assert isinstance(ocr._REGISTRY, EngineRegistry)
    assert isinstance(audio._REGISTRY, EngineRegistry)
    assert isinstance(extract_mod._REGISTRY, EngineRegistry)
    assert isinstance(embed_mod._REGISTRY, EngineRegistry)

    assert issubclass(ocr.OcrEngineRef, EngineRef)
    assert issubclass(audio.TranscriberRef, EngineRef)
    assert issubclass(extract_mod.ExtractorRef, EngineRef)
    assert issubclass(embed_mod.EmbedderRef, EngineRef)

    # Built-in default engines are registered in each module's EngineRegistry.
    assert ocr._REGISTRY.get("rapidocr").name == "rapidocr"
    assert audio._REGISTRY.get("faster-whisper").name == "faster-whisper"
    assert extract_mod._REGISTRY.get("litellm").name == "litellm"
    assert embed_mod._REGISTRY.get("hash").name == "hash"
    assert embed_mod._REGISTRY.get("litellm").name == "litellm"

    # version_tag handles explicit None engine setting by falling back to default.
    assert ocr._REGISTRY.version_tag("5", {"engine": None}, default="rapidocr") == ocr._REGISTRY.version_tag(
        "5", {}, default="rapidocr"
    )

    # EngineRegistry validation: rejects blank names, non-callables, blank/bool versions, unknown engines.
    reg: EngineRegistry[EngineRef] = EngineRegistry(
        label="test engine",
        allowed_options=frozenset(),
        ref_type=EngineRef,
        protected=frozenset({"builtin"}),
    )
    reg.register("builtin", lambda x: x, version="1")
    for bad_name in ("", "   ", 123):
        with pytest.raises(LaceleafError) as exc:
            reg.register(bad_name, lambda x: x)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as exc_nc:
        reg.register("ok", "not_callable")  # type: ignore[arg-type]
    assert exc_nc.value.code == "invalid_argument"
    for bad_ver in ("", "   ", True, 1.5):
        with pytest.raises(LaceleafError) as exc_v:
            reg.register("ok", lambda x: x, version=bad_ver)  # type: ignore[arg-type]
        assert exc_v.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as exc_prot:
        reg.unregister("builtin")
    assert exc_prot.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as exc_missing:
        reg.get("missing")
    assert exc_missing.value.code == "invalid_argument"


def test_embed_registry_parity_register_unregister_fingerprint_and_semantic_sync(
    tmp_path: Path,
) -> None:
    def custom_v1(texts: Sequence[str], *, dim: int | None = None) -> list[list[float]]:
        d = int(dim or 4)
        return [[float(len(t) + i + 1) for i in range(d)] for t in texts]

    def custom_v1_changed_body(texts: Sequence[str], *, dim: int | None = None) -> list[list[float]]:
        d = int(dim or 4)
        return [[float(len(t) * 2 + i + 1) for i in range(d)] for t in texts]

    laceleaf_tools.register_embedder("b6_custom", custom_v1, version="1")
    try:
        entry = embed_mod._REGISTRY.get("b6_custom")
        assert entry.name == "b6_custom"
        assert entry.version == "1"
        assert entry.code_fp == code_fingerprint(custom_v1)

        cfg_tool = laceleaf_tools.embed(engine="b6_custom", dim=4)
        assert cfg_tool.settings is not None
        ref = cfg_tool.settings["engine"]
        assert isinstance(ref, embed_mod.EmbedderRef)
        assert ref.__laceleaf_fingerprint__() == ("b6_custom", "1", code_fingerprint(custom_v1))

        tag_v1 = embed_mod._embed_version(dict(cfg_tool.settings))

        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_table("docs", [{"id": 1, "text": "Bridge contract approval"}], key="id")
            b.run(cfg_tool, over="docs", into="vecs")
            assert b["vecs"].similar("Bridge", limit=1).fetchone() is not None

            # Changing callable body (even with same version string) changes code_fp and recipe version tag.
            laceleaf_tools.register_embedder("b6_custom", custom_v1_changed_body, version="1")
            cfg_tool_changed = laceleaf_tools.embed(engine="b6_custom", dim=4)
            assert cfg_tool_changed.settings is not None
            tag_changed = embed_mod._embed_version(dict(cfg_tool_changed.settings))
            assert tag_changed != tag_v1

            # Bumping version triggers stale_embeddings on semantic search.
            laceleaf_tools.register_embedder("b6_custom", custom_v1, version="2")
            with pytest.raises(LaceleafError) as exc_stale:
                b["vecs"].similar("Bridge")
            assert exc_stale.value.code == "stale_embeddings"
    finally:
        laceleaf_tools.unregister_embedder("b6_custom")

    with pytest.raises(LaceleafError) as exc_gone:
        embed_mod._REGISTRY.get("b6_custom")
    assert exc_gone.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as exc_sem_gone:
        semantic.config("b6_custom")
    assert exc_sem_gone.value.code == "invalid_argument"

    for builtin in ("hash", "litellm"):
        with pytest.raises(LaceleafError) as exc_builtin:
            laceleaf_tools.unregister_embedder(builtin)
        assert exc_builtin.value.code == "invalid_argument"


def test_embedder_registry_single_source_no_callable_leak() -> None:
    assert embed_mod._REGISTRY is semantic._REGISTRY

    class _Backend:
        def __call__(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    # Forward direction: register via laceleaf_tools, unregister via laceleaf.search.semantic -> no lingering reference.
    backend_a: _Backend | None = _Backend()
    ref_a = weakref.ref(backend_a)
    laceleaf_tools.register_embedder("b6_leak_a", backend_a, version="1")
    try:
        semantic.unregister_embedder("b6_leak_a")
        backend_a = None
        gc.collect()
        assert ref_a() is None
        with pytest.raises(LaceleafError) as exc_a:
            embed_mod._REGISTRY.get("b6_leak_a")
        assert exc_a.value.code == "invalid_argument"
    finally:
        semantic.unregister_embedder("b6_leak_a")

    # Reverse direction: register via laceleaf.search.semantic, unregister via laceleaf_tools -> no lingering reference.
    backend_b: _Backend | None = _Backend()
    ref_b = weakref.ref(backend_b)
    semantic.register_embedder("b6_leak_b", backend_b, version="1")
    try:
        laceleaf_tools.unregister_embedder("b6_leak_b")
        backend_b = None
        gc.collect()
        assert ref_b() is None
        with pytest.raises(LaceleafError) as exc_b:
            semantic.config("b6_leak_b")
        assert exc_b.value.code == "invalid_argument"
    finally:
        semantic.unregister_embedder("b6_leak_b")


def test_bundled_tools_preserve_public_inspect_signatures() -> None:
    embed_sig = inspect.signature(laceleaf_tools.embed)
    assert list(embed_sig.parameters) == ["unit", "field", "engine", "model", "dim", "dims", "api_base", "batch"]
    assert embed_sig.parameters["field"].default == "text"
    assert embed_sig.parameters["engine"].default is None
    assert embed_sig.parameters["model"].default is None
    assert embed_sig.parameters["dim"].default is None
    assert embed_sig.parameters["dims"].default is None
    assert embed_sig.parameters["api_base"].default is None
    assert embed_sig.parameters["batch"].default == 64

    ocr_sig = inspect.signature(laceleaf_tools.ocr_pages)
    assert list(ocr_sig.parameters) == [
        "page",
        "engine",
        "lang",
        "dpi",
        "min_chars",
        "force",
        "cpu_threads",
        "images",
        "auto_rotate",
    ]
    assert ocr_sig.parameters["engine"].default == "rapidocr"
    assert ocr_sig.parameters["dpi"].default == 200
    assert ocr_sig.parameters["cpu_threads"].default is None
    assert ocr_sig.parameters["images"].default is False
    assert ocr_sig.parameters["auto_rotate"].default is False

    asr_sig = inspect.signature(laceleaf_tools.transcribe_audio)
    assert list(asr_sig.parameters) == ["file", "engine", "model", "language", "hotwords", "cpu_threads"]
    assert asr_sig.parameters["engine"].default == "faster-whisper"
    assert asr_sig.parameters["hotwords"].default is None

    ext_sig = inspect.signature(laceleaf_tools.extract)
    assert list(ext_sig.parameters) == [
        "schema",
        "multi",
        "key",
        "source",
        "engine",
        "model",
        "api_base",
        "api_key",
        "instruction",
        "input_mode",
        "dpi",
        "retries",
        "max_tokens",
        "include_text",
        "input",
        "reasoning",
        "confidence",
        "grounded",
    ]
    assert ext_sig.parameters["multi"].default is False
    assert ext_sig.parameters["key"].default is None
    assert ext_sig.parameters["engine"].default == "litellm"
    assert ext_sig.parameters["input"].default == "unit"
    assert ext_sig.parameters["dpi"].default == 150
    assert ext_sig.parameters["retries"].default == 1
    assert ext_sig.parameters["max_tokens"].default is None
    assert ext_sig.parameters["include_text"].default is True
    assert ext_sig.parameters["reasoning"].default is False
    assert ext_sig.parameters["confidence"].default is False
    assert ext_sig.parameters["grounded"].default is True

    # ToolFunction metadata (.fn and .__name__) is preserved across all wrapped bundled tools.
    assert callable(laceleaf_tools.embed.fn) and laceleaf_tools.embed.__name__ == "embed"
    assert callable(laceleaf_tools.ocr_pages.fn) and laceleaf_tools.ocr_pages.__name__ == "ocr_pages"
    assert callable(laceleaf_tools.transcribe_audio.fn) and laceleaf_tools.transcribe_audio.__name__ == "transcribe_audio"


def test_laceleaf_tools_import_succeeds_without_litellm() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys\n"
        "class _BlockLitellm:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'litellm' or fullname.startswith('litellm.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'litellm'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockLitellm())\n"
        "import laceleaf, laceleaf.search.semantic, laceleaf_tools\n"
        "import laceleaf_tools.pdfs.ocr, laceleaf_tools.media.audio, laceleaf_tools.extraction.extract, laceleaf_tools.vectors.embed\n"
        "assert 'litellm' not in sys.modules\n"
        "cfg = laceleaf_tools.embed(dim=8)\n"
        "emb = laceleaf_tools.Embedder('hash', dim=8)\n"
        "assert len(emb('hello world')) == 8\n"
        "assert 'litellm' not in sys.modules\n"
    )
    env = {**os.environ, "PYTHONPATH": str(src_root)}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# B6c — Single media extension / MIME source of truth
# ---------------------------------------------------------------------------


def test_media_extension_single_source_of_truth_zero_drift() -> None:
    assert blobs.IMAGE_SUFFIXES is media.IMAGE_SUFFIXES
    assert blobs.MEDIA_SUFFIXES is media.MEDIA_SUFFIXES
    assert documents.KINDS == media.DOCUMENT_SUFFIXES
    assert set(documents.KINDS) == (media.PDF_SUFFIXES | media.IMAGE_SUFFIXES | media.MEDIA_SUFFIXES)

    # Every image, audio, video, and PDF suffix has a canonical MIME and preferred extension with zero drift.
    for ext in media.PDF_SUFFIXES | media.IMAGE_SUFFIXES | media.MEDIA_SUFFIXES:
        assert ext in media._EXT_TO_MIME, f"missing MIME mapping for {ext}"
        mime = media._EXT_TO_MIME[ext]
        assert mime in media._PREFERRED_EXT, f"missing preferred extension for {mime}"
        pref = media._PREFERRED_EXT[mime]
        assert pref in media._EXT_TO_MIME and media._EXT_TO_MIME[pref] == mime

    # MediaProbe.suffix uses _PREFERRED_EXT for extensionless files, preserves matching aliases, rewrites mismatches.
    assert media.MediaProbe("image", "image/tiff").suffix("scan.tif") == ".tif"
    assert media.MediaProbe("image", "image/tiff").suffix("scan") == ".tiff"
    assert media.MediaProbe("image", "image/jpeg").suffix("photo.jpeg") == ".jpeg"
    assert media.MediaProbe("image", "image/png").suffix("disguised.pdf") == ".png"
    assert media.MediaProbe("audio", "audio/opus").suffix("voice") == ".opus"
    assert media.MediaProbe("video", "video/x-matroska").suffix("clip") == ".mkv"


def test_media_inspect_file_and_new_document_agree_across_all_suffixes(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    # Empty files with any supported media or image suffix are classified by kind with an empty-file error.
    for ext in sorted(media.IMAGE_SUFFIXES):
        p = tmp_path / f"empty{ext}"
        p.write_bytes(b"")
        probe = media.inspect_file(p, p.name)
        assert probe.kind == "image" and probe.error == "the file is empty"

    for ext in sorted(media.AUDIO_SUFFIXES):
        p = tmp_path / f"empty{ext}"
        p.write_bytes(b"")
        probe = media.inspect_file(p, p.name)
        assert probe.kind == "audio" and probe.error == "the file is empty"

    for ext in sorted(media.VIDEO_SUFFIXES):
        p = tmp_path / f"empty{ext}"
        p.write_bytes(b"")
        probe = media.inspect_file(p, p.name)
        assert probe.kind == "video" and probe.error == "the file is empty"

    # new_document supports all IMAGE_SUFFIXES (e.g. .webp, .tiff), not just .png/.jpg/.jpeg.
    webp_path = tmp_path / "img.webp"
    tiff_path = tmp_path / "img.tiff"
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(webp_path, format="WEBP")
    Image.new("RGB", (4, 4), color=(40, 50, 60)).save(tiff_path, format="TIFF")

    b.add_table("items", [{"id": 1}], key="id")

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def emit_images(row: laceleaf.Row) -> list[dict[str, Any]]:
        return [
            {"key": "w", "doc": row.new_document(webp_path.read_bytes(), name="out.webp")},
            {"key": "t", "doc": row.new_document(tiff_path.read_bytes(), name="out.tiff")},
        ]

    res = b.run(emit_images, over="items", into="made_imgs", strict=True)
    assert res.summary.with_results == 1
    assert sorted(Path(r[0]).name for r in b.sql('SELECT file FROM "made_imgs.doc"').fetchall()) == [
        "out.tiff",
        "out.webp",
    ]
