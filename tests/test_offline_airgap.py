"""Offline / air-gapped execution tests, plugin-extensible model bundles, and bwrap --unshare-net proof."""
from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import shutil
import struct
import subprocess
import sys
import wave
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import laceleaf
import laceleaf.offline as offline_mod
import laceleaf_tools.media.audio as audio_mod
import laceleaf_tools.vectors.e5 as e5_mod
from laceleaf.media import blobs
from laceleaf.sources import remote

ocr_mod = importlib.import_module("laceleaf_tools.pdfs.ocr")


def _write_e5_files(folder: Path, data: Callable[[str], bytes]) -> None:
    for name in e5_mod._FILES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data(name))


def _make_wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> Path:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack("<" + "h" * n, *([0] * n)))
    return path


def _minimal_pdf(text: str = "Airgap verification document 2026") -> bytes:
    stream = f"BT /F1 18 Tf 72 700 Td ({text}) Tj ET".encode("ascii")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def test_offline_bucket_blocks_duckdb_network_and_allows_local_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "local.csv"
    csv_path.write_text("id,name\n1,Alice\n2,Bob\n", encoding="utf-8")
    symlink_csv = tmp_path / "link.csv"
    symlink_csv.symlink_to(csv_path)

    with laceleaf.open(tmp_path / "b", create=True, offline=True) as b:
        assert b.offline is True
        rel = b.add_table("people", csv_path, key="id")
        assert len(rel.rows()) == 2
        assert b.sql("SELECT name FROM people ORDER BY id").fetchall() == [("Alice",), ("Bob",)]

        # Relative paths and symlinks resolve consistently for allowed_paths and read_csv().
        monkeypatch.chdir(tmp_path)
        rel_sym = b.add_table("people_sym", Path("link.csv"), key="id")
        assert len(rel_sym.rows()) == 2

        # Transcoded CSV (encoding=) writes a temp UTF-8 file that offline DuckDB can still read.
        latin_csv = tmp_path / "latin.csv"
        latin_csv.write_bytes("id,name\n1,René\n".encode("cp1252"))
        rel_enc = b.add_table("people_enc", latin_csv, key="id", encoding="cp1252")
        assert [(r["id"], r["name"]) for r in rel_enc.rows()] == [(1, "René")]

        with pytest.raises(laceleaf.LaceleafError) as exc_sql:
            b.sql("SELECT * FROM read_parquet('https://example.invalid/data.parquet')").fetchall()
        assert exc_sql.value.code == "invalid_sql"
        assert "disabled by configuration" in str(exc_sql.value)

        with pytest.raises(laceleaf.LaceleafError):
            b.save_view("bad_view", "SELECT * FROM read_parquet('https://example.invalid/data.parquet')")


def test_offline_blocks_s3_open_publish_attach_and_lazy_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc_open:
        laceleaf.open("s3://example-bucket/prefix", offline=True)
    assert exc_open.value.code == "offline"

    with laceleaf.open(tmp_path / "b", create=True, offline=True) as b:
        b.add_table("t", [{"id": 1, "x": "ok"}], key="id")
        with pytest.raises(laceleaf.LaceleafError) as exc_pub:
            b.publish("s3://example-bucket/prefix")
        assert exc_pub.value.code == "offline"

        with pytest.raises(laceleaf.LaceleafError) as exc_att:
            b.attach("ext", "s3://example-bucket/prefix")
        assert exc_att.value.code == "offline"

        # Local file:// publish and attach still work offline.
        local_pub = tmp_path / "published"
        b.publish(local_pub.as_uri())

    with laceleaf.open(local_pub.as_uri(), cache=tmp_path / "cache", offline=True) as pulled:
        assert pulled.offline is True
        assert [(r["id"], r["x"]) for r in pulled["t"].rows()] == [(1, "ok")]

    # Simulate a process-global REMOTES entry backed by s3:// and verify offline blocks lazy blob fetch.
    blobs_dir = tmp_path / "lazy" / "blobs"
    blobs_dir.mkdir(parents=True)
    fake_copy = remote.Copy("s3://example-bucket/prefix", SimpleNamespace(), tmp_path / "lazy", 1, "abc")
    monkeypatch.setitem(blobs.REMOTES, str(blobs_dir), fake_copy.fetch_blob)
    with offline_mod.offline_scope(True), pytest.raises(laceleaf.LaceleafError) as exc_blob:
        blobs.ensure(str(blobs_dir / ("a" * 64 + ".pdf")))
    assert exc_blob.value.code == "offline"


def test_offline_litellm_refusal_and_automatic_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LACELEAF_OFFLINE", "1")
    monkeypatch.delenv("LITELLM_OFFLINE_MODE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    with pytest.raises(laceleaf.LaceleafError) as exc_remote:
        offline_mod.check_litellm_offline("openai/gpt-4.1-mini", None, op="extract")
    assert exc_remote.value.code == "offline"

    # Loopback endpoints (default local Ollama, 127.0.0.1, localhost, ::1) are allowed automatically while offline.
    offline_mod.check_litellm_offline("ollama/llama3.2", None, op="extract")
    offline_mod.check_litellm_offline("openai/local-model", "http://127.0.0.1:8000/v1", op="extract")
    offline_mod.check_litellm_offline("openai/local-model", "http://localhost:8000/v1", op="extract")
    offline_mod.check_litellm_offline("openai/local-model", "http://[::1]:8000/v1", op="extract")

    # Only non-blocking telemetry/local-map flags are set globally (never permanent offline poisons).
    assert "LITELLM_OFFLINE_MODE" not in os.environ
    assert "HF_HUB_OFFLINE" not in os.environ
    assert os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP") == "true"
    assert os.environ.get("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS") == "true"
    assert os.environ.get("LITELLM_TELEMETRY_DISABLED") == "true"
    assert os.environ.get("DO_NOT_TRACK") == "1"

    # Remote OLLAMA_API_BASE / OLLAMA_HOST / api_base are still blocked while offline.
    monkeypatch.setenv("OLLAMA_API_BASE", "https://ollama.example.invalid:11434")
    with pytest.raises(laceleaf.LaceleafError) as exc_ollama_base:
        offline_mod.check_litellm_offline("ollama/llama3.2", None, op="extract")
    assert exc_ollama_base.value.code == "offline"
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)

    monkeypatch.setenv("OLLAMA_HOST", "10.0.0.5:11434")
    with pytest.raises(laceleaf.LaceleafError) as exc_ollama_host:
        offline_mod.check_litellm_offline("ollama_chat/llama3.2", None, op="extract")
    assert exc_ollama_host.value.code == "offline"

    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    offline_mod.check_litellm_offline("ollama_chat/llama3.2", None, op="extract")

    with pytest.raises(laceleaf.LaceleafError) as exc_still_blocked:
        offline_mod.check_litellm_offline("openai/gpt-4.1-mini", "https://api.openai.com/v1", op="extract")
    assert exc_still_blocked.value.code == "offline"


def test_online_bucket_works_after_offline_bucket_closes_without_env_poisoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LACELEAF_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("LITELLM_OFFLINE_MODE", raising=False)
    monkeypatch.delenv("LACELEAF_MODELS_DIR", raising=False)

    with laceleaf.open(tmp_path / "b_off", create=True, offline=True) as b_off:
        b_off.add_table("t", [{"id": 1, "v": "a"}], key="id")
        assert b_off.sql("SELECT v FROM t").fetchall() == [("a",)]
        with offline_mod.offline_scope(True):
            offline_mod.prepare_offline_import_env()
            offline_mod.check_litellm_offline("ollama/llama3.2", None, op="extract")

    assert "HF_HUB_OFFLINE" not in os.environ
    assert "LITELLM_OFFLINE_MODE" not in os.environ

    # A subsequent online bucket in the same process still has full online capabilities.
    external_csv = tmp_path / "outside.csv"
    external_csv.write_text("id,name\n1,Online\n", encoding="utf-8")
    downloaded_dir = tmp_path / "hf_downloaded"
    downloaded_dir.mkdir()
    _write_e5_files(downloaded_dir, lambda _name: b"weights")
    hub_calls: list[str] = []

    class StubHub:
        def snapshot_download(self, repo: str, **kwargs: Any) -> str:
            if kwargs.get("local_files_only"):
                raise FileNotFoundError("not cached")
            hub_calls.append(repo)
            return str(downloaded_dir)

    monkeypatch.setattr(e5_mod, "_hub", lambda: StubHub())
    with laceleaf.open(tmp_path / "b_on", create=True, offline=False) as b_on:
        assert b_on.offline is False
        offline_mod.check_litellm_offline("openai/gpt-4.1-mini", None, op="extract")
        assert e5_mod.model_dir() == downloaded_dir
        assert hub_calls == [e5_mod.E5_REPO]
        # DuckDB connection is not locked down for the online bucket.
        assert b_on.sql(f"SELECT name FROM read_csv('{external_csv.as_posix()}')").fetchall() == [("Online",)]


def test_pooled_unlocked_duckdb_conn_never_reused_in_offline_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb

    from laceleaf.core import pool as pool_mod

    monkeypatch.delenv("LACELEAF_OFFLINE", raising=False)
    external_csv = tmp_path / "ext.csv"
    external_csv.write_text("id,val\n1,ext\n", encoding="utf-8")

    with laceleaf.open(tmp_path / "b", create=True, offline=False) as b:
        b.add_table("t", [{"id": 1, "x": "local"}], key="id")
        with b.catalog.read() as rev:
            # 1. Populate `_idle_binds` with an unlocked (offline=False) connection.
            con_on, release_on = pool_mod.checkout_bound(b.core, rev)
            assert release_on is not None
            assert con_on.execute(f"SELECT val FROM read_csv('{external_csv.as_posix()}')").fetchall() == [("ext",)]
            release_on(con_on)
            assert any(not entry.offline for entry in b.core._idle_binds)

            # 2. Entering offline mode MUST NOT hand out the pooled unlocked connection on checkout_bound or checkout_read_cursor.
            with offline_mod.offline_scope(True):
                with pool_mod.checkout_read_cursor(b.core, rev) as cur_off:
                    assert cur_off.execute("SELECT x FROM t").fetchall() == [("local",)]
                    with pytest.raises(duckdb.Error, match="disabled by configuration"):
                        cur_off.execute("SELECT * FROM read_parquet('https://example.invalid/data.parquet')").fetchall()
                    with pytest.raises(duckdb.Error, match="disabled by configuration"):
                        cur_off.execute(f"SELECT val FROM read_csv('{external_csv.as_posix()}')").fetchall()

                con_off, release_off = pool_mod.checkout_bound(b.core, rev)
                assert release_off is not None
                try:
                    with pytest.raises(duckdb.Error, match="disabled by configuration"):
                        con_off.execute(f"SELECT val FROM read_csv('{external_csv.as_posix()}')").fetchall()
                finally:
                    release_off(con_off)
                assert any(entry.offline for entry in b.core._idle_binds)

            # 3. Also verify a published online `shared_warm` connection is never borrowed when offline=True is active.
            con_warm, release_warm = pool_mod.checkout_bound(b.core, rev)
            assert release_warm is not None
            try:
                pool_mod.publish_warm_bind(b.core, con_warm, set())
                with (
                    offline_mod.offline_scope(True),
                    pool_mod.checkout_read_cursor(b.core, rev) as cur_off2,
                    pytest.raises(duckdb.Error, match="disabled by configuration"),
                ):
                    cur_off2.execute(f"SELECT val FROM read_csv('{external_csv.as_posix()}')").fetchall()
            finally:
                release_warm(con_warm)

            # 4. Exiting offline mode must not hand out the locked offline connection to online queries.
            with pool_mod.checkout_read_cursor(b.core, rev) as cur_on:
                assert cur_on.execute(f"SELECT val FROM read_csv('{external_csv.as_posix()}')").fetchall() == [("ext",)]


def test_offline_propagates_to_parallel_worker_threads(tmp_path: Path) -> None:
    seen: list[bool] = []

    @laceleaf.tool(columns={"is_offline": bool})
    def check_ctx(row: laceleaf.Row) -> dict[str, Any]:
        flag = laceleaf.is_offline()
        seen.append(flag)
        return {"is_offline": flag}

    with laceleaf.open(tmp_path / "b", create=True, offline=True) as b:
        b.add_table("items", [{"id": i} for i in range(4)], key="id")
        res = b.run(check_ctx, over="items", into="checked", parallel=2, strict=True)
        assert [r["is_offline"] for r in res.rows()] == [True, True, True, True]
    assert seen == [True, True, True, True]


def test_e5_offline_fails_closed_when_uncached_and_loads_from_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LACELEAF_MODELS_DIR", raising=False)
    monkeypatch.setattr(e5_mod, "cached_dir", lambda: None)

    with offline_mod.offline_scope(True), pytest.raises(laceleaf.LaceleafError) as exc:
        e5_mod.model_dir()
    assert exc.value.code == "offline"
    assert "laceleaf models prefetch" in str(exc.value)
    assert "LACELEAF_MODELS_DIR" in str(exc.value)

    staged = tmp_path / "models" / "e5"
    staged.mkdir(parents=True)
    _write_e5_files(staged, lambda _name: b"stub")
    monkeypatch.setenv("LACELEAF_MODELS_DIR", str(tmp_path / "models"))
    with offline_mod.offline_scope(True):
        assert e5_mod.model_dir() == staged.resolve()

    # Explicit models_dir= takes precedence over LACELEAF_MODELS_DIR.
    override_root = tmp_path / "custom_models"
    override_e5 = override_root / "e5"
    override_e5.mkdir(parents=True)
    _write_e5_files(override_e5, lambda _name: b"stub-custom")
    with offline_mod.offline_scope(True, models_dir=override_root):
        assert e5_mod.model_dir() == override_e5.resolve()

    # Missing onnxruntime raises missing_dependency before touching model_dir().
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setattr(e5_mod, "_session", functools.cache(e5_mod._session.__wrapped__))
    with pytest.raises(laceleaf.LaceleafError) as exc_ort:
        e5_mod._session()
    assert exc_ort.value.code == "missing_dependency"


def test_rapidocr_local_first_params_and_per_language_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rapidocr_mod = pytest.importorskip("rapidocr")
    models_dir = tmp_path / "models" / "rapidocr"
    models_dir.mkdir(parents=True)
    monkeypatch.setenv("LACELEAF_MODELS_DIR", str(tmp_path / "models"))

    with pytest.raises(laceleaf.LaceleafError) as exc_missing:
        ocr_mod._resolve_local_rapidocr_params(rapidocr_mod, require_local=True)
    assert exc_missing.value.code == "invalid_argument"

    default_specs = ocr_mod._default_rapidocr_specs(rapidocr_mod)
    assert set(default_specs) == {"Det", "Cls", "Rec"}
    for spec in default_specs.values():
        (models_dir / Path(str(spec["model_dir"])).name).write_bytes(b"onnx")

    resolved = dict(ocr_mod._resolve_local_rapidocr_params(rapidocr_mod, require_local=True))
    assert set(resolved) == {"Det.model_path", "Cls.model_path", "Rec.model_path"}
    assert all(Path(p).parent == models_dir.resolve() for p in resolved.values())

    # Per-language Rec resolution for Arabic alongside shared Det/Cls.
    arabic_specs = ocr_mod._default_rapidocr_specs(rapidocr_mod, rec_lang="arabic")
    arabic_rec_name = Path(str(arabic_specs["Rec"]["model_dir"])).name
    assert "arabic" in arabic_rec_name.lower()
    (models_dir / arabic_rec_name).write_bytes(b"onnx-ar")
    resolved_ar = dict(ocr_mod._resolve_local_rapidocr_params(rapidocr_mod, require_local=True, rec_lang="arabic"))
    assert Path(resolved_ar["Rec.model_path"]).name == arabic_rec_name
    assert resolved_ar["Det.model_path"] == resolved["Det.model_path"]

    # Fail closed in offline mode when default specs cannot be inspected.
    monkeypatch.setattr(ocr_mod, "_default_rapidocr_specs", lambda *_a, **_kw: {})
    with pytest.raises(laceleaf.LaceleafError) as exc_uninspectable:
        ocr_mod._resolve_local_rapidocr_params(rapidocr_mod, require_local=True)
    assert exc_uninspectable.value.code == "offline"


def test_whisper_offline_requires_tokenizer_and_uses_open_av_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert audio_mod.DEFAULT_WHISPER_MODEL == "large-v3-turbo"
    monkeypatch.delenv("LACELEAF_MODELS_DIR", raising=False)

    fake_fw = SimpleNamespace(download_model=lambda model, local_files_only=False: (_ for _ in ()).throw(FileNotFoundError("miss")))
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    with offline_mod.offline_scope(True), pytest.raises(laceleaf.LaceleafError) as exc:
        audio_mod._resolve_local_whisper_model("large-v3-turbo")
    assert exc.value.code == "offline"
    assert "tokenizer.json" in str(exc.value)
    assert "LACELEAF_MODELS_DIR" in str(exc.value)

    # A sibling variant under <root>/whisper/base must not block another uncached variant with invalid_argument.
    models_root = tmp_path / "models"
    base_dir = models_root / "whisper" / "base"
    base_dir.mkdir(parents=True)
    for fname in ("model.bin", "tokenizer.json", "config.json", "vocabulary.json"):
        (base_dir / fname).write_text("{}", encoding="utf-8")
    monkeypatch.setenv("LACELEAF_MODELS_DIR", str(models_root))
    with offline_mod.offline_scope(True), pytest.raises(laceleaf.LaceleafError) as exc_other_variant:
        audio_mod._resolve_local_whisper_model("large-v3-turbo")
    assert exc_other_variant.value.code == "offline"

    # Missing tokenizer.json in staged <root>/whisper/<model> is rejected instead of falling back to HF Hub.
    incomplete = models_root / "whisper" / "large-v3-turbo"
    incomplete.mkdir(parents=True)
    (incomplete / "model.bin").write_bytes(b"bin")
    with pytest.raises(laceleaf.LaceleafError) as exc_tok:
        audio_mod._resolve_local_whisper_model("large-v3-turbo")
    assert exc_tok.value.code == "invalid_argument"
    assert "tokenizer.json" in str(exc_tok.value)

    (incomplete / "tokenizer.json").write_text("{}", encoding="utf-8")
    (incomplete / "config.json").write_text("{}", encoding="utf-8")
    (incomplete / "vocabulary.json").write_text("{}", encoding="utf-8")
    resolved_dir, local_only = audio_mod._resolve_local_whisper_model("large-v3-turbo")
    assert resolved_dir == str(incomplete.resolve())
    assert local_only is True

    # Direct path argument takes highest precedence over staged models_dir.
    direct_dir = tmp_path / "w_direct"
    direct_dir.mkdir()
    for fname in ("model.bin", "tokenizer.json", "config.json", "vocabulary.json"):
        (direct_dir / fname).write_text("{}", encoding="utf-8")
    direct_resolved, direct_local = audio_mod._resolve_local_whisper_model(str(direct_dir))
    assert direct_resolved == str(direct_dir)
    assert direct_local is True

    # Verify _faster_whisper_transcribe decodes via open_av_stream and rejects non-file strings.
    pytest.importorskip("av")
    seen_inputs: list[Any] = []

    class StubWhisper:
        def __init__(self, model: str, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def transcribe(self, audio_in: Any, **kwargs: Any) -> tuple[list[Any], None]:
            seen_inputs.append(audio_in)
            return [SimpleNamespace(start=0.0, end=0.5, text="ok")], None

    monkeypatch.setattr(audio_mod, "_whisper_model", functools.cache(audio_mod._whisper_model.__wrapped__))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=StubWhisper))
    wav = _make_wav(tmp_path / "clip.wav", seconds=0.5)
    segs = audio_mod._faster_whisper_transcribe(str(wav))
    assert segs == [{"t0": 0.0, "t1": 0.5, "text": "ok"}]
    assert len(seen_inputs) == 1
    assert not isinstance(seen_inputs[0], str)

    with pytest.raises(laceleaf.LaceleafError) as exc_url:
        audio_mod._faster_whisper_transcribe("https://example.invalid/audio.wav")
    assert exc_url.value.code == "not_found"


def test_verify_models_dir_detects_tampering_path_escape_and_corrupt_json(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    (bundle / "e5").mkdir(parents=True)
    weights = bundle / "e5" / "model_quantized.onnx"
    weights.write_bytes(b"hello-weights")
    sha = offline_mod._sha256_file(weights)
    manifest = bundle / "manifest.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "files": {"e5/model_quantized.onnx": {"sha256": sha, "bytes": 13}}}),
        encoding="utf-8",
    )

    assert offline_mod.verify_models_dir(bundle) == {"dest": str(bundle.resolve()), "verified": 1}

    weights.write_bytes(b"tampered")
    with pytest.raises(laceleaf.LaceleafError) as exc_tamper:
        offline_mod.verify_models_dir(bundle)
    assert exc_tamper.value.code == "corrupt_blob"

    manifest.write_text(json.dumps({"schema_version": 1, "files": {"../escape.bin": {"sha256": sha}}}), encoding="utf-8")
    with pytest.raises(laceleaf.LaceleafError) as exc_escape:
        offline_mod.verify_models_dir(bundle)
    assert exc_escape.value.code == "corrupt_manifest"

    manifest.write_text(json.dumps({"schema_version": 1, "files": {}}), encoding="utf-8")
    with pytest.raises(laceleaf.LaceleafError) as exc_empty:
        offline_mod.verify_models_dir(bundle)
    assert exc_empty.value.code == "corrupt_manifest"

    manifest.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(laceleaf.LaceleafError) as exc_json:
        offline_mod.verify_models_dir(bundle)
    assert exc_json.value.code == "corrupt_manifest"


def test_bucket_models_dir_explicit_env_and_no_implicit_bucket_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LACELEAF_MODELS_DIR", raising=False)
    monkeypatch.setattr(e5_mod, "cached_dir", lambda: None)

    # 1. Explicit models_dir= on laceleaf.open() propagates into bucket.run() without env vars.
    ext_models = tmp_path / "portable_models"
    (ext_models / "e5").mkdir(parents=True)
    _write_e5_files(ext_models / "e5", lambda _name: b"stub")

    seen_dirs: list[Path] = []

    @laceleaf.tool(columns={"dir": str})
    def record_e5_dir(row: laceleaf.Row) -> dict[str, str]:
        d = e5_mod.model_dir()
        seen_dirs.append(d)
        return {"dir": str(d)}

    with laceleaf.open(tmp_path / "b1", create=True, offline=True, models_dir=ext_models) as b1:
        assert b1.models_dir == ext_models.resolve()
        b1.add_table("items", [{"id": 1}], key="id")
        b1.run(record_e5_dir, over="items", into="out", strict=True)
    assert seen_dirs == [ext_models.resolve() / "e5"]

    # 2. Implicit <bucket>/models/ is NOT auto-discovered; callers must pass models_dir= or LACELEAF_MODELS_DIR.
    b2_root = tmp_path / "b2"
    bundled = b2_root / "models"
    (bundled / "e5").mkdir(parents=True)
    _write_e5_files(bundled / "e5", lambda _name: b"stub")
    (bundled / "manifest.json").write_text('{"schema_version": 1, "files": {}}\n', encoding="utf-8")
    with laceleaf.open(b2_root, create=True, offline=True) as b2:
        assert b2.models_dir is None
        with offline_mod.offline_scope(b2.offline, models_dir=b2.models_dir):
            assert laceleaf.model_dir("e5") is None

    # 3. LACELEAF_MODELS_DIR applies when models_dir= is omitted, and explicit models_dir= beats it.
    monkeypatch.setenv("LACELEAF_MODELS_DIR", str(ext_models))
    with laceleaf.open(b2_root, offline=True) as b2_env:
        assert b2_env.models_dir is None
        with offline_mod.offline_scope(b2_env.offline, models_dir=b2_env.models_dir):
            assert laceleaf.model_dir("e5") == ext_models.resolve() / "e5"

    with laceleaf.open(b2_root, offline=True, models_dir=bundled) as b2_explicit:
        assert b2_explicit.models_dir == bundled.resolve()
        with offline_mod.offline_scope(b2_explicit.offline, models_dir=b2_explicit.models_dir):
            assert laceleaf.model_dir("e5") == bundled.resolve() / "e5"


def test_model_dir_two_step_resolution_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LACELEAF_MODELS_DIR", raising=False)

    root_env = tmp_path / "env_models"
    (root_env / "whisper" / "large-v3-turbo").mkdir(parents=True)
    (root_env / "rapidocr").mkdir(parents=True)
    (root_env / "e5").mkdir(parents=True)

    root_arg = tmp_path / "arg_models"
    (root_arg / "e5").mkdir(parents=True)

    # Dict mappings and non-path values are rejected cleanly.
    bad_mapping: Any = {"e5": root_arg / "e5"}
    for bad in (bad_mapping, "", "   ", 123):
        with pytest.raises(laceleaf.LaceleafError) as exc_bad:
            offline_mod.validate_models_dir(bad)
        assert exc_bad.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError) as exc_open_dict:
        laceleaf.open(tmp_path / "b_bad", create=True, models_dir=bad_mapping)
    assert exc_open_dict.value.code == "invalid_argument"

    # Step 1 via LACELEAF_MODELS_DIR: variant subdir wins, else <root>/<name>, else None.
    monkeypatch.setenv("LACELEAF_MODELS_DIR", str(root_env))
    assert laceleaf.model_dir("whisper", "large-v3-turbo") == (root_env / "whisper" / "large-v3-turbo").resolve()
    assert laceleaf.model_dir("whisper", "base") == (root_env / "whisper").resolve()
    assert laceleaf.model_dir("rapidocr", "arabic") == (root_env / "rapidocr").resolve()
    assert laceleaf.model_dir("e5") == (root_env / "e5").resolve()
    assert laceleaf.model_dir("missing_model") is None

    # Active models_dir= overrides LACELEAF_MODELS_DIR (accepts str or Path).
    with offline_mod.offline_scope(True, models_dir=str(root_arg)):
        assert laceleaf.model_dir("e5") == (root_arg / "e5").resolve()
        assert laceleaf.model_dir("whisper", "large-v3-turbo") is None

    # Variant path escapes and symlink escapes are rejected.
    with pytest.raises(laceleaf.LaceleafError) as exc_escape:
        laceleaf.model_dir("whisper", "../escape")
    assert exc_escape.value.code == "invalid_argument"

    outside = tmp_path / "outside"
    outside.mkdir()
    (root_env / "whisper" / "escaped_link").symlink_to(outside)
    with pytest.raises(laceleaf.LaceleafError) as exc_sym:
        laceleaf.model_dir("whisper", "escaped_link")
    assert exc_sym.value.code == "invalid_argument"


def test_plugin_model_registration_entry_point_and_prefetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LACELEAF_OFFLINE", raising=False)
    monkeypatch.delenv("LACELEAF_MODELS_DIR", raising=False)
    calls: list[tuple[Path, str | None]] = []

    def prefetch_demo(dest_dir: Path, variant: str | None) -> None:
        calls.append((dest_dir, variant))
        target = dest_dir / variant if variant else dest_dir
        target.mkdir(parents=True, exist_ok=True)
        (target / "weights.bin").write_bytes(b"demo-plugin-weights")

    class FakeEntryPoint:
        name = "demo_plugin"
        group = "laceleaf.models"

        def load(self) -> Any:
            return lambda: laceleaf.register_model("demo_plugin", prefetch_demo)

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group="": [FakeEntryPoint()] if group == "laceleaf.models" else [],
    )
    bundle = tmp_path / "bundle"
    try:
        # Upfront spec validation rejects bad specs before running any downloads.
        with pytest.raises(laceleaf.LaceleafError) as exc_bad:
            offline_mod.prefetch_models(bundle, ["demo_plugin", "no_such_model"])
        assert exc_bad.value.code == "invalid_argument"
        assert calls == []

        with pytest.raises(laceleaf.LaceleafError) as exc_esc:
            offline_mod.prefetch_models(bundle, ["demo_plugin:../escape"])
        assert exc_esc.value.code == "invalid_argument"
        assert calls == []

        summary = offline_mod.prefetch_models(bundle, ["demo_plugin"])
        assert summary["staged"] == ["demo_plugin"]
        assert summary["files"] == 1
        assert offline_mod.verify_models_dir(bundle) == {"dest": str(bundle.resolve()), "verified": 1}

        with offline_mod.offline_scope(True, models_dir=bundle.resolve()):
            resolved = laceleaf.model_dir("demo_plugin")
            assert resolved == (bundle / "demo_plugin").resolve()
            assert (resolved / "weights.bin").read_bytes() == b"demo-plugin-weights"
    finally:
        laceleaf.unregister_model("demo_plugin")


def test_prefetch_e5_when_laceleaf_models_dir_points_to_dest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LACELEAF_OFFLINE", raising=False)

    cached_src = tmp_path / "hf_cache_e5"
    cached_src.mkdir()
    _write_e5_files(cached_src, lambda name: f"weights-{name}".encode())

    dest = tmp_path / "models"
    monkeypatch.setenv("LACELEAF_MODELS_DIR", str(dest))
    cache_calls = 0

    def fake_cached_dir() -> Path:
        nonlocal cache_calls
        cache_calls += 1
        return cached_src

    monkeypatch.setattr(e5_mod, "cached_dir", fake_cached_dir)

    summary = offline_mod.prefetch_models(dest, ["e5"])
    assert summary["staged"] == ["e5"]
    assert cache_calls == 1
    assert all((dest / "e5" / name).read_bytes() == f"weights-{name}".encode() for name in e5_mod._FILES)
    assert offline_mod.verify_models_dir(dest) == {"dest": str(dest.resolve()), "verified": len(e5_mod._FILES)}

    # Already-populated dest/e5 returns early without touching cached_dir() or Hugging Face Hub.
    monkeypatch.setattr(e5_mod, "cached_dir", lambda: (_ for _ in ()).throw(AssertionError("should not check cache")))
    monkeypatch.setattr(e5_mod, "_hub", lambda: (_ for _ in ()).throw(AssertionError("should not call hub")))
    e5_mod._prefetch_e5(dest / "e5", None)


@pytest.mark.slow
def test_end_to_end_airgap_inside_bwrap_unshare_net(tmp_path: Path) -> None:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        pytest.skip("bwrap not installed")

    # Confirm bwrap --unshare-net works in this environment (unprivileged user namespaces).
    probe = subprocess.run(
        [bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-net", "--", sys.executable, "-c", "print('ok')"],
        capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"bwrap --unshare-net unavailable: {probe.stderr.strip()}")

    pdf_path = tmp_path / "memo.pdf"
    pdf_path.write_bytes(_minimal_pdf("Airgap budget audit memorandum 2026"))
    html_path = tmp_path / "page.html"
    html_path.write_text("<html><body><p>Ministry procurement notice 2026</p></body></html>", encoding="utf-8")
    has_e5 = e5_mod.cached_dir() is not None

    script = tmp_path / "airgap_run.py"
    script.write_text(
        f"""
import os, sys
from pathlib import Path
import laceleaf, laceleaf_tools

root = Path({str(tmp_path)!r})
with laceleaf.open(root / "bucket", create=True, offline=True) as b:
    b.add_files("docs", [root / "memo.pdf", root / "page.html"])
    pages = laceleaf_tools.read_pages(b, "docs", into="pages", ocr="rapidocr")
    rows = pages.rows()
    assert len(rows) == 1
    assert "Airgap budget audit" in rows[0]["text"]
    hits = b.search("pages", "memorandum")
    assert len(hits.rows()) == 1
    cite = b.read(rows[0]["cite"])
    assert cite.ref and cite.page == 1
    if {has_e5!r}:
        emb = b["pages"].run(laceleaf_tools.embed(engine="e5_small"), into="emb", strict=True)
        sim = emb.similar("budget audit")
        assert len(sim.rows()) == 1
    b.snapshot("v1")
    try:
        b.sql("SELECT * FROM read_parquet('https://example.invalid/x.parquet')").fetchall()
        raise AssertionError("HTTPS query should have failed")
    except laceleaf.LaceleafError as exc:
        assert exc.code == "invalid_sql"
print("AIRGAP_OK")
""",
        encoding="utf-8",
    )

    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src
    env["LACELEAF_OFFLINE"] = "1"
    proc = subprocess.run(
        [
            bwrap,
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--bind", str(tmp_path), str(tmp_path),
            "--unshare-net",
            "--",
            sys.executable,
            str(script),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "AIRGAP_OK" in proc.stdout
