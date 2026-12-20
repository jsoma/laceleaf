"""`e5_small`: a local multilingual-E5-small text embedder (int8 ONNX, 384 dimensions) for `embed(engine="e5_small")`.

laceleaf core registers the name (`laceleaf.search.embedders`) and imports this module on the first encode, so a process that
only ran `import laceleaf` can still search an `e5_small` layer.
The weights are `Xenova/multilingual-e5-small` at revision `E5_REVISION` (the int8 ONNX export of
`intfloat/multilingual-e5-small`, MIT, about 135 MB with the tokenizer), read from the Hugging Face cache
(`~/.cache/huggingface/hub`, `$HF_HOME/hub` or `$HF_HUB_CACHE`) and downloaded there the first time when missing.
Pass `models_dir=` to `laceleaf.open()`, or set `LACELEAF_MODELS_DIR`, to point at staged weights under `<root>/e5/`
holding `onnx/model_quantized.onnx` and `tokenizer.json`.

Encoding follows the model card: stored texts get the prefix "passage: ", search queries get "query: ", the
input is cut at 512 tokens, and the vector is the attention-masked mean of the last hidden state, scaled to unit
length.
Uses the optional 'e5' extra (`onnxruntime`, `tokenizers`, and `huggingface-hub`).
"""
from __future__ import annotations

import functools
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

import laceleaf
from laceleaf import offline as offline_mod
from laceleaf.errors import import_optional
from laceleaf.search.embedders import _coerce_text_item

E5_REPO = "Xenova/multilingual-e5-small"
E5_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
_FILES = ("onnx/model_quantized.onnx", "tokenizer.json")
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
_MAX_TOKENS = 512
_BATCH = 32
_EXTRA_HINT = "Install it with python -m pip install 'laceleaf[e5]'."


def _validate_e5_dir(path: Path, label: str) -> Path:
    if not all((path / name).is_file() for name in _FILES):
        raise laceleaf.LaceleafError("invalid_argument", f"{label} must hold {', '.join(_FILES)}")
    return path


def _e5_override_dir(*, exclude: Path | None = None) -> tuple[Path, str] | None:
    """The staged E5 directory (`models_dir=` / `LACELEAF_MODELS_DIR`), unless it is `exclude`."""
    staged = offline_mod.model_dir("e5")
    if staged is None:
        return None
    resolved = staged.resolve()
    if exclude is not None and resolved == exclude:
        return None
    return resolved, f"E5 model directory {staged}"


def model_dir() -> Path:
    """The directory holding the E5-small weights, downloading them into the Hugging Face cache when missing."""
    override = _e5_override_dir()
    if override is not None:
        return _validate_e5_dir(*override)
    cached = cached_dir()
    if cached is not None:
        return cached
    if offline_mod.is_offline():
        raise laceleaf.LaceleafError(
            "offline",
            "e5_small weights are not cached locally; run `laceleaf models prefetch <dir> e5` "
            "and pass models_dir= or set LACELEAF_MODELS_DIR",
        )
    return Path(_hub().snapshot_download(E5_REPO, revision=E5_REVISION, allow_patterns=list(_FILES)))


def cached_dir() -> Path | None:
    """The `E5_REVISION` snapshot already in the Hugging Face cache, or None when it is missing or incomplete."""
    hub = _hub()
    try:
        path = Path(hub.snapshot_download(
            E5_REPO, revision=E5_REVISION, allow_patterns=list(_FILES), local_files_only=True,
        ))
    except (FileNotFoundError, OSError):  # huggingface_hub.errors.LocalEntryNotFoundError
        return None
    return path if all((path / name).is_file() for name in _FILES) else None


def _hub() -> Any:
    offline_mod.prepare_offline_import_env()
    return import_optional("huggingface_hub", f"The 'e5_small' embedder needs huggingface-hub. {_EXTRA_HINT}")


@functools.lru_cache(maxsize=2)
def _session(folder_str: str | None = None) -> tuple[Any, Any, frozenset[str]]:
    """The tokenizer, ONNX session and session input names, loaded once per resolved model directory."""
    ort = import_optional("onnxruntime", f"The 'e5_small' embedder needs onnxruntime. {_EXTRA_HINT}")
    tokenizers = import_optional("tokenizers", f"The 'e5_small' embedder needs tokenizers. {_EXTRA_HINT}")
    folder = _validate_e5_dir(Path(folder_str), f"E5 model directory {folder_str!r}") if folder_str is not None else model_dir()
    tok = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(_MAX_TOKENS)
    pad_id = tok.token_to_id("<pad>")
    pad_id = 0 if pad_id is None else pad_id
    tok.enable_padding(pad_id=pad_id, pad_token=tok.id_to_token(pad_id))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder / _FILES[0]), opts, providers=["CPUExecutionProvider"])
    return tok, session, frozenset(i.name for i in session.get_inputs())


def _active_session() -> tuple[Any, Any, frozenset[str]]:
    """Resolve active model overrides first so `models_dir=` / `LACELEAF_MODELS_DIR` take effect."""
    override = _e5_override_dir()
    if override is not None:
        return _session(str(override[0]))
    return _session()


def encode(items: Sequence[Any], *, query: bool = False) -> list[list[float]]:
    """Mean-pooled, unit-length E5-small vectors; "query: " prefix when `query`, else "passage: "."""
    prefix = QUERY_PREFIX if query else PASSAGE_PREFIX
    texts = [prefix + (_coerce_text_item(item, "e5_small") or " ") for item in items]
    tok, session, inputs = _active_session()
    out: list[list[float]] = []
    for start in range(0, len(texts), _BATCH):
        enc = tok.encode_batch(texts[start:start + _BATCH])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = session.run(None, feed)[0]
        weights = mask[:, :, None].astype(np.float64)
        vec = (hidden.astype(np.float64) * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
        out.extend(vec.tolist())
    return out


def _prefetch_e5(dest_dir: Path, variant: str | None) -> None:
    if variant is not None:
        raise laceleaf.LaceleafError("invalid_argument", f"e5 does not accept a variant ({variant!r})")
    if all((dest_dir / name).is_file() for name in _FILES):
        return
    override = _e5_override_dir(exclude=dest_dir.resolve())
    if override is not None:
        src_dir = _validate_e5_dir(*override)
    else:
        src_dir = cached_dir() or Path(
            _hub().snapshot_download(E5_REPO, revision=E5_REVISION, allow_patterns=list(_FILES))
        )
    for name in _FILES:
        src = src_dir / name
        target = dest_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != target.resolve():
            shutil.copy2(src, target)


laceleaf.register_model("e5", _prefetch_e5)
