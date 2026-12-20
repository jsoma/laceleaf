"""Offline / air-gapped execution policy, context propagation, and plugin-extensible local model staging."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import importlib
import importlib.metadata
import ipaddress
import json
import os
import re
import urllib.parse
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import LaceleafError

ENV_OFFLINE = "LACELEAF_OFFLINE"
ENV_MODELS_DIR = "LACELEAF_MODELS_DIR"

type ModelsDirInput = str | Path | None
type ModelsDirConfig = Path

_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_MODEL_NAME_RE: re.Pattern[str] = re.compile(r"^[a-z][a-z0-9_]*$")

_OFFLINE_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar("laceleaf_offline", default=False)
_MODELS_DIR_CTX: contextvars.ContextVar[ModelsDirConfig | None] = contextvars.ContextVar(
    "laceleaf_models_dir", default=None,
)


@dataclass(frozen=True, slots=True)
class _ModelBundleSpec:
    name: str
    prefetch_fn: Callable[[Path, str | None], None]
    default_variant: str | None = None


_MODEL_REGISTRY: dict[str, _ModelBundleSpec] = {}


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _validate_model_name(name: object) -> str:
    if not isinstance(name, str) or not _MODEL_NAME_RE.match(name):
        raise LaceleafError("invalid_argument", f"model name must match ^[a-z][a-z0-9_]*$, not {name!r}")
    return name


def _validate_variant(variant: object) -> str:
    if not isinstance(variant, str) or not variant.strip():
        raise LaceleafError("invalid_argument", f"model variant must be a non-empty string, not {variant!r}")
    cleaned = variant.strip()
    if cleaned != variant or "\\" in cleaned or ":" in cleaned:
        raise LaceleafError("invalid_argument", f"invalid model variant {variant!r}")
    rel = Path(cleaned)
    if rel.is_absolute() or not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise LaceleafError("invalid_argument", f"model variant escapes bundle root: {variant!r}")
    return cleaned


def _safe_subpath(base: Path, variant: str) -> Path:
    base_resolved = base.resolve()
    candidate = (base_resolved / variant).resolve()
    if not candidate.is_relative_to(base_resolved) or candidate == base_resolved:
        raise LaceleafError("invalid_argument", f"model variant escapes bundle root: {variant!r}")
    return candidate


def env_offline() -> bool:
    """Whether `LACELEAF_OFFLINE` enables offline mode for the process."""
    return _truthy_env(ENV_OFFLINE)


def is_offline() -> bool:
    """Whether the current execution context or process environment is in offline mode."""
    return _OFFLINE_CTX.get() or env_offline()


def validate_offline_flag(offline: bool | None) -> bool:
    """Resolve `offline=None` from `LACELEAF_OFFLINE`, rejecting non-boolean explicit values."""
    if offline is None:
        return env_offline()
    if type(offline) is not bool:
        raise LaceleafError("invalid_argument", f"offline must be a boolean or None, not {offline!r}")
    return offline


def validate_models_dir(models_dir: ModelsDirInput) -> ModelsDirConfig | None:
    """Validate an explicit `models_dir=` argument (shared root directory path or None)."""
    if models_dir is None:
        return None
    if not isinstance(models_dir, (str, Path)) or not str(models_dir).strip():
        raise LaceleafError("invalid_argument", f"models_dir must be a directory path or None, not {models_dir!r}")
    return Path(models_dir).expanduser().resolve()


@contextlib.contextmanager
def offline_scope(
    enabled: bool = True,
    *,
    models_dir: ModelsDirInput = None,
) -> Iterator[None]:
    """Run a block under an explicit offline/models_dir policy (propagated into worker threads via copy_context)."""
    resolved_dir = validate_models_dir(models_dir)
    tok_off = _OFFLINE_CTX.set(bool(enabled) or _OFFLINE_CTX.get())
    tok_models = _MODELS_DIR_CTX.set(resolved_dir) if resolved_dir is not None else None
    try:
        yield
    finally:
        if tok_models is not None:
            _MODELS_DIR_CTX.reset(tok_models)
        _OFFLINE_CTX.reset(tok_off)


def _set_litellm_offline_env() -> None:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    os.environ.setdefault("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    os.environ.setdefault("LITELLM_TELEMETRY_DISABLED", "true")
    os.environ.setdefault("DO_NOT_TRACK", "1")


def prepare_offline_import_env() -> None:
    """Set non-blocking no-telemetry/local-map env flags before importing LiteLLM or Hugging Face Hub in offline mode."""
    if not is_offline():
        return
    _set_litellm_offline_env()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def is_loopback_url(url: str | None) -> bool:
    """Return True when `url` is an http(s) URL targeting localhost or a loopback IP address."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_loopback_ollama_target(raw: str | None) -> bool:
    if raw is None or not raw.strip():
        return True
    val = raw.strip()
    return is_loopback_url(val) if "://" in val else is_loopback_url(f"http://{val}")


def _is_local_ollama(model: str | None, api_base: str | None) -> bool:
    norm_model = (model or "").strip().lower()
    if not norm_model.startswith(("ollama/", "ollama_chat/")):
        return False
    if api_base is not None:
        return is_loopback_url(api_base)
    env_ollama = os.environ.get("OLLAMA_API_BASE", "").strip() or os.environ.get("OLLAMA_HOST", "").strip() or None
    return _is_loopback_ollama_target(env_ollama)


def prepare_litellm_env(model: str | None = None, api_base: str | None = None) -> None:
    """Prevent import-time GitHub fetches and telemetry in LiteLLM when offline or targeting a local server."""
    if is_offline() or is_loopback_url(api_base) or _is_local_ollama(model, api_base):
        _set_litellm_offline_env()


def check_litellm_offline(model: str | None, api_base: str | None = None, *, op: str = "litellm") -> None:
    """Block remote LiteLLM calls in offline mode while allowing local loopback endpoints."""
    prepare_litellm_env(model, api_base)
    if not is_offline():
        return
    if is_loopback_url(api_base) or _is_local_ollama(model, api_base):
        return
    raise LaceleafError("offline", f"{op} is disabled in offline mode (model={model!r})")


def check_remote_url_offline(url: str, *, op: str = "remote access") -> None:
    """Reject non-file:// remote URLs when offline mode is active."""
    if not is_offline():
        return
    if not url.startswith("file://"):
        raise LaceleafError("offline", f"{op} to {url!r} is disabled in offline mode")


def models_root() -> Path | None:
    """Return the active shared models root from explicit `models_dir=` or `LACELEAF_MODELS_DIR`."""
    ctx_dir = _MODELS_DIR_CTX.get()
    if ctx_dir is not None:
        return ctx_dir
    raw = os.environ.get(ENV_MODELS_DIR, "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def model_dir(name: str, variant: str | None = None) -> Path | None:
    """Resolve a staged local directory for model `name` (and optional `variant`), or None if absent.

    Checks the active shared models root (`models_dir=` argument, else `LACELEAF_MODELS_DIR`):
    - When `variant` is given: `<root>/<name>/<variant>` if that directory exists, else `<root>/<name>` if it exists.
    - When `variant` is `None`: `<root>/<name>` if that directory exists.
    Returns `None` if no shared models root is active or no matching directory exists.
    """
    model_name = _validate_model_name(name)
    model_variant = _validate_variant(variant) if variant is not None else None

    root = models_root()
    if root is None:
        return None
    base = root / model_name
    if model_variant is not None:
        sub = _safe_subpath(base, model_variant)
        if sub.is_dir():
            return sub
    return base.resolve() if base.is_dir() else None


def register_model(
    name: str,
    prefetch_fn: Callable[[Path, str | None], None],
    *,
    default_variant: str | None = None,
) -> None:
    """Register a local model bundle so `laceleaf models prefetch` can stage and manifest it."""
    model_name = _validate_model_name(name)
    if not callable(prefetch_fn):
        raise LaceleafError("invalid_argument", f"prefetch_fn for model {model_name!r} must be callable")
    variant = _validate_variant(default_variant) if default_variant is not None else None
    _MODEL_REGISTRY[model_name] = _ModelBundleSpec(
        name=model_name,
        prefetch_fn=prefetch_fn,
        default_variant=variant,
    )


def unregister_model(name: str) -> None:
    """Remove a previously registered model bundle by name."""
    _MODEL_REGISTRY.pop(_validate_model_name(name), None)


def _discover_registered_models() -> None:
    """Load `laceleaf_tools` (when installed) and `laceleaf.models` entry points to populate the model registry."""
    try:
        importlib.import_module("laceleaf_tools")
    except ModuleNotFoundError as exc:
        if exc.name != "laceleaf_tools":
            raise
    for ep in importlib.metadata.entry_points(group="laceleaf.models"):
        loaded = ep.load()
        if callable(loaded):
            loaded()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest_json(manifest_path: Path) -> Mapping[str, Any]:
    try:
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LaceleafError("corrupt_manifest", f"invalid JSON in model manifest at {manifest_path}: {exc}") from None
    if not isinstance(parsed, Mapping):
        raise LaceleafError("corrupt_manifest", f"invalid model manifest at {manifest_path}")
    return parsed


def _parse_prefetch_specs(
    root: Path,
    specs: Sequence[str] | None,
) -> list[tuple[_ModelBundleSpec, str | None, str]]:
    if not specs:
        if not _MODEL_REGISTRY:
            raise LaceleafError("invalid_argument", "no models are registered to prefetch")
        resolved: list[tuple[_ModelBundleSpec, str | None, str]] = []
        for name in sorted(_MODEL_REGISTRY):
            entry = _MODEL_REGISTRY[name]
            variant = entry.default_variant
            if variant is not None:
                _safe_subpath(root / entry.name, variant)
            label = f"{entry.name}:{variant}" if variant is not None else entry.name
            resolved.append((entry, variant, label))
        return resolved

    parsed: list[tuple[_ModelBundleSpec, str | None, str]] = []
    available = ", ".join(sorted(_MODEL_REGISTRY)) or "(none)"
    for raw in specs:
        if not isinstance(raw, str) or not raw.strip():
            raise LaceleafError("invalid_argument", f"model spec must be a non-empty string, not {raw!r}")
        cleaned = raw.strip()
        raw_name, sep, raw_variant = cleaned.partition(":")
        name = _validate_model_name(raw_name)
        found = _MODEL_REGISTRY.get(name)
        if found is None:
            raise LaceleafError("invalid_argument", f"unknown model {name!r}; registered models: {available}")
        variant = _validate_variant(raw_variant) if sep else found.default_variant
        if variant is not None:
            _safe_subpath(root / found.name, variant)
        label = f"{found.name}:{variant}" if variant is not None else found.name
        parsed.append((found, variant, label))
    return parsed


def _hash_staged_dir(root: Path, model_root: Path) -> dict[str, dict[str, Any]]:
    if not model_root.is_dir():
        return {}
    files: dict[str, dict[str, Any]] = {}
    for target in sorted(model_root.rglob("*")):
        if not target.is_file():
            continue
        resolved = target.resolve()
        if not resolved.is_relative_to(root):
            raise LaceleafError("corrupt_manifest", f"staged model file escapes root: {target}")
        rel = target.relative_to(root).as_posix()
        files[rel] = {"sha256": _sha256_file(resolved), "bytes": resolved.stat().st_size}
    return files


def prefetch_models(
    dest: str | Path,
    specs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Download/stage registered local weights into `dest` and write a SHA-256 `manifest.json`."""
    if is_offline():
        raise LaceleafError("offline", "prefetch_models() requires online access; run it on a connected machine first")
    _discover_registered_models()
    root = Path(dest).expanduser().resolve()
    plan = _parse_prefetch_specs(root, specs)

    manifest_files: dict[str, dict[str, Any]] = {}
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        existing = _read_manifest_json(manifest_path)
        raw_files = existing.get("files")
        if raw_files is not None and not isinstance(raw_files, Mapping):
            raise LaceleafError("corrupt_manifest", f"invalid 'files' map in model manifest at {manifest_path}")
        if isinstance(raw_files, Mapping):
            manifest_files.update(raw_files)

    root.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []
    for entry, variant, label in plan:
        model_root = root / entry.name
        model_root.mkdir(parents=True, exist_ok=True)
        entry.prefetch_fn(model_root, variant)
        hashed = _hash_staged_dir(root, model_root)
        if not hashed:
            raise LaceleafError("corrupt_blob", f"prefetch for {label!r} produced no files in {model_root}")
        manifest_files.update(hashed)
        staged.append(label)

    payload = {"schema_version": 1, "files": dict(sorted(manifest_files.items()))}
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"dest": str(root), "staged": staged, "files": len(manifest_files), "manifest": str(manifest_path)}


def _verify_manifest_entry(root: Path, rel: object, meta: object) -> tuple[str | None, str | None]:
    if not isinstance(rel, str) or not rel or not isinstance(meta, Mapping):
        raise LaceleafError("corrupt_manifest", f"invalid manifest entry {rel!r}")
    rel_path = Path(rel)
    if rel_path.is_absolute() or not rel_path.parts or any(part in ("", ".", "..") for part in rel_path.parts):
        raise LaceleafError("corrupt_manifest", f"manifest path escapes root: {rel!r}")
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root):
        raise LaceleafError("corrupt_manifest", f"manifest path escapes root: {rel!r}")
    if not target.is_file():
        return rel, None
    expected = meta.get("sha256")
    if not isinstance(expected, str) or _sha256_file(target) != expected:
        return None, rel
    return None, None


def verify_models_dir(dest: str | Path) -> dict[str, Any]:
    """Verify every file recorded in `dest/manifest.json` exists and matches its SHA-256 digest."""
    root = Path(dest).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise LaceleafError("not_found", f"no model manifest at {manifest_path}")
    payload = _read_manifest_json(manifest_path)
    files = payload.get("files")
    if not isinstance(files, Mapping) or not files:
        raise LaceleafError("corrupt_manifest", f"empty or invalid model manifest at {manifest_path}")
    missing: list[str] = []
    mismatched: list[str] = []
    checked = 0
    for rel, meta in files.items():
        miss, bad = _verify_manifest_entry(root, rel, meta)
        if miss is not None:
            missing.append(miss)
        elif bad is not None:
            mismatched.append(bad)
        else:
            checked += 1
    if missing or mismatched:
        parts = ([f"missing={missing}"] if missing else []) + ([f"sha256_mismatch={mismatched}"] if mismatched else [])
        raise LaceleafError("corrupt_blob", f"model bundle verification failed for {root}: {', '.join(parts)}")
    return {"dest": str(root), "verified": checked}
