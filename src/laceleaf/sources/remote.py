"""Publish a bucket to a remote prefix, and pull a read-only copy of it.

A published prefix holds:
    files/<sha256><suffix>              originals, Parquet parts, and the read database, named by content
    manifests/<edition id>.json         static manifest + version/attachments/files/read (+ citation_locations/retained)
    manifests/source-<sha256>-v<n>.json {"manifest": <edition id>}: edition published from a local revision
    latest                              {"version": n, "manifest": <edition id>}, written last
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast
from urllib.parse import quote, unquote, urlsplit

import duckdb
import filelock
import pyarrow as pa
import pyarrow.parquet as pq

from .. import duck
from ..core import bind as core_bind
from ..core.engine import Core, duckdb_ref, duckdb_schema, export_static_manifest, relation_duckdb_parts
from ..errors import LaceleafError, import_optional
from ..media import blobs
from ..schema import lit, q
from ..storage.catalog import RelationDescriptor, Revision
from ..storage.refs import FILE_SUFFIX_SQL
from ..storage.sqlite import SQLiteCatalog, _check_snapshot_name, _descriptor
from ..storage.status_sql import STATUS_TYPES, not_removed_sql, stage_published_layer

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..units import Citation

READ_FORMAT = 4   # bump when the read database, part sanitization, manifest sanitization, or static web exports change, so republishing rebuilds them
REMOTE_META_NAME = "_laceleaf_remote_meta"
_CACHE_DIRS = ("data", "blobs", "manifests", "files")
_CACHE_ALLOWED = frozenset(
    (*_CACHE_DIRS, "catalog.sqlite3", "catalog.sqlite3-wal", "catalog.sqlite3-shm", "pins", "reader.lock", "blobs.lock", "pull.lock")
)
_COPIES: dict[tuple[str, str], Copy] = {}

_CONTENT_TYPES: dict[str, str] = {
    ".parquet": "application/vnd.apache.parquet",
    ".duckdb": "application/octet-stream",
    ".json": "application/json",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".avif": "image/avif",
}

_STATUS_PRIVATE_COLUMNS: frozenset[str] = frozenset({
    "message",
    "settings",
    "model",
    "cost",
    "tokens_in",
    "tokens_out",
})

_SLIM_STATUS_COLUMNS: tuple[str, ...] = (
    "unit_ref",
    "state",
    "made_by",
    "fn",
    "recipe_sig",
    "run_sig",
    "using_sig",
    "results_sig",
    "ran_at",
    "file",
    "page",
)

_WEB_CITATIONS_SCHEMA = pa.schema([
    ("cite", pa.string()),
    ("status", pa.string()),
    ("grounding", pa.string()),
    ("quote", pa.string()),
    ("label", pa.string()),
    ("file", pa.string()),
    ("page", pa.int64()),
    ("blob", pa.string()),
    ("time_start", pa.float64()),
    ("time_end", pa.float64()),
    ("highlights_json", pa.string()),
    ("surface_json", pa.string()),
    ("to_dict_json", pa.string()),
])


def _s3_content_type(key: str) -> str:
    if key == "latest":
        return "application/json"
    return _CONTENT_TYPES.get(Path(key).suffix.lower(), "application/octet-stream")


def _s3_cache_control(key: str) -> str:
    if key == "latest" or key.startswith("manifests/source-"):
        return "no-cache"
    return "public, max-age=31536000, immutable"


class Remote(Protocol):
    def keys(self) -> set[str]: ...
    def put(self, key: str, data: Path | bytes) -> None: ...
    def get(self, key: str, dest: Path) -> None: ...
    def read(self, key: str) -> bytes | None: ...


class FileRemote:
    """A directory: for tests and shared mounts. Each file lands under its final name in one rename."""

    def __init__(self, root: Path) -> None: self.root = root
    def keys(self) -> set[str]: return {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}
    def put(self, key: str, data: Path | bytes) -> None: _write_atomic(self.root / key, data)
    def get(self, key: str, dest: Path) -> None: shutil.copyfile(self.root / key, dest)

    def read(self, key: str) -> bytes | None:
        try:
            return (self.root / key).read_bytes()
        except FileNotFoundError:
            return None


class S3Remote:
    """An S3 prefix, through boto3. Credentials and endpoint come from standard AWS environment variables."""

    def __init__(self, bucket: str, prefix: str, endpoint_url: str | None) -> None:
        boto3 = import_optional("boto3", "s3:// needs boto3. Install it with python -m pip install 'laceleaf[s3]'.")
        for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            if not os.environ.get(var):
                raise LaceleafError("missing_credentials", f"s3:// needs {var} set in the environment")
        self.bucket, self.prefix = bucket, prefix
        self.client = boto3.client("s3", endpoint_url=endpoint_url)

    def _key(self, key: str) -> str: return f"{self.prefix}/{key}" if self.prefix else key

    def keys(self) -> set[str]:
        found: set[str] = set()
        start = self._key("")
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=start):
            found.update(str(o["Key"])[len(start):] for o in page.get("Contents", ()))
        return found

    def put(self, key: str, data: Path | bytes) -> None:
        content_type = _s3_content_type(key)
        cache_control = _s3_cache_control(key)
        if isinstance(data, bytes):
            self.client.put_object(
                Bucket=self.bucket,
                Key=self._key(key),
                Body=data,
                ContentType=content_type,
                CacheControl=cache_control,
            )
        else:
            self.client.upload_file(
                str(data),
                self.bucket,
                self._key(key),
                ExtraArgs={"ContentType": content_type, "CacheControl": cache_control},
            )

    def get(self, key: str, dest: Path) -> None: self.client.download_file(self.bucket, self._key(key), str(dest))

    def read(self, key: str) -> bytes | None:
        try:
            return cast(bytes, self.client.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read())
        except self.client.exceptions.NoSuchKey:
            return None


class HttpRemote:
    """A published edition served over plain HTTP(S), such as GitHub Pages. Read-only: there is no listing or upload."""

    def __init__(self, base: str) -> None: self.base = base.rstrip("/") + "/"

    def _fetch(self, key: str, sink: Any) -> bool:
        import http.client
        import urllib.error
        import urllib.request

        url = self.base + quote(key)
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                sink(resp)
            return True
        except urllib.error.HTTPError as e:
            e.close()
            if e.code in (403, 404):
                return False
            raise LaceleafError("unreachable", f"{url} answered HTTP {e.code}") from e
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            raise LaceleafError("unreachable", f"cannot fetch {url}: {e}") from e

    def keys(self) -> set[str]: raise LaceleafError("read_only", f"{self.base} is served over HTTP and cannot be published to")
    def put(self, key: str, data: Path | bytes) -> None: self.keys()

    def get(self, key: str, dest: Path) -> None:
        def save(resp: Any) -> None:
            with open(dest, "wb") as out:
                shutil.copyfileobj(resp, out)
        if not self._fetch(key, save):
            raise LaceleafError("unreachable", f"{self.base}{key} is missing from the published edition")

    def read(self, key: str) -> bytes | None:
        got: list[bytes] = []
        return got[0] if self._fetch(key, lambda resp: got.append(resp.read())) else None


def is_url(path: object) -> bool: return isinstance(path, str) and path.startswith(("file://", "s3://", "https://", "http://"))


def _is_local_attachment_url(url: Any) -> bool:
    """True when an attachment URL points to a local filesystem path (`file://` or bare path)."""
    if not isinstance(url, str):
        return True
    s = url.strip()
    if not s:
        return True
    return urlsplit(s).scheme.lower() in ("file", "")


def _filter_published_attachments(raw: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(alias): dict(info)
        for alias, info in raw.items()
        if isinstance(info, Mapping) and not _is_local_attachment_url(info.get("url"))
    }


def _sanitize_published_relations(relations: Mapping[str, Any], attachment_registry_name: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, entry in relations.items():
        if name in (attachment_registry_name, REMOTE_META_NAME) and isinstance(entry, Mapping):
            meta = entry.get("meta")
            if isinstance(meta, Mapping) and isinstance(meta.get("attachments"), Mapping):
                new_meta = {**meta, "attachments": _filter_published_attachments(meta["attachments"])}
                out[name] = {**entry, "meta": new_meta}
                continue
        out[name] = entry
    return out


def _endpoint(url: str, endpoint_url: str | None) -> str | None:
    return (endpoint_url or os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")) if url.startswith("s3://") else None


def connect(url: str, endpoint_url: str | None = None) -> Remote:
    from .. import offline as offline_mod

    offline_mod.check_remote_url_offline(url, op="remote connect")
    parts = urlsplit(url)
    if parts.scheme == "file" and parts.path:
        return FileRemote(Path(unquote(parts.path)))
    if parts.scheme == "s3" and parts.netloc:
        return S3Remote(parts.netloc, parts.path.strip("/"), _endpoint(url, endpoint_url))
    if parts.scheme in ("https", "http") and parts.netloc:
        if parts.query or parts.fragment:
            raise LaceleafError("invalid_argument", f"a published edition URL has no ?query or #fragment, not {url!r}")
        return HttpRemote(url)
    raise LaceleafError("invalid_argument", f"a remote is s3://bucket/prefix, https://host/path or file:///path, not {url!r}")


def _validate_manifest(m: Any) -> bool:
    return isinstance(m, dict) and m.get("format") == 2 and type(m.get("version")) is int and isinstance(m.get("relations"), dict)


def _blob_names_from_rev(con: duckdb.DuckDBPyConnection, rev: Revision) -> list[str]:
    scans = [
        f"SELECT blob FROM {duckdb_ref(n, d)} WHERE blob IS NOT NULL"
        for n, d in sorted(rev.relations.items())
        if d.policy == "files" and any(c == "blob" for c, _ in d.schema)
    ]
    return sorted({str(b) for b, in con.execute(" UNION ".join(scans)).fetchall() if b}) if scans else []


def _pulled_blob_names(
    con: duckdb.DuckDBPyConnection, data: Path, descs: Mapping[str, RelationDescriptor], *, only_text: bool
) -> list[str]:
    scans: list[str] = []
    for name, d in sorted(descs.items()):
        cols = {c for c, _ in d.schema}
        if d.policy != "files" or not d.parts or "blob" not in cols:
            continue
        raw = f"read_parquet([{', '.join(lit(data / p) for p in d.parts)}], union_by_name = true)"
        if len(d.parts) == 1 or not d.keys:
            f_sql = f"(SELECT * FROM {raw} WHERE NOT _laceleaf_deleted)"
        else:
            k = ", ".join(q(c) for c in d.keys)
            f_sql = f"(SELECT * FROM (SELECT * FROM {raw} QUALIFY row_number() OVER (PARTITION BY {k} ORDER BY _laceleaf_seq DESC) = 1) WHERE NOT _laceleaf_deleted)"
        if not only_text:
            scans.append(f"SELECT blob FROM {f_sql} WHERE blob IS NOT NULL")
        elif "kind" in cols:
            scans.append(f"SELECT blob FROM {f_sql} WHERE blob IS NOT NULL AND kind = 'text'")
        elif name.startswith("_files__"):
            probe = descs.get(f"_probe__{name[len('_files__'):]}")
            if probe is not None and probe.parts and any(c == "kind" for c, _ in probe.schema):
                praw = f"read_parquet([{', '.join(lit(data / p) for p in probe.parts)}], union_by_name = true)"
                p_sql = (f"(SELECT * FROM {praw} QUALIFY _laceleaf_seq = max(_laceleaf_seq) OVER (PARTITION BY input_unit_ref))"
                         if len(probe.parts) > 1 else praw)
                scans.append(
                    f"SELECT f.blob FROM {f_sql} AS f JOIN {p_sql} AS p "
                    f"ON p.input_unit_ref IN (f.sha256, f.sha256 || ':' || {FILE_SUFFIX_SQL}) "
                    f"WHERE NOT p._laceleaf_deleted AND f.blob IS NOT NULL AND p.kind = 'text'"
                )
    return sorted({str(b) for b, in con.execute(" UNION ".join(scans)).fetchall() if b}) if scans else []


def _validate_view_cites(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection,
    name: str,
    tbl: str,
    cites: list[str],
    tmap: dict[str, str],
) -> None:
    from ..citations import SYNTHETIC_UNIT_PREFIX, _lookup_unit
    from . import attach as _attach

    for col in cites:
        val_sql = f"SELECT unnest({q(col)}) AS v FROM {tbl}" if tmap[col] == "VARCHAR[]" else f"SELECT {q(col)} AS v FROM {tbl}"
        bad = con.execute(
            f"SELECT DISTINCT v FROM ({val_sql}) t WHERE v IS NOT NULL "
            f"AND v NOT IN (SELECT cite FROM main._laceleaf_citations)"
        ).fetchall()
        for (val,) in bad:
            s = str(val)
            if s.startswith(SYNTHETIC_UNIT_PREFIX) and "#" not in s and _lookup_unit(con, rev, s[len(SYNTHETIC_UNIT_PREFIX):]) is not None:
                continue
            if s.startswith(_attach.PREFIX) and _attach.is_valid_attached_cite(core, con, rev, s):
                continue
            raise LaceleafError(
                "citation_mismatch",
                f"view {name!r} declared cite column {col!r} contains non-citation value {s!r}",
            )


def _sanitize_parquet_part(src: Path, dest: Path, null_columns: frozenset[str]) -> Path:
    """Return a copy of `src` with any column in `null_columns` nulled out, or `src` if none are present."""
    schema = pq.read_schema(src)
    targets = [name for name in schema.names if name in null_columns]
    if not targets:
        return src
    tbl = pq.read_table(src)
    for col in targets:
        idx = tbl.schema.get_field_index(col)
        field = tbl.schema.field(idx)
        tbl = tbl.set_column(idx, field.with_nullable(True), pa.nulls(tbl.num_rows, type=field.type))
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, dest)
    return dest


def _layer_status_name(rev: Revision, layer_name: str, layer_desc: RelationDescriptor) -> str | None:
    """Return `<layer>_status` when it is an internal status view owned by `layer_name`."""
    status_name = f"{layer_name}_status"
    status_desc = rev.relations.get(status_name)
    if status_desc is None or status_desc.policy != "view" or not status_desc.meta.get("internal"):
        return None
    if status_desc.meta.get("status_for") == layer_name:
        return status_name
    stage = layer_desc.meta.get("stage")
    if stage is not None and status_desc.meta.get("stage") == stage:
        return status_name
    return None


_SLIM_STATUS_JOIN_STATES: tuple[str, ...] = ("done", "nothing_found", "failed")


def _slim_status_query_sql(
    rev: Revision,
    con: duckdb.DuckDBPyConnection,
    layer_name: str,
    src_ref: str,
) -> str:
    avail_cols = {str(c) for c, *_ in con.execute(f"DESCRIBE {src_ref}").fetchall()}
    missing = [c for c in _SLIM_STATUS_COLUMNS if c not in avail_cols]
    backing_ref: str | None = None
    backing_cols: set[str] = set()
    if missing:
        made = stage_published_layer(rev.relations, layer_name)
        backing_desc = rev.relations.get(f"_status__{made}") if made is not None else None
        if backing_desc is not None:
            backing_ref = duckdb_ref(f"_status__{made}", backing_desc)
            backing_cols = {str(c) for c, *_ in con.execute(f"DESCRIBE {backing_ref}").fetchall()}
    exprs: list[str] = []
    for col in _SLIM_STATUS_COLUMNS:
        if col in avail_cols:
            exprs.append(f"_s.{q(col)}")
        elif backing_ref is not None and col in backing_cols:
            exprs.append(f"_r.{q(col)}")
        else:
            exprs.append(f"NULL::{STATUS_TYPES[col]} AS {q(col)}")
    select_sql = ", ".join(exprs)
    if backing_ref is not None:
        states_sql = ", ".join(lit(s) for s in _SLIM_STATUS_JOIN_STATES)
        return (
            f"SELECT {select_sql} FROM {src_ref} AS _s "
            f"LEFT JOIN {backing_ref} AS _r "
            f"ON _r.input_unit_ref = _s.unit_ref "
            f"AND _s.state IN ({states_sql}) "
            f"AND {not_removed_sql('_r')}"
        )
    return f"SELECT {select_sql} FROM {src_ref} AS _s"


def _export_table_parquet(
    con: duckdb.DuckDBPyConnection, tbl: str, out_path: Path, files: dict[str, Path | bytes],
) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY {tbl} TO {lit(out_path)} (FORMAT PARQUET)")
    key = f"files/{blobs.sha256_file(out_path)}.parquet"
    files[key] = out_path
    return key


def _citation_blob(cite_obj: Citation, published_files: Mapping[str, Path | bytes]) -> str | None:
    surface = cite_obj._surface()
    if surface is not None and surface._path is not None:
        candidate = f"files/{Path(surface._path).name}"
        if candidate in published_files:
            return candidate
    for node in cite_obj.chain():
        if node._path is not None:
            candidate = f"files/{Path(node._path).name}"
            if candidate in published_files:
                return candidate
    return None


def _build_web_citations(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection,
    cited_refs: list[str],
    published_files: dict[str, Path | bytes],
    out_path: Path,
) -> str | None:
    """Resolve all `cited_refs` via `citations.read_many` + `to_dict(highlights=True)` into one flat Parquet file."""
    if not cited_refs:
        return None
    from .. import citations

    ordered_refs = sorted(set(cited_refs))
    resolved = citations.read_many(
        core,
        ordered_refs,
        ignore_errors=True,
        allow_attached_views=True,
        rev=rev,
        con=con,
    )
    cols: dict[str, list[Any]] = {field.name: [] for field in _WEB_CITATIONS_SCHEMA}
    for ref in ordered_refs:
        cite_obj = resolved.get(ref)
        if cite_obj is None:
            minimal = {"ref": ref, "status": "unreachable", "blob": None}
            cols["cite"].append(ref)
            cols["status"].append("unreachable")
            cols["grounding"].append(None)
            cols["quote"].append(None)
            cols["label"].append(None)
            cols["file"].append(None)
            cols["page"].append(None)
            cols["blob"].append(None)
            cols["time_start"].append(None)
            cols["time_end"].append(None)
            cols["highlights_json"].append("[]")
            cols["surface_json"].append(None)
            cols["to_dict_json"].append(json.dumps(minimal, sort_keys=True))
            continue
        data = cite_obj.to_dict(highlights=True)
        blob = _citation_blob(cite_obj, published_files)
        surface = data.get("surface")
        surface_out = {**surface, "blob": blob} if isinstance(surface, dict) else None
        payload = {**data, "blob": blob, "surface": surface_out}
        tr = data.get("time_range")
        t0 = float(tr["t0"]) if isinstance(tr, dict) and tr.get("t0") is not None else None
        t1 = float(tr["t1"]) if isinstance(tr, dict) and tr.get("t1") is not None else None
        page_val = data.get("page")
        cols["cite"].append(ref)
        cols["status"].append(data.get("status"))
        cols["grounding"].append(data.get("grounding"))
        cols["quote"].append(data.get("quote"))
        cols["label"].append(data.get("label"))
        cols["file"].append(data.get("file"))
        cols["page"].append(int(page_val) if isinstance(page_val, int) and not isinstance(page_val, bool) else None)
        cols["blob"].append(blob)
        cols["time_start"].append(t0)
        cols["time_end"].append(t1)
        cols["highlights_json"].append(json.dumps(data.get("highlights") or [], sort_keys=True))
        cols["surface_json"].append(json.dumps(surface_out, sort_keys=True) if surface_out is not None else None)
        cols["to_dict_json"].append(json.dumps(payload, sort_keys=True))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols, schema=_WEB_CITATIONS_SCHEMA), out_path)
    key = f"files/{blobs.sha256_file(out_path)}.parquet"
    published_files[key] = out_path
    return key


def _declared_cite_columns(desc: RelationDescriptor) -> list[str]:
    if desc.cite_columns:
        return list(desc.cite_columns)
    if desc.policy == "view" and isinstance(desc.meta.get("cite_columns"), list):
        return [str(c) for c in desc.meta["cite_columns"]]
    return []


def _export_public_relations(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection,
    public: Mapping[str, str],
    web_dir: Path,
    files: dict[str, Path | bytes],
) -> tuple[dict[str, Any], dict[str, str], set[str], list[str]]:
    relations: dict[str, Any] = {}
    web_relations: dict[str, str] = {}
    stored_names: set[str] = set()
    cite_branches: list[str] = []
    for idx, name in enumerate(sorted(public)):
        desc = rev.relations[name]
        proj, local = relation_duckdb_parts(name, desc)
        schema = duckdb_schema(proj)
        tbl = f"_laceleaf_read.{q(schema)}.{q(local)}"
        con.execute(f"CREATE SCHEMA IF NOT EXISTS _laceleaf_read.{q(schema)}")
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM {duckdb_ref(name, desc)}")
        stored = f"{schema}.{local}"
        stored_names.add(stored)
        cites = _declared_cite_columns(desc)
        if cites:
            tmap = {str(c): str(t).upper() for c, t, *_ in con.execute(f"DESCRIBE {tbl}").fetchall()}
            for col in cites:
                if col not in tmap or tmap[col] not in ("VARCHAR", "VARCHAR[]"):
                    raise LaceleafError(
                        "invalid_argument",
                        f"relation {name!r} declared cite_columns entry {col!r} is missing or not VARCHAR/VARCHAR[]",
                    )
            if desc.policy == "view":
                _validate_view_cites(core, rev, con, name, tbl, cites, tmap)
            for col in cites:
                cite_branches.append(
                    f"SELECT unnest({q(col)}) AS cite FROM {tbl}"
                    if tmap[col] == "VARCHAR[]"
                    else f"SELECT {q(col)} AS cite FROM {tbl}"
                )
        relations[name] = {"stored": stored, "cite_columns": cites}
        web_relations[name] = _export_table_parquet(con, tbl, web_dir / f"rel-{idx}.parquet", files)
    return relations, web_relations, stored_names, cite_branches


def _export_status_relations(
    rev: Revision,
    con: duckdb.DuckDBPyConnection,
    public: Mapping[str, str],
    stored_names: set[str],
    web_dir: Path,
    files: dict[str, Path | bytes],
) -> tuple[dict[str, Any], dict[str, str]]:
    status_relations: dict[str, Any] = {}
    web_status: dict[str, str] = {}
    status_idx = 0
    for name in sorted(public):
        if public[name] != "layer":
            continue
        status_name = _layer_status_name(rev, name, rev.relations[name])
        if status_name is None:
            continue
        status_desc = rev.relations[status_name]
        proj, local = relation_duckdb_parts(status_name, status_desc)
        schema = duckdb_schema(proj)
        stored = f"{schema}.{local}"
        if stored in stored_names:
            continue
        src_ref = duckdb_ref(status_name, status_desc)
        tbl = f"_laceleaf_read.{q(schema)}.{q(local)}"
        con.execute(f"CREATE SCHEMA IF NOT EXISTS _laceleaf_read.{q(schema)}")
        con.execute(f"CREATE TABLE {tbl} AS {_slim_status_query_sql(rev, con, name, src_ref)}")
        stored_names.add(stored)
        status_relations[status_name] = {"stored": stored, "layer": name}
        web_status[status_name] = _export_table_parquet(con, tbl, web_dir / f"status-{status_idx}.parquet", files)
        status_idx += 1
    return status_relations, web_status


def _read_database(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection,
    dest: Path,
    web_dir: Path,
    files: dict[str, Path | bytes],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, str], list[str]]:
    """Write public relations and slim layer status tables to `dest`, plus flat browser Parquet files."""
    public = core.public_names(rev=rev)
    con.execute(f"ATTACH {lit(dest)} AS _laceleaf_read")
    try:
        relations, web_relations, stored_names, cite_branches = _export_public_relations(
            core, rev, con, public, web_dir, files,
        )
        status_relations, web_status = _export_status_relations(
            rev, con, public, stored_names, web_dir, files,
        )
        cited_refs = (
            [
                str(r)
                for (r,) in con.execute(
                    f"SELECT DISTINCT cite FROM ({' UNION ALL '.join(cite_branches)}) WHERE cite IS NOT NULL ORDER BY cite"
                ).fetchall()
            ]
            if cite_branches
            else []
        )
    finally:
        con.execute("DETACH _laceleaf_read")
    return relations, status_relations, web_relations, web_status, cited_refs


def _build_edition_files(
    core: Core,
    rev: Revision,
    base: dict[str, Any],
    tmp: str,
    index: str,
    *,
    retain: bool,
) -> tuple[str, dict[str, Path | bytes]]:
    from . import attach

    con = core_bind.bind_connection(core, rev, extra_allowed_dirs=(tmp,))
    try:
        data = core.data_dir
        tmp_root = Path(tmp)
        files: dict[str, Path | bytes] = {
            f"files/{Path(b).name}": Path(blobs.ensure(str(core.root / "blobs" / b)))
            for b in _blob_names_from_rev(con, rev)
        }
        files_parts = {
            p
            for n, d in rev.relations.items()
            if (d.policy == "files" or n.startswith("_files__"))
            and not (n.startswith("_file_meta__") or d.meta.get("file_meta_for"))
            for p in d.parts
        }
        status_parts = {
            p
            for n, d in rev.relations.items()
            if n.startswith("_status__") or (d.policy == "keyed" and d.meta.get("status_for"))
            for p in d.parts
        }
        all_parts = sorted({
            p
            for n, d in rev.relations.items()
            if not (n.startswith("_file_meta__") or d.meta.get("file_meta_for"))
            for p in d.parts
        })
        sanitized_dir = tmp_root / "sanitized"
        remote_names: dict[str, str] = {}
        for idx, p in enumerate(all_parts):
            src_path = data / p
            null_cols: set[str] = set()
            if p in files_parts:
                null_cols.add("source_path")
            if p in status_parts:
                null_cols.update(_STATUS_PRIVATE_COLUMNS)
            if null_cols:
                src_path = _sanitize_parquet_part(src_path, sanitized_dir / f"part-{idx}.parquet", frozenset(null_cols))
            remote_name = f"{blobs.sha256_file(src_path)}.parquet"
            remote_names[p] = remote_name
            files[f"files/{remote_name}"] = src_path
        db = tmp_root / "read.duckdb"
        web_dir = tmp_root / "web"
        read_relations, status_relations, web_relations, web_status, cited_refs = _read_database(
            core, rev, con, db, web_dir, files,
        )
        read = {
            "relations": read_relations,
            "status_relations": status_relations,
            "file": f"{blobs.sha256_file(db)}.duckdb",
        }
        files[f"files/{read['file']}"] = db
        extra: dict[str, Any] = {}
        if retain:
            locators, kept = attach.retained(core, rev, con, read_db=db, read_relations=read["relations"])
            files.update({f"files/{n}": p for n, p in kept.items()})
            extra = {"citation_locations": locators, "retained": sorted(kept)}
        web_citations = _build_web_citations(core, rev, con, cited_refs, files, web_dir / "citations.parquet")
        web = {
            "relations": web_relations,
            "status_relations": web_status,
            "citations": web_citations,
        }
    finally:
        con.close()
    body = json.dumps({**base, "files": remote_names, "read": read, "web": web, **extra}, sort_keys=True).encode()
    digest = hashlib.sha256(body).hexdigest()
    files[f"manifests/{digest}.json"] = body
    files[index] = json.dumps({"manifest": digest}).encode()
    return digest, files


def publish(bucket: Bucket, url: str, endpoint_url: str | None = None, retain: bool = False) -> dict[str, Any]:
    """Upload the bucket as it stands: files, read DB, manifest, then `latest`. Existing objects are skipped."""
    from . import attach

    start = time.monotonic()
    core = bucket.core if hasattr(bucket, "core") else cast(Core, bucket)
    target = connect(url, endpoint_url)
    have = target.keys()
    with tempfile.TemporaryDirectory() as tmp, core._read_rev() as rev:
        version = rev.revision
        exported = export_static_manifest(rev)
        pub_attachments = _filter_published_attachments(attach.attachments(core, rev))
        base = {
            **exported,
            "relations": _sanitize_published_relations(exported["relations"], attach.ATTACHMENTS_REGISTRY_NAME),
            "version": version,
            "attachments": pub_attachments,
        }
        source = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
        index = f"manifests/source-{source}-v{READ_FORMAT}{'-retain' * retain}.json"
        known = json.loads(target.read(index) or b"{}").get("manifest") if index in have else None
        files: dict[str, Path | bytes] = {}
        if known and f"manifests/{known}.json" in have:
            digest = str(known)
        else:
            digest, files = _build_edition_files(core, rev, base, tmp, index, retain=retain)
        latest = json.dumps({"version": version, "manifest": digest}).encode()
        if target.read("latest") != latest:
            have.discard("latest")
        files["latest"] = latest
        sent = size = 0
        for key, value in files.items():
            if key in have:
                continue
            target.put(key, value)
            sent += 1
            size += len(value) if isinstance(value, bytes) else value.stat().st_size
    summary: dict[str, Any] = {"revision": version, "edition": digest, "sent": sent, "skipped": len(files) - sent,
                               "bytes": size, "seconds": round(time.monotonic() - start, 3)}
    if retain:
        summary["retained"] = len(json.loads(target.read(f"manifests/{digest}.json") or b"{}").get("retained", ()))
    return summary


@dataclass
class Copy:
    """A pulled version in a local cache, and where to fetch the originals it has not got yet."""

    url: str
    source: Remote
    root: Path
    revision: int
    manifest_id: str   # sha256 of the published manifest: the snapshot name this copy opens
    summary: dict[str, Any] = field(default_factory=dict)
    fallbacks: Callable[[], list[tuple[str, Remote, set[str]]]] | None = None

    def fetch_blob(self, name: str, dest: Path) -> int:
        from .. import offline as offline_mod

        name = Path(name).name
        tried: list[str] = []
        places = [(self.url, self.source)] + [
            (url, src) for url, src, kept in (self.fallbacks() if self.fallbacks else ()) if name in kept
        ]
        for url, src in places:
            offline_mod.check_remote_url_offline(url, op=f"lazy blob fetch ({name})")
            try:
                return _fetch(src, url, name, dest)
            except Exception as e:
                if isinstance(e, LaceleafError) and e.code in ("corrupt_blob", "offline"):
                    raise
                tried.append(f"{url}: {e}")
        raise LaceleafError("unreachable", f"files/{name} is unavailable ({'; '.join(tried)})")


def copy_for(core: Core) -> Copy | None:
    return _COPIES.get((str(core.root.resolve()), core._snapshot or ""))


def served_from(path: Path) -> str | None:
    try:
        return (path.parent / f".{path.name}.from").read_text(encoding="utf-8")
    except OSError:
        return None


def _fetch(source: Remote, url: str, name: str, dest: Path) -> int:
    name = Path(name).name  # Published files share a flat namespace with parts and read databases.
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        source.get(f"files/{name}", tmp)
        if blobs.sha256_file(tmp) != name.partition(".")[0]:
            raise LaceleafError("corrupt_blob", f"files/{name} from {url} does not match the sha256 in its name; it was not kept")
        size = tmp.stat().st_size
        (dest.parent / f".{dest.name}.from").write_text(url, encoding="utf-8")
        os.replace(tmp, dest)
        return size
    finally:
        tmp.unlink(missing_ok=True)


def cache_root() -> Path:
    base = os.environ.get("LACELEAF_REMOTE_CACHE") or Path.home() / ".cache" / "laceleaf" / "remote"
    return Path(base)


def cache_dir(url: str, endpoint_url: str | None) -> Path:
    return cache_root() / hashlib.sha256(f"{url.rstrip('/')}|{_endpoint(url, endpoint_url) or ''}".encode()).hexdigest()[:16]


def _latest_edition(source: Remote, url: str) -> str:
    raw = source.read("latest")
    if raw is None:
        raise LaceleafError("bucket_not_found", f"nothing has been published to {url}")
    return str(json.loads(raw)["manifest"])


def pull(url: str, cache: str | Path | None, originals: str, endpoint_url: str | None, edition: str | None = None) -> Copy:
    """Bring the latest published edition (or `edition`) into the local cache and snapshot it in `SQLiteCatalog`."""
    if originals not in ("lazy", "all"):
        raise LaceleafError("invalid_argument", f"originals is 'lazy' or 'all', not {originals!r}")
    start, source = time.monotonic(), connect(url, endpoint_url)
    root = (Path(cache) if cache is not None else cache_dir(url, endpoint_url)).resolve()
    _refuse_foreign(root)
    for sub in _CACHE_DIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    with filelock.FileLock(root / "pull.lock"):
        _claim(root, url, endpoint_url)
        name = _check_snapshot_name(_latest_edition(source, url) if edition is None else edition)
        catalog = SQLiteCatalog(root)
        has_snap = any(s.name == name for s in catalog.list_snapshots())
        manifest_path = root / "manifests" / f"{name}.json"
        fetched: list[Path] = []
        size = 0
        try:
            if has_snap and manifest_path.exists():
                manifest = cast(dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8")))
            else:
                manifest, manifest_bytes = _fetch_manifest(source, url, name)
                size += manifest_bytes
                fetched.append(manifest_path)
                size += _fetch_parts(source, url, root, manifest, fetched)
            descs = {
                k: _descriptor({fk: fv for fk, fv in v.items() if fk != "kind"})
                for k, v in manifest["relations"].items()
            }
            with duck.connect() as con:
                for blob in _pulled_blob_names(con, root / "data", descs, only_text=(originals != "all")):
                    dest = root / "blobs" / blob
                    if not dest.exists():
                        size += _fetch(source, url, blob, dest)
                        fetched.append(dest)
            if not has_snap:
                _write_atomic(manifest_path, json.dumps(manifest))
                _save_snapshot(catalog, name, manifest, descs)
        except BaseException:
            for path in fetched:
                path.unlink(missing_ok=True)
            raise
    copy_ = Copy(url, source, root, int(manifest["version"]), name)
    _COPIES[(str(root), name)] = copy_
    blobs.REMOTES[str(root / "blobs")] = copy_.fetch_blob
    copy_.summary = {"revision": copy_.revision, "edition": name, "fetched": len(fetched),
                     "bytes": size, "seconds": round(time.monotonic() - start, 3)}
    return copy_


def read_database(url: str, endpoint_url: str | None, edition: str | None) -> tuple[str, dict[str, Any], Path]:
    return _edition_files(url, endpoint_url, edition, read=True)


def edition_manifest(url: str, endpoint_url: str | None, edition: str) -> dict[str, Any]:
    return _edition_files(url, endpoint_url, edition, read=False)[1]


def _edition_files(url: str, endpoint_url: str | None, edition: str | None, *, read: bool) -> tuple[str, dict[str, Any], Path]:
    root = cache_dir(url, endpoint_url).resolve()
    _refuse_foreign(root)
    root.mkdir(parents=True, exist_ok=True)
    source: Remote | None = None
    with filelock.FileLock(root / "pull.lock"):
        _claim(root, url, endpoint_url)
        if edition is None:
            edition = _latest_edition(source := connect(url, endpoint_url), url)
        saved = root / "manifests" / f"{_check_snapshot_name(edition)}.json"
        if saved.exists():
            manifest: dict[str, Any] = json.loads(saved.read_text(encoding="utf-8"))
        else:
            manifest = dict(_fetch_manifest(source := source or connect(url, endpoint_url), url, edition)[0])
            _write_atomic(saved, json.dumps(manifest))
        db = root / "files" / manifest["read"]["file"]
        if read and not db.exists():
            _fetch(source or connect(url, endpoint_url), url, db.name, db)
    return edition, manifest, db


def _refuse_foreign(root: Path) -> None:
    if not root.is_dir() or (root / "remote.json").exists():
        return
    for entry in root.iterdir():
        if entry.name == "pull.lock" or (entry.name in _CACHE_ALLOWED and entry.is_dir() and not any(entry.iterdir())):
            continue
        raise LaceleafError("invalid_argument",
                         f"{root} is not an empty directory or a remote cache (it holds {entry.name!r}); pass a different cache=")


def _claim(root: Path, url: str, endpoint_url: str | None) -> None:
    owner = {"url": url.rstrip("/"), "endpoint": _endpoint(url, endpoint_url)}
    file = root / "remote.json"
    try:
        found = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _refuse_foreign(root)
        file.write_text(json.dumps(owner), encoding="utf-8")
        return
    if found != owner:
        where = found.get("url") if isinstance(found, dict) else found
        raise LaceleafError("invalid_argument", f"the cache {root} belongs to {where}; pass a different cache=")


def _fetch_manifest(source: Remote, url: str, name: str) -> tuple[dict[str, Any], int]:
    body = source.read(f"manifests/{name}.json")
    if body is None:
        raise LaceleafError("unknown_name", f"no edition {name} has been published to {url}")
    if hashlib.sha256(body).hexdigest() != name:
        raise LaceleafError("corrupt_blob", f"manifests/{name}.json at {url} does not match its sha256")
    manifest = json.loads(body)
    if not _validate_manifest(manifest):
        raise LaceleafError("internal_error", f"manifests/{name}.json at {url} is not a valid laceleaf manifest")
    return cast(dict[str, Any], manifest), len(body)


def _fetch_parts(source: Remote, url: str, root: Path, manifest: Mapping[str, Any], fetched: list[Path]) -> int:
    names: dict[str, str] = dict(manifest.get("files") or {})
    wanted = [(root / "data" / part, names[part]) for raw in manifest["relations"].values() for part in raw.get("parts", ())]
    size = 0
    for dest, remote_name in sorted(set(wanted)):
        if not dest.exists():
            size += _fetch(source, url, remote_name, dest)
            fetched.append(dest)
    return size


def _write_atomic(path: Path, data: Path | bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        if isinstance(data, str):
            tmp.write_text(data, encoding="utf-8")
        elif isinstance(data, bytes):
            tmp.write_bytes(data)
        else:
            shutil.copyfile(data, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _save_snapshot(catalog: SQLiteCatalog, name: str, manifest: Mapping[str, Any], descs: Mapping[str, RelationDescriptor]) -> None:
    meta: dict[str, Any] = {"internal": True, "version": int(manifest["version"]), "attachments": manifest.get("attachments") or {}}
    for key in ("citation_locations", "retained"):
        if key in manifest:
            meta[key] = manifest[key]
    with catalog.write() as tx:
        for old in list(tx.relations):
            tx.drop_relation(old)
        for desc in descs.values():
            tx.set_relation(desc)
        tx.set_relation(RelationDescriptor(name=REMOTE_META_NAME, schema=(), policy="keyed", parts=(), keys=(), meta=meta))
        tx.snapshot(name)
