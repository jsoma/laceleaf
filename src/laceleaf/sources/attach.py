"""Attach another bucket's published edition under an alias, pinned by its edition id (`_laceleaf_attachments`)."""
from __future__ import annotations

import dataclasses
import re
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import duckdb

from .. import duck
from .. import offline as offline_mod
from ..citations.sql import cited_unit_ref
from ..core import bind as core_bind
from ..core.engine import (
    Core,
    duckdb_evidence_ref,
    duckdb_ref,
    duckdb_schema,
    is_internal_descriptor,
    relation_duckdb_parts,
)
from ..errors import LaceleafError
from ..media import blobs
from ..schema import lit, q
from ..storage import sqldeps
from ..storage.catalog import RelationDescriptor, Revision
from ..units import Box, Citation, TextSpan, WholeFile
from . import remote

if TYPE_CHECKING:
    from ..bucket import Bucket

PREFIX, ATTACHMENTS_REGISTRY_NAME = "edition/", "_laceleaf_attachments"
_ALIAS = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")
_RESERVED = {"main", "_laceleaf", "temp", "system", "memory", "information_schema", "pg_catalog"}

@dataclass
class State:
    pins: dict[str, tuple[str, str, str | None]] = field(default_factory=dict)
    reads: dict[str, dict[str, Any]] = field(default_factory=dict)
    status_reads: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: dict[str, tuple[str, str]] = field(default_factory=dict)
    offline_views: dict[str, tuple[str, str]] = field(default_factory=dict)
    editions: dict[str, Bucket] = field(default_factory=dict)
    root: weakref.ReferenceType[Core] | None = None
    overlays: list[tuple[str, Any, set[str]]] | None = None
    retired: list[Bucket] = field(default_factory=list)
    def close(self) -> None:
        for opened in [*self.editions.values(), *self.retired]:
            opened.close()
        self.editions.clear()
        self.retired.clear()

_STATES: weakref.WeakKeyDictionary[Core, State] = weakref.WeakKeyDictionary()
def _core(obj: Core | Bucket) -> Core:
    return obj.core if hasattr(obj, "core") else cast(Core, obj)
def _state(core: Core) -> State:
    if (st := _STATES.get(core)) is None:
        st = _STATES[core] = State()
        weakref.finalize(core, st.close)
    return st
def _parts(ref: str) -> tuple[str, str]:
    d, _, inner = ref[len(PREFIX):].partition("/")
    return d, inner
def _try(fn: Callable[[], Any], *, ignore: tuple[str, ...] = ("unreachable",)) -> Any:
    try:
        return fn()
    except LaceleafError as e:
        if e.code in ignore:
            return None
        raise
def _carried_sql(rev: Revision, offline: set[str] | frozenset[str] = frozenset()) -> str:
    parts: list[str] = []
    for n, d in sorted(rev.relations.items()):
        if is_internal_descriptor(d) or not d.cite_columns or n in offline:
            continue
        if d.policy != "view":
            parts.append(f"SELECT cite FROM {duckdb_evidence_ref(n, d)} WHERE starts_with(cite, {lit(PREFIX)})")
        else:
            tmap = {c: t.upper() for c, t in d.schema}
            ref_sql = duckdb_ref(n, d)
            for col in d.cite_columns:
                if tmap.get(col) == "VARCHAR[]":
                    parts.append(f"SELECT x AS cite FROM (SELECT unnest({q(col)}) AS x FROM {ref_sql}) WHERE starts_with(x, {lit(PREFIX)})")
                else:
                    parts.append(f"SELECT {q(col)} AS cite FROM {ref_sql} WHERE starts_with({q(col)}, {lit(PREFIX)})")
    return " UNION ".join(parts)
def _with_rev(core: Core, rev: Revision | None, fn: Callable[[Revision], Any]) -> Any:
    if rev is not None:
        return fn(rev)
    with core._read_rev() as r:
        return fn(r)
def _with_con(core: Core, rev: Revision, con: duckdb.DuckDBPyConnection | None, fn: Callable[[duckdb.DuckDBPyConnection], Any]) -> Any:
    if con is not None:
        return fn(con)
    opened = core_bind.bind_connection(core, rev)
    try:
        return fn(opened)
    finally:
        opened.close()

def attachments(obj: Core | Bucket, rev: Revision | None = None) -> dict[str, dict[str, Any]]:
    def _get(r: Revision) -> dict[str, dict[str, Any]]:
        desc = r.relations.get(ATTACHMENTS_REGISTRY_NAME) or r.relations.get(remote.REMOTE_META_NAME)
        raw = desc.meta.get("attachments") if desc is not None else None
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)} if isinstance(raw, dict) else {}
    return cast(dict[str, dict[str, Any]], _with_rev(_core(obj), rev, _get))
def split(obj: Core | Bucket, name: str, rev: Revision | None = None) -> tuple[str, str] | None:
    alias, dot, rel = name.partition(".")
    return (alias, rel) if dot and alias in attachments(obj, rev) else None
def pin(obj: Core | Bucket, name: str, rev: Revision | None = None) -> str | None:
    return str(attachments(obj, rev)[f[0]]["edition"]) if (f := split(obj, name, rev)) else None
def sql_name(obj: Core | Bucket, name: str, rev: Revision | None = None) -> str | None:
    core = _core(obj)
    st, found = _state(core), split(core, name, rev)
    if found is None:
        return None
    alias, rel_name = found
    att = attachments(core, rev)[alias]
    ed_id = str(att["edition"])
    if ed_id not in st.reads or ed_id not in st.status_reads or alias in st.errors:
        try:
            with offline_mod.offline_scope(core.offline):
                manifest = remote.edition_manifest(att["url"], att.get("endpoint"), ed_id)
            st.reads[ed_id] = manifest["read"]["relations"]
            st.status_reads[ed_id] = dict(manifest["read"].get("status_relations") or {})
            st.errors.pop(alias, None)
        except Exception as e:
            code = e.code if isinstance(e, LaceleafError) and e.code in ("corrupt_blob", "offline") else "unreachable"
            st.errors[alias] = (code, f"edition {ed_id[:12]} of {att['url']} ({alias!r}) cannot be read: {e}")
            return None
    rel = st.reads.get(ed_id, {}).get(rel_name) or st.status_reads.get(ed_id, {}).get(rel_name)
    if rel is None:
        return None
    schema, _, table = rel["stored"].partition(".")
    return f"{q(f'_ed_{ed_id[:16]}')}.{q(schema)}.{q(table)}"
def view_name(obj: Core | Bucket, name: str, rev: Revision | None = None) -> str | None:
    return f"{q(f[0])}.{q(f[1])}" if (f := split(obj, name, rev)) and sql_name(obj, name, rev) else None
def require(obj: Core | Bucket, name: str, rev: Revision | None = None) -> None:
    core = _core(obj)
    alias, rel = cast(tuple[str, str], split(core, name, rev))
    if sql_name(core, name, rev) is None:
        if alias in _state(core).errors:
            raise LaceleafError(*_state(core).errors[alias])
        raise LaceleafError("unknown_name", f"edition {alias!r} has no relation named {rel!r}")
def _match_error(st: State, query: str) -> tuple[str, str] | None:
    if not st.errors and not st.offline_views:
        return None
    refs = sqldeps.sql_relation_refs(query)
    if not refs:
        return None
    errors_by_alias = {alias.lower(): err for alias, err in st.errors.items()}
    for cat, sch, _tbl in refs:
        if cat.lower() in ("", "memory") and sch and (err := errors_by_alias.get(sch.lower())) is not None:
            return err
    for vname, err in st.offline_views.items():
        proj, dot, local = vname.rpartition(".")
        view_schema = proj.replace(".", "__").lower() if dot else "main"
        local_lower = local.lower()
        for cat, sch, tbl in refs:
            if cat.lower() in ("", "memory") and tbl.lower() == local_lower and sch.lower() in ("", view_schema):
                return err
    return None
def note_offline_view(core: Core, view_name: str, view_sql: str) -> bool:
    st = _state(core)
    if (hit := _match_error(st, view_sql)) is not None:
        st.offline_views[view_name] = hit
        return True
    if remote.copy_for(core) is not None and (refs := sqldeps.sql_relation_refs(view_sql)):
        with core._read_rev() as rev:
            local_schemas = (
                {"main", "_laceleaf"}
                | {duckdb_schema(p).lower() for p in core.registered_projects(rev)}
                | {duckdb_schema(relation_duckdb_parts(rn, rd)[0]).lower() for rn, rd in rev.relations.items()}
            )
            attached_schemas = {alias.lower() for alias in attachments(core, rev)}
        for cat, sch, _tbl in refs:
            if cat.lower() in ("", "memory") and sch:
                low = sch.lower()
                if low not in _RESERVED and low not in local_schemas and low not in attached_schemas:
                    st.offline_views[view_name] = (
                        "unreachable",
                        f"view {view_name!r} references attachment {sch!r}, which is not available in this published edition",
                    )
                    return True
    return False
def explain(obj: Core | Bucket, query: str) -> None:
    if (hit := _match_error(_state(_core(obj)), query)) is not None:
        raise LaceleafError(*hit)

def bind_attached(core: Core, con: duckdb.DuckDBPyConnection, rev: Revision) -> None:
    """Attach each pinned edition's read DB (`READ_ONLY`) and expose `<alias>` views wrapping citation columns."""
    atts, st = attachments(core, rev), _state(core)
    st.offline_views.clear()
    want = {al: (a["edition"], a["url"], a.get("endpoint")) for al, a in atts.items()}
    if want != st.pins:
        st.pins, st.errors, st.overlays = want, {}, None
        st.retired.extend(st.editions.values())
        st.editions.clear()
    if not atts:
        return
    attached = {str(n) for n, in con.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
    for alias, a in atts.items():
        try:
            with offline_mod.offline_scope(core.offline):
                ed_id, manifest, db = remote.read_database(a["url"], a.get("endpoint"), a["edition"])
        except Exception as e:
            code = e.code if isinstance(e, LaceleafError) and e.code in ("corrupt_blob", "offline") else "unreachable"
            st.errors[alias] = (code, f"edition {a['edition'][:12]} of {a['url']} ({alias!r}) cannot be read: {e}")
            continue
        st.errors.pop(alias, None)
        db_name = f"_ed_{ed_id[:16]}"
        if db_name not in attached:
            con.execute(f"ATTACH {lit(db)} AS {q(db_name)} (READ_ONLY)")
            attached.add(db_name)
        st.reads[ed_id] = manifest["read"]["relations"]
        st.status_reads[ed_id] = dict(manifest["read"].get("status_relations") or {})
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {q(alias)}")
        pref = lit(f"{PREFIX}{ed_id}/")
        for public, rel in st.reads[ed_id].items():
            schema, _, table = rel["stored"].partition(".")
            src = f"{q(db_name)}.{q(schema)}.{q(table)}"
            types = {str(c): str(t).upper() for c, t, *_ in con.execute(f"DESCRIBE {src}").fetchall()}
            cites = [
                (f"list_transform({q(c)}, lambda x: CASE WHEN starts_with(x, {lit(PREFIX)}) THEN x ELSE {pref} || x END) AS {q(c)}" if types.get(c) == "VARCHAR[]"
                 else f"CASE WHEN starts_with({q(c)}, {lit(PREFIX)}) THEN {q(c)} ELSE {pref} || {q(c)} END AS {q(c)}")
                for c in rel.get("cite_columns") or () if types.get(c) in ("VARCHAR", "VARCHAR[]")
            ]
            con.execute(f"CREATE OR REPLACE VIEW {q(alias)}.{q(public)} AS SELECT {f'* REPLACE ({', '.join(cites)})' if cites else '*'} FROM {src}")
        for status_name, rel in st.status_reads[ed_id].items():
            schema, _, table = rel["stored"].partition(".")
            src = f"{q(db_name)}.{q(schema)}.{q(table)}"
            con.execute(f"CREATE OR REPLACE VIEW {q(alias)}.{q(status_name)} AS SELECT * FROM {src}")

def attach(bucket: Bucket, alias: object, url: object, endpoint_url: str | None = None) -> dict[str, Any]:
    """Pin `alias` to the edition `url`'s `latest` names now."""
    bucket.writable()
    if not isinstance(alias, str) or not _ALIAS.fullmatch(alias) or alias.lower() in _RESERVED:
        raise LaceleafError("invalid_argument", f"an alias is a plain SQL name such as 'docs', not {alias!r}")
    if not remote.is_url(url):
        raise LaceleafError("invalid_argument", f"attach() takes a published bucket's s3://, https:// or file:// URL, not {url!r}")
    assert isinstance(url, str)
    core, was = bucket.core, attachments(bucket.core).get(alias)
    try:
        ed_id, manifest, _ = remote.read_database(url, endpoint_url, None)
    except Exception as e:
        if isinstance(e, LaceleafError) and e.code in ("corrupt_blob", "offline"):
            raise
        kept = f"; {alias!r} stays pinned to edition {was['edition'][:12]}" if was else ""
        raise LaceleafError("unreachable", f"cannot read the edition at {url}: {e}{kept}") from e
    pinned = {"url": url, "endpoint": remote._endpoint(url, endpoint_url), "edition": ed_id}
    with core.catalog.write() as tx:
        cur = attachments(core, tx)
        taken = ({n.lower() for n in tx.relations if not n.startswith("_laceleaf")}
                 | {p.split(".")[0].lower() for p in core.registered_projects(tx)} | {a.lower() for a in cur})
        if alias not in cur and alias.lower() in taken:
            raise LaceleafError("name_collision", f"the alias {alias!r} is taken by a relation or project of this bucket")
        if cur.get(alias) != pinned:
            tx.set_relation(RelationDescriptor(name=ATTACHMENTS_REGISTRY_NAME, schema=(), policy="keyed", parts=(), keys=(),
                                               meta={"internal": True, "attachments": {**cur, alias: pinned}}))
    st = _state(core)
    st.reads[ed_id] = manifest["read"]["relations"]
    st.status_reads[ed_id] = dict(manifest["read"].get("status_relations") or {})
    st.overlays = None
    if was != pinned:
        st.retired.extend(st.editions.values())
        st.editions.clear()
        st.errors.pop(alias, None)
    return {"alias": alias, "url": url, "edition": ed_id, "previous": was["edition"] if was else None}

def passed(obj: Core | Bucket, names: list[str], cite: str, con: duckdb.DuckDBPyConnection | None = None, rev: Revision | None = None) -> bool:
    if not cite.startswith(PREFIX):
        return False
    core = _core(obj)
    def _check(r: Revision, c: duckdb.DuckDBPyConnection) -> bool:
        if con is None:
            bind_attached(core, c, r)
        for name in names:
            if (view := view_name(core, name, r)) is None:
                continue
            cols = _state(core).reads.get(cast(str, pin(core, name, r)), {}).get(name.partition(".")[2], {}).get("cite_columns") or ()
            types = {str(col): str(t).upper() for col, t, *_ in c.execute(f"DESCRIBE {view}").fetchall()}
            preds = [f"list_contains({q(col)}, $1)" if types.get(col) == "VARCHAR[]" else f"{q(col)} = $1" for col in cols if col in types]
            if preds and c.execute(f"SELECT 1 FROM {view} WHERE {' OR '.join(preds)} LIMIT 1", [cite]).fetchone():
                return True
        return False
    return bool(_with_rev(core, rev, lambda r: _with_con(core, r, con, lambda c: _check(r, c))))

def is_valid_attached_cite(core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, ref: str) -> bool:
    """True when `edition/<id>/<inner>` is registered, or carried/exposed by an attached view and resolvable."""
    digest, inner = _parts(ref)
    if not ref.startswith(PREFIX) or not digest or not inner:
        return False
    if ref in core._attached_carried.get(digest, ()):
        return True
    st = _state(core)
    sql, atts = _carried_sql(rev, st.offline_views), attachments(core, rev)
    allowed = bool(sql and con.execute(f"SELECT 1 FROM ({sql}) WHERE cite = ? LIMIT 1", [ref]).fetchone())
    if not allowed and atts:
        if not any(a["edition"] in st.reads or al in st.errors for al, a in atts.items()):
            bind_attached(core, con, rev)
        allowed = passed(core, [f"{al}.{pub}" for al, a in atts.items() if al not in st.errors for pub in st.reads.get(a["edition"], ())], ref, con=con, rev=rev)
        if not allowed:
            for al, a in atts.items():
                if a["edition"] == digest and al in st.errors:
                    raise LaceleafError(*st.errors[al])
    if not allowed:
        return False
    if _read(core, [ref], rev=rev, owner=core).get(ref) is not None:
        return True
    _try(lambda: _read_inner(edition(core, digest, rev=rev), inner), ignore=("gone", "unknown_ref"))
    return False

def edition(core: Core, digest: str, *, rev: Revision | None = None) -> Bucket:
    st = _state(core)
    if digest in st.editions:
        return st.editions[digest]
    from ..bucket import Bucket
    errors: list[str] = []
    with offline_mod.offline_scope(core.offline):
        for url, endpoint in dict.fromkeys((a["url"], a["endpoint"]) for a in attachments(core, rev).values()):
            try:
                pulled = remote.pull(url, None, "lazy", endpoint, digest)
            except Exception as e:
                if isinstance(e, LaceleafError) and e.code in ("corrupt_blob", "offline"):
                    raise
                errors.append(f"{url}: {e}")
                continue
            root_ref = st.root or weakref.ref(core)
            pulled.fallbacks = lambda r=root_ref: overlays(rc) if (rc := r()) is not None else []
            opened = st.editions[digest] = Bucket(pulled.root, snapshot=digest, remote=pulled, offline=core.offline)
            _state(opened.core).root = root_ref
            return opened
    raise LaceleafError("unreachable", f"edition {digest[:12]} is not in the cache and cannot be fetched" + (f" ({'; '.join(errors)})" if errors else ": nothing attached supplies it"))

def overlays(core: Core, *, rev: Revision | None = None) -> list[tuple[str, Any, set[str]]]:
    st = _state(core)
    if st.overlays is not None:
        return st.overlays
    def _build(r: Revision) -> list[tuple[str, Any, set[str]]]:
        found: list[tuple[str, Any, set[str]]] = []
        if (rcopy := remote.copy_for(core)) is not None:
            rmeta = r.relations.get(remote.REMOTE_META_NAME)
            found.append((rcopy.url, rcopy.source, set(rmeta.meta.get("retained") or ()) if rmeta else set()))
        queue, seen = list(attachments(core, r).values()), set()
        with offline_mod.offline_scope(core.offline):
            while queue:
                a = queue.pop(0)
                if (key := (a["url"], a["edition"])) in seen:
                    continue
                seen.add(key)
                try:
                    m = remote.edition_manifest(a["url"], a["endpoint"], a["edition"])
                except Exception:
                    continue
                if m.get("retained"):
                    found.append((a["url"], remote.connect(a["url"], a["endpoint"]), set(m["retained"])))
                queue += (m.get("attachments") or {}).values()
        st.overlays = found
        return found
    return cast(list[tuple[str, Any, set[str]]], _with_rev(core, rev, _build))

@dataclass(frozen=True, slots=True)
class Located(Citation):
    boxes: tuple[Box, ...] = ()
    def _own_file(self) -> str | None: return self._file
    def _highlights(self, depth: int) -> tuple[Box, ...]: return self.boxes
    def page_image(self, dpi: int = 150) -> Path:
        if self._bucket is not None:
            owner = self._bucket()
            if owner is None or getattr(owner, "_closed", False):
                raise LaceleafError("closed", "bucket is closed")
        else:
            owner = None
        root_dir = getattr(owner, "root", None) if owner is not None else None
        owner_offline = bool(getattr(getattr(owner, "core", owner), "offline", False)) if owner is not None else False
        with offline_mod.offline_scope(owner_offline):
            return blobs.render_pdf_page_png(root_dir or Path(str(self.path)).parent.parent, blobs.ensure(str(self.path)), cast(int, self.page), dpi)

def _located(core: Core, rev: Revision, ref: str) -> Citation | None:
    rmeta = rev.relations.get(remote.REMOTE_META_NAME)
    locs = rmeta.meta.get("citation_locations") if rmeta is not None else None
    loc = next((x for x in (locs if isinstance(locs, list) else ()) if isinstance(x, dict) and x.get("cite") == ref), None)
    if loc is None or remote.copy_for(core) is None:
        return None
    path_str: str | None = None
    if loc.get("file"):
        if (path := _try(lambda: Path(blobs.ensure(str(core.root / "blobs" / str(loc["file"])))))) is None:
            return None
        path_str = str(path)
    quote, page = str(loc.get("quote") or ""), loc.get("page")
    source_file = loc.get("source_file")
    logical_file = source_file if isinstance(source_file, str) and source_file else None
    return Located(ref=ref, unit_ref=ref, found_in=str(loc.get("file") or ref), location=TextSpan(0, len(quote), page=page), quote=quote, _text=quote,
                   _path=path_str, _bucket=weakref.ref(core), _file=logical_file, boxes=tuple(Box(*map(float, r), page=page) for r in loc.get("boxes") or ()))

def _read_inner(opened: Bucket, inner: str) -> Citation:
    try:
        return opened.core.read(inner)
    except LaceleafError as e:
        if e.code == "gone" and "retained file blob is missing" in str(e):
            uref = cited_unit_ref(inner)
            rel = uref.partition(":")[0]
            if rel and (row := opened.sql(f"SELECT blob FROM {duckdb_ref(rel)} WHERE unit_ref = ? LIMIT 1", [re.sub(r"p\d+\.", ".", uref)]).fetchone()) and row[0]:
                blobs.ensure(str(opened.core.root / "blobs" / str(row[0])))
                return opened.core.read(inner)
        raise

def _read(core: Core, refs: list[str], *, rev: Revision | None = None, owner: Core | None = None) -> dict[str, Citation]:
    def _run(r: Revision) -> dict[str, Citation]:
        out, uniq, by_ed = {}, list(dict.fromkeys(refs)), {}
        for ref in uniq:
            by_ed.setdefault(_parts(ref)[0], []).append(ref)
        for digest, group in by_ed.items():
            if (opened := _try(lambda d=digest: edition(core, d, rev=r))) is not None:
                for ref in group:
                    if (got := _try(lambda rf=ref: _read_inner(opened, _parts(rf)[1]), ignore=("gone", "unknown_ref", "unreachable"))) is not None:
                        out[ref] = dataclasses.replace(got, ref=ref)
                        if got._chain_cache is not None:
                            object.__setattr__(out[ref], "_chain_cache", got._chain_cache)
        for pinned in dict.fromkeys(a["edition"] for a in attachments(core, r).values()):
            if (missing := [rf for rf in uniq if rf not in out and _parts(rf)[0] != pinned]) and (via := _try(lambda p=pinned: edition(core, p, rev=r))):
                out |= _read(via.core, missing, owner=via.core)
        return out | {rf: got for rf in uniq if rf not in out and owner and (got := _located(owner, r, rf)) is not None}
    return cast(dict[str, Citation], _with_rev(core, rev, _run))

def read_attached(core: Core, ref: str, *, con: duckdb.DuckDBPyConnection | None = None, rev: Revision | None = None) -> Citation:
    """Read an `edition/<id>/<inner>` citation while a live relation of `core` carries it."""
    digest, inner = _parts(ref)
    if not ref.startswith(PREFIX) or not digest or not inner:
        raise LaceleafError("unknown_ref", f"{ref!r} is not a valid edition citation")
    def _run(r: Revision) -> Citation:
        def _is_carried(c: duckdb.DuckDBPyConnection) -> bool:
            sql = _carried_sql(r, _state(core).offline_views)
            return bool(sql and c.execute(f"SELECT 1 FROM ({sql}) WHERE cite = ? LIMIT 1", [ref]).fetchone())

        carried = bool(_carried_sql(r, _state(core).offline_views) and _with_con(core, r, con, _is_carried))
        if not carried and _located(core, r, ref) is None:
            raise LaceleafError("gone", f"{ref!r} can no longer be read: no current result of this bucket carries it")
        if ref in core._attached_carried.get(digest, ()):
            return cast(Citation, core._attached_resolvers[digest](ref)) if digest in core._attached_resolvers else Citation(ref, cited_unit_ref(inner), digest, WholeFile(), _bucket=weakref.ref(core))
        if (found := _read(core, [ref], rev=r, owner=core).get(ref)) is None:
            _try(lambda: _read_inner(edition(core, digest, rev=r), inner), ignore=("gone", "unknown_ref"))
            raise LaceleafError("unknown_ref", f"{ref!r} is not a citation of edition {digest[:12]}")
        return found
    return cast(Citation, _with_rev(core, rev, _run))

def evidence(bucket: Bucket, ref: str) -> dict[str, Any]:
    if not ref.startswith(PREFIX):
        raise LaceleafError("invalid_argument", f"{ref!r} is not a citation into an attached edition")
    def _resolve() -> str | None:
        cite = read_attached(bucket.core, ref)
        if (s := cite._surface()) is None or s._path is None or cite._bucket is None:
            return None
        blobs.ensure(s._path)
        return remote.served_from(Path(s._path)) or "unknown"
    return {"cite": ref, "from": _try(_resolve)}

def _retained_refs_from_read_db(read_db: Path, read_relations: dict[str, Any]) -> list[str]:
    rcon = duck.connect(read_db, read_only=True)
    try:
        branches: list[str] = []
        for rel in read_relations.values():
            cites = rel.get("cite_columns") or ()
            if not cites:
                continue
            schema, _, table = str(rel["stored"]).partition(".")
            tbl = f"{q(schema)}.{q(table)}"
            tmap = {str(c): str(t).upper() for c, t, *_ in rcon.execute(f"DESCRIBE {tbl}").fetchall()}
            for col in cites:
                if col not in tmap:
                    continue
                if tmap[col] == "VARCHAR[]":
                    branches.append(f"SELECT x AS cite FROM (SELECT unnest({q(col)}) AS x FROM {tbl}) WHERE starts_with(x, {lit(PREFIX)})")
                else:
                    branches.append(f"SELECT {q(col)} AS cite FROM {tbl} WHERE starts_with({q(col)}, {lit(PREFIX)})")
        return sorted({str(r) for r, in rcon.execute(" UNION ".join(branches)).fetchall() if r}) if branches else []
    finally:
        rcon.close()


def _retained_locator(ref: str, cite: Citation, files: dict[str, Path]) -> dict[str, Any]:
    loc: dict[str, Any] = {"cite": ref, "quote": cite.quote}
    if (s := cite._surface()) is not None and s._path is not None:
        ensured = Path(blobs.ensure(s._path))
        files[ensured.name] = ensured
        loc |= {"file": ensured.name, "page": s.page, "boxes": [list(b.rect) for b in cite.highlights()]}
        if (logical_file := s.file or cite.file) is not None:
            loc["source_file"] = logical_file
    elif cite._path is not None:
        ensured = Path(blobs.ensure(cite._path))
        files[ensured.name] = ensured
        loc |= {"file": ensured.name, "page": None, "boxes": []}
        if (logical_file := cite.file) is not None:
            loc["source_file"] = logical_file
    return loc


def retained(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection | None = None,
    *,
    read_db: Path | None = None,
    read_relations: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    if read_db is not None and read_relations is not None:
        refs = _retained_refs_from_read_db(read_db, read_relations)
    else:
        if not (sql := _carried_sql(rev, _state(core).offline_views)):
            return [], {}
        refs = sorted({str(r) for r, in _with_con(core, rev, con, lambda c: c.execute(sql).fetchall()) if r})
    if not refs:
        return [], {}
    cites, locators, files = _read(core, refs, rev=rev, owner=core), [], {}
    for ref in refs:
        if (cite := cites.get(ref)) is not None:
            locators.append(_retained_locator(ref, cite, files))
    return locators, files
