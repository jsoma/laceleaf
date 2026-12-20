"""Command-line interface for laceleaf buckets."""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import faulthandler
import hashlib
import importlib.util
import json
import pkgutil
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import duckdb

import laceleaf

from . import offline as offline_mod
from . import ui as ui_mod
from .bucket import Bucket
from .core.spec import ToolTarget
from .errors import LaceleafError
from .schema import POINT_DUCK_TYPE, PUBLIC_STATES
from .units import Box, Point, TextSpan, TimeRange, WholeFile, WholeUnit
from .units.plugins import OpaqueLocation, location_kind_of, serialize_location

_MAX_SHOWN_FAILURES: int = 10
_WHOLE_LOCATIONS: dict[type, str] = {WholeFile: "whole file", WholeUnit: "whole unit"}
_OVER_PREFIX_RE: re.Pattern[str] = re.compile(r"^([A-Za-z][A-Za-z0-9_]*):(.*)$")


def _open_bucket(args: argparse.Namespace, *, create: bool = False) -> Bucket:
    offline_arg: bool | None = True if getattr(args, "offline", False) else None
    models_arg: str | None = getattr(args, "models_dir", None)
    return laceleaf.open(args.bucket, create=create, offline=offline_arg, models_dir=models_arg)


def _parse_kv(items: Sequence[str] | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in items or ():
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise LaceleafError("invalid_argument", f"expected KEY=VALUE, got {item!r}")
        try:
            parsed[key] = json.loads(raw)
        except ValueError:
            parsed[key] = raw
    return parsed


def _load_tool_file(target: str, spec: str) -> str:
    path = Path(target).resolve()
    if not path.is_file():
        raise LaceleafError("invalid_argument", f"tool file not found: {target}")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    mod_name = f"_laceleaf_tool_{hashlib.blake2b(str(path).encode(), digest_size=6).hexdigest()}"
    file_spec = importlib.util.spec_from_file_location(mod_name, path)
    if file_spec is None:
        raise LaceleafError("invalid_argument", f"cannot load tool file: {target}")
    mod = importlib.util.module_from_spec(file_spec)
    sys.modules[mod_name] = mod
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), mod.__dict__)
    except LaceleafError:
        sys.modules.pop(mod_name, None)
        raise
    except Exception as e:
        sys.modules.pop(mod_name, None)
        raise LaceleafError("invalid_argument", f"failed to load tool {spec!r}: {type(e).__name__}: {e}") from e
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise
    return mod_name


def _load_tool(spec: str) -> ToolTarget:
    target, sep, attr = spec.rpartition(":")
    if not sep or not target or not attr:
        raise LaceleafError("invalid_argument", f"tool_spec must be 'script.py:func' or 'module:func', got {spec!r}")
    is_file = target.endswith(".py") or "/" in target or "\\" in target or Path(target).is_file()
    if is_file:
        mod_name = _load_tool_file(target, spec)
        try:
            obj: Any = pkgutil.resolve_name(f"{mod_name}:{attr}")
        except (AttributeError, ValueError) as e:
            raise LaceleafError("invalid_argument", f"tool {attr!r} not found in {target!r}") from e
    else:
        try:
            obj = pkgutil.resolve_name(spec)
        except LaceleafError:
            raise
        except AttributeError as e:
            if target in sys.modules:
                raise LaceleafError("invalid_argument", f"tool {attr!r} not found in {target!r}") from e
            raise LaceleafError("invalid_argument", f"failed to load tool {spec!r}: {type(e).__name__}: {e}") from e
        except Exception as e:
            raise LaceleafError("invalid_argument", f"failed to load tool {spec!r}: {type(e).__name__}: {e}") from e
    if not (callable(obj) or isinstance(obj, laceleaf.ConfiguredTool)):
        raise LaceleafError("invalid_argument", f"{spec!r} is not callable")
    return cast(ToolTarget, obj)


def _resolve_over(bucket: Bucket, over: str) -> str | duckdb.DuckDBPyRelation:
    if over.startswith("pages:"):
        return bucket.pages(over.removeprefix("pages:"))
    if over.startswith("clips:"):
        col, sep, raw = over.removeprefix("clips:").rpartition(":")
        if not sep or not col:
            raise LaceleafError("invalid_argument", f"expected clips:<collection>:<seconds>, got {over!r}")
        try:
            seconds = float(raw)
        except ValueError:
            raise LaceleafError("invalid_argument", f"invalid clip duration {raw!r} in {over!r}") from None
        return bucket.clips(col, seconds=seconds)
    if (match := _OVER_PREFIX_RE.match(over)) is not None:
        raise LaceleafError(
            "invalid_argument",
            f"unsupported --over prefix {match.group(1)!r} in {over!r}; "
            "expected a relation name, a SELECT SQL query, pages:<collection>, or clips:<collection>:<seconds>",
        )
    return over


def _print_table(cols: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    if not cols:
        return
    grid = [["" if v is None else str(v).replace("\r\n", "\\n").replace("\n", "\\n") for v in row] for row in rows]
    widths = [max([len(c), *(len(row[i]) for row in grid)]) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths, strict=True)).rstrip())
    print("  ".join("-" * w for w in widths))
    for row in grid:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)).rstrip())


def _state_counts(bucket: Bucket, layer: str) -> dict[str, int]:
    try:
        status = bucket[f"{layer}_status"]
    except LaceleafError:
        return {}
    return {str(state): int(n) for state, n in status.aggregate("state, count(*)", "state").fetchall()}


def _cmd_status(args: argparse.Namespace) -> None:
    with _open_bucket(args) as bucket:
        names = bucket.names()
        by_kind = {k: sorted(n for n, kind in names.items() if kind == k) for k in ("table", "collection", "layer", "view")}
        print(f"bucket: {bucket.path}")
        if not any(by_kind.values()):
            print("(empty)")
            return
        for section, kind, unit in (("tables", "table", "rows"), ("collections", "collection", "files")):
            if by_kind[kind]:
                print(f"{section}:")
                for name in by_kind[kind]:
                    print(f"  {name}: {len(bucket[name])} {unit}")
        if by_kind["layer"]:
            print("layers:")
            for name in by_kind["layer"]:
                counts = _state_counts(bucket, name)
                order = list(PUBLIC_STATES) + sorted(s for s in counts if s not in PUBLIC_STATES)
                parts = [f"{s}: {counts[s]}" for s in order if counts.get(s)]
                print(f"  {name}: {len(bucket[name])} results{f' ({", ".join(parts)})' if parts else ''}")
        if by_kind["view"]:
            print("views:")
            for name in by_kind["view"]:
                print(f"  {name}")


def _cmd_plan_or_run(args: argparse.Namespace, *, execute: bool) -> int:
    fn = _load_tool(args.tool_spec)
    with _open_bucket(args) as bucket:
        over = _resolve_over(bucket, args.over)
        settings = _parse_kv(args.setting) if args.setting else None
        if settings:
            if isinstance(fn, laceleaf.ConfiguredTool):
                target: ToolTarget = dataclasses.replace(fn, settings={**(fn.settings or {}), **settings})
            else:
                target = laceleaf.ConfiguredTool(fn=fn, settings=settings)
        else:
            target = fn
        if execute:
            rel = bucket.run(
                target,
                over=over,
                into=args.into,
                using=args.using or (),
                reference=args.reference or (),
                batch=args.batch,
                group_by=args.group_by or (),
                parallel=args.parallel,
                strict=bool(getattr(args, "strict", False)),
                max_cost=args.max_cost,
            )
            res: Any = rel.summary
        else:
            res = bucket.plan(
                target,
                over=over,
                into=args.into,
                using=args.using or (),
                reference=args.reference or (),
                batch=args.batch,
                group_by=args.group_by or (),
                parallel=args.parallel,
            )
    print(res)
    failures = getattr(res, "failures", None)
    if failures:
        print("failures:")
        for ref, msg in failures[:_MAX_SHOWN_FAILURES]:
            print(f"  {args.into} {ref}: {msg}" if ref is not None else f"  {msg}")
        if len(failures) > _MAX_SHOWN_FAILURES:
            print(f"  ... and {len(failures) - _MAX_SHOWN_FAILURES} more (see {args.into}_status)")
    return 1 if getattr(res, "failed", 0) > 0 else 0


def _csv_cell(val: Any) -> Any:
    if isinstance(val, Point):
        return json.dumps(val.to_dict())
    if isinstance(val, (list, dict)):
        return json.dumps(val, default=lambda v: v.to_dict() if isinstance(v, Point) else str(v))
    return val


def _split_point_csv_rows(
    cols: Sequence[str],
    col_types: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> tuple[list[str], list[list[Any]]]:
    point_indices = {i for i, t in enumerate(col_types) if t == POINT_DUCK_TYPE}
    if not point_indices:
        return list(cols), [[_csv_cell(v) for v in row] for row in rows]
    used = {c.casefold() for i, c in enumerate(cols) if i not in point_indices}
    out_cols: list[str] = []
    for i, col in enumerate(cols):
        if i not in point_indices:
            out_cols.append(col)
            continue
        lat_name = f"{col}_lat"
        lon_name = f"{col}_lon"
        if lat_name.casefold() in used or lon_name.casefold() in used:
            n = 1
            while True:
                prefix = "laceleaf_" if n == 1 else f"laceleaf_{n}_"
                cand_lat = f"{prefix}{col}_lat"
                cand_lon = f"{prefix}{col}_lon"
                if cand_lat.casefold() not in used and cand_lon.casefold() not in used:
                    lat_name, lon_name = cand_lat, cand_lon
                    break
                n += 1
        used.add(lat_name.casefold())
        used.add(lon_name.casefold())
        out_cols.extend((lat_name, lon_name))
    out_rows: list[list[Any]] = []
    for row in rows:
        out_row: list[Any] = []
        for i, val in enumerate(row):
            if i in point_indices:
                if isinstance(val, Point):
                    out_row.extend((val.lat, val.lon))
                elif isinstance(val, Mapping):
                    out_row.extend((val.get("lat"), val.get("lon")))
                else:
                    out_row.extend((None, None))
            else:
                out_row.append(_csv_cell(val))
        out_rows.append(out_row)
    return out_cols, out_rows


def _cmd_sql(args: argparse.Namespace) -> None:
    if getattr(args, "split_points", False) and not args.csv:
        raise LaceleafError("invalid_argument", "--split-points requires --csv")
    params = _parse_kv(args.param) if args.param else None
    with _open_bucket(args) as bucket:
        rel = bucket.sql(args.query, params=params)
        cols = list(rel.columns)
        col_types = [str(t) for t in rel.types]
        rows = rel.fetchall()
    if args.json:
        print(json.dumps([dict(zip(cols, row, strict=True)) for row in rows], indent=2, default=str))
    elif args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        if getattr(args, "split_points", False):
            out_cols, out_rows = _split_point_csv_rows(cols, col_types, rows)
            writer.writerow(out_cols)
            writer.writerows(out_rows)
        else:
            writer.writerow(cols)
            writer.writerows([_csv_cell(v) for v in row] for row in rows)
    else:
        _print_table(cols, rows)


def _format_location(citation: laceleaf.Citation) -> str:
    match citation.location:
        case TextSpan(field=field, page=page) as span:
            parts: list[str] = []
            if field is not None:
                parts.append(f"field {field}")
            if page is not None:
                parts.append(f"page {page}")
            parts.append(" + ".join(f"{start}..{end}" for start, end in span.ranges))
            return ", ".join(parts)
        case TimeRange(t0=t0, t1=t1):
            return f"{t0}..{t1}s"
        case Box(page=page, width=width, height=height) as box:
            parts = []
            if page is not None:
                parts.append(f"page {page}")
            dims = f" ({width}x{height})" if width is not None and height is not None else ""
            parts.append(f"bbox {box.rect}{dims}")
            return ", ".join(parts)
        case WholeFile() | WholeUnit() as whole:
            return _WHOLE_LOCATIONS[type(whole)]
        case OpaqueLocation(kind=kind, version=version, payload=payload):
            return f"{kind} v{version} (opaque) {json.dumps(payload, sort_keys=True)}"
        case other:
            kind, version, payload_json = serialize_location(other)
            return f"{kind} v{version} {payload_json}"


def _cmd_read(args: argparse.Namespace) -> None:
    with _open_bucket(args) as bucket:
        citation = bucket.read(args.cite_ref)
        if args.json:
            data = citation.to_dict(chain=False, highlights=True)
            for key in ("field", "start", "end", "t0", "t1", "bbox", "width", "height", "path"):
                if key not in data and (val := getattr(citation, key, None)) is not None:
                    data[key] = list(val) if key == "bbox" and isinstance(val, tuple) else val
            print(json.dumps(data, indent=2, default=str))
            return
    print(f"found_in: {citation.found_in}\nunit_ref: {citation.unit_ref}\nkind: {location_kind_of(citation.location)}\nlocation: {_format_location(citation)}")
    for key in ("label", "meta", "quote", "parent", "path"):
        if (val := getattr(citation, key, None)) is not None:
            print(f"{key}: {val}")


def _cmd_basic(args: argparse.Namespace) -> None:
    cmd: str = args.command
    with _open_bucket(args, create=(cmd == "init")) as bucket:
        if cmd == "init":
            print(bucket.path)
        elif cmd == "add-table":
            res = bucket.add_table(args.name, args.path, key=args.key, mode="replace" if args.replace else "append").summary
            print(res)
            for notice in getattr(res, "notices", ()):
                print(f"notice: {notice}")
        elif cmd == "add-files":
            res = bucket.add_files(args.name, args.paths, root=args.root).summary
            print(res)
            for notice in getattr(res, "notices", ()):
                print(f"notice: {notice}")
        elif cmd == "save-view":
            bucket.save_view(args.name, args.sql)
            print(f"saved view {args.name}")
        elif cmd == "drop":
            bucket.drop(args.name)
            print(f"dropped {args.name}")
        elif cmd == "drop-files":
            print(bucket.drop_files(args.collection, args.logical_paths))


def _cmd_models(args: argparse.Namespace) -> None:
    if args.models_command == "prefetch":
        summary = offline_mod.prefetch_models(args.dest, args.specs or None)
        print(json.dumps(summary, indent=2))
    elif args.models_command == "verify":
        summary = offline_mod.verify_models_dir(args.dest)
        print(json.dumps(summary, indent=2))


def _cmd_ui(args: argparse.Namespace) -> None:
    if args.ui_command == "copy":
        summary = ui_mod.copy_assets(args.dest, force=args.force)
        print(json.dumps(summary, indent=2))


def _add_ui_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ui_parser = sub.add_parser("ui", help="copy bundled zero-build web UI components")
    ui_sub = ui_parser.add_subparsers(dest="ui_command", required=True)
    copy_p = ui_sub.add_parser(
        "copy",
        help="copy Laceleaf's Light DOM JS/CSS assets into a directory",
        description="Copy Laceleaf's bundled zero-build Light DOM JS/CSS web components (citation viewer, table, and stylesheet assets) into DEST.",
    )
    copy_p.add_argument("dest", help="target directory for copied UI assets")
    copy_p.add_argument("--force", action="store_true", help="overwrite existing asset files")
    copy_p.set_defaults(func=_cmd_ui)


def _add_models_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    models_parser = sub.add_parser("models", help="stage and verify local model bundles for air-gapped use")
    models_sub = models_parser.add_subparsers(dest="models_command", required=True)
    prefetch_p = models_sub.add_parser(
        "prefetch",
        help="download and SHA-256 manifest local models into a directory",
        description="Download and stage registered local model weights (such as e5, rapidocr, and whisper) into DEST and write a SHA-256 manifest.json for air-gapped use.",
    )
    prefetch_p.add_argument("dest", help="target directory for staged models and manifest.json")
    prefetch_p.add_argument(
        "specs",
        nargs="*",
        metavar="SPEC",
        help="optional model spec(s) to stage, e.g. e5 rapidocr:arabic whisper:base (default: all registered models)",
    )
    prefetch_p.set_defaults(func=_cmd_models)
    verify_p = models_sub.add_parser("verify", help="verify SHA-256 digests in a staged models directory")
    verify_p.add_argument("dest", help="directory containing manifest.json")
    verify_p.set_defaults(func=_cmd_models)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laceleaf",
        description="Source-backed buckets for investigative reporting.",
        epilog=(
            "Example: laceleaf run story.bucket tools.py:find_alerts --over reports --into alerts. "
            "run exits 1 when any unit failed and lists the failures; any LaceleafError exits 1 with "
            "'error [code]: message'."
        ),
    )
    parser.add_argument("--offline", action="store_true", help="run in offline mode (fail fast on uncached models or remote access)")
    parser.add_argument("--models-dir", default=None, metavar="DIR", help="directory of prefetched local models (overrides LACELEAF_MODELS_DIR)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(
        name: str,
        help_text: str,
        func: Callable[[argparse.Namespace], int | None] = _cmd_basic,
    ) -> argparse.ArgumentParser:
        subparser = sub.add_parser(name, help=help_text)
        subparser.add_argument("bucket")
        subparser.set_defaults(func=func)
        return subparser

    add("init", "create an empty bucket")
    add("status", "summarize tables, collections, layers, and views", _cmd_status)

    subparser = add("add-table", "ingest a CSV, JSONL, or Parquet table")
    subparser.add_argument("name")
    subparser.add_argument("path")
    subparser.add_argument("--key", action="append", required=True, metavar="COL", help="primary key column name (repeatable for composite keys)")
    subparser.add_argument("--replace", action="store_true", help="treat the file as the whole table: remove keys it lacks (default: upsert by key)")

    subparser = add("add-files", "ingest files into a collection")
    subparser.add_argument("name")
    subparser.add_argument("paths", nargs="+")
    subparser.add_argument("--root", default=None, metavar="DIR", help="base directory for computing relative logical file paths")

    for name, help_text, execute in (("plan", "preview a tool run", False), ("run", "run a tool into a layer", True)):
        handler: Callable[[argparse.Namespace], int | None] = (
            (lambda a: _cmd_plan_or_run(a, execute=True))
            if execute
            else (lambda a: _cmd_plan_or_run(a, execute=False))
        )
        subparser = add(name, help_text, handler)
        subparser.add_argument("tool_spec", help="path/to/script.py:func or module.path:func")
        subparser.add_argument(
            "--over",
            required=True,
            help="relation name, SELECT SQL, pages:<collection>, or clips:<collection>:<seconds>",
        )
        subparser.add_argument("--into", required=True, help="destination derived layer name")
        for flag, meta, flag_help in (
            ("--using", "NAME", "upstream derived layer to join per input unit (repeatable)"),
            ("--reference", "NAME", "reference table, collection, layer, or view for the tool (repeatable)"),
            ("--setting", "K=V", "tool keyword setting as KEY=VALUE (JSON-parsed when valid; repeatable)"),
        ):
            subparser.add_argument(flag, action="append", metavar=meta, help=flag_help)
        subparser.add_argument("--batch", type=int, default=None, metavar="N", help="number of input units per batch call")
        subparser.add_argument("--parallel", type=int, default=None, metavar="N", help="maximum worker threads for concurrent tool calls")
        subparser.add_argument("--group-by", action="append", metavar="COLUMN", help="call a selection tool once per group")
        if execute:
            subparser.add_argument("--strict", action="store_true", help="abort and raise on the first unit failure instead of recording failures")
            subparser.add_argument("--max-cost", type=float, default=None, metavar="USD", help="stop scheduling new units once reported charges reach USD")

    subparser = add("sql", "run a read-only SELECT query", _cmd_sql)
    subparser.add_argument("query")
    subparser.add_argument("--param", action="append", metavar="K=V", help="named SQL parameter as KEY=VALUE (JSON-parsed when valid; repeatable)")
    fmt = subparser.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="emit JSON output (and structured JSON errors on stderr)")
    fmt.add_argument("--csv", action="store_true", help="emit CSV output with header row")
    subparser.add_argument(
        "--split-points",
        action="store_true",
        help="expand Point columns into <column>_lat and <column>_lon columns with --csv",
    )

    subparser = add("read", "inspect a citation reference", _cmd_read)
    subparser.add_argument("cite_ref")
    subparser.add_argument("--json", action="store_true", help="emit Citation.to_dict() JSON output (and structured JSON errors on stderr)")

    subparser = add("save-view", "save a named SELECT view")
    subparser.add_argument("name")
    subparser.add_argument("sql")

    add("drop", "drop a table, collection, layer, or view").add_argument("name")

    subparser = add("drop-files", "remove files from a collection by logical path")
    subparser.add_argument("collection")
    subparser.add_argument("logical_paths", nargs="+")
    _add_models_subparser(sub)
    _add_ui_subparser(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # A crash in native code prints the Python stack, naming the tool's line, to the process's stderr (fd 2).
    if not faulthandler.is_enabled():
        with contextlib.suppress(OSError, ValueError):
            faulthandler.enable(2)
    args = _build_parser().parse_args(argv)
    try:
        models_dir = offline_mod.validate_models_dir(getattr(args, "models_dir", None))
        with offline_mod.offline_scope(bool(getattr(args, "offline", False)), models_dir=models_dir):
            rc = args.func(args)
    except LaceleafError as e:
        if getattr(args, "json", False):
            print(json.dumps({"error": {"code": e.code, "message": e.message}}), file=sys.stderr)
        else:
            print(f"error [{e.code}]: {e.message}", file=sys.stderr)
        return 1
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
