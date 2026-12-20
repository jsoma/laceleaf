"""Parse and inspect DuckDB SELECT syntax trees."""
from __future__ import annotations

import functools
import json
import threading
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from typing import Any

import duckdb

from .. import duck
from ..errors import LaceleafError
from ..schema import digest

_LOCK = threading.Lock()
_CON: duckdb.DuckDBPyConnection | None = None


def parse_sql(sql: str, con: duckdb.DuckDBPyConnection | None = None, *, strip_locations: bool = False) -> dict[str, Any]:
    """Serialize on the supplied cursor, or under the lock on the shared parser connection."""
    global _CON
    with _LOCK if con is None else nullcontext():
        if con is None:
            if _CON is None:
                _CON = duck.connect(threads=1, offline=True)
                duck.lock_external_access(_CON)
            con = _CON
        row = con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()
    assert row is not None
    tree: dict[str, Any] = json.loads(row[0], object_hook=_without_locations if strip_locations else None)
    return tree


def _without_locations(node: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in node.items() if not k.startswith("query_location")}


@functools.lru_cache(maxsize=1024)
def normalized_sql_key(sql: str) -> str:
    """A digest of `sql`'s parse tree without source positions: whitespace and comments do not change it."""
    tree = parse_sql(sql, strip_locations=True)
    if tree.get("error"):
        raise LaceleafError("invalid_sql", f"the SQL does not parse: {tree.get('error_message')}")
    return digest(tree)


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
type Node = dict[str, Any]
type Scope = Mapping[str, Node]


def cte_entries(node: Node) -> list[Node]:
    entries: list[Node] = (node.get("cte_map") or {}).get("map", [])
    return entries


def walk_sql(node: Any, scope: Scope) -> Iterator[tuple[Node, Scope]]:
    """Yield typed nodes after their children, with the CTE definitions visible at that point."""
    if isinstance(node, list):
        for item in node:
            yield from walk_sql(item, scope)
    elif isinstance(node, dict):
        for entry in cte_entries(node):
            body = entry["value"]["query_node"]
            yield from walk_sql(body, scope)
            scope = {**scope, entry["key"].translate(_ASCII_LOWER): body}

        recursive = node.get("type") == "RECURSIVE_CTE_NODE"
        if recursive:
            # The anchor can read a real table of the same name. Only the recursive term sees itself.
            yield from walk_sql(node["left"], scope)
            scope = {**scope, node["cte_name"].translate(_ASCII_LOWER): node}
        for key, child in node.items():
            if key != "cte_map" and not (recursive and key == "left") and isinstance(child, (dict, list)):
                yield from walk_sql(child, scope)
        if "type" in node:
            yield node, scope


def table_cte(node: Node, scope: Scope) -> Node | None:
    if node.get("catalog_name") or node.get("schema_name"):
        return None
    return scope.get(node["table_name"].translate(_ASCII_LOWER))


def sql_relation_refs(sql: str, *, static_only: bool = False) -> tuple[tuple[str, str, str], ...] | None:
    """Referenced base tables as (catalog, schema, table), or None for an unserializable SELECT."""
    try:
        tree = parse_sql(sql)
    except (duckdb.Error, ValueError, TypeError):
        return None
    if tree.get("error"):
        return None
    refs = []
    for node, scope in walk_sql(tree["statements"], {}):
        if static_only and node["type"] == "TABLE_FUNCTION":
            return None
        if node["type"] == "BASE_TABLE" and table_cte(node, scope) is None:
            refs.append((node.get("catalog_name") or "", node.get("schema_name") or "", node["table_name"]))
    return tuple(refs)


def output_ordered(tree: Node) -> bool:
    """Only an ORDER BY on the output path (possibly through a CTE or subquery) orders the selection."""
    statements = tree.get("statements", [])
    if len(statements) != 1:
        return False
    ordered: set[int] = set()
    root = statements[0]["node"]
    for node, scope in walk_sql(root, {}):
        modifiers = {m["type"] for m in node.get("modifiers") or []}
        if "ORDER_MODIFIER" in modifiers:
            ordered.add(id(node))
        elif (
            node["type"] == "SELECT_NODE"
            and not node.get("group_expressions")
            and node.get("aggregate_handling") == "STANDARD_HANDLING"
            and "DISTINCT_MODIFIER" not in modifiers
        ):
            source = node.get("from_table") or {}
            if source.get("type") == "SUBQUERY":
                parent = source["subquery"]["node"]
            elif source.get("type") == "BASE_TABLE":
                parent = table_cte(source, scope)
            else:
                continue
            if id(parent) in ordered:
                ordered.add(id(node))
    return id(root) in ordered
