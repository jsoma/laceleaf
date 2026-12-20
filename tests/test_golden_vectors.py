"""Portable v2 bucket identities. Preserve JSON integer vs float tokens. Sets have no portable digest."""

import json
from pathlib import Path

import pytest

from laceleaf.core.spec import _file_fingerprint
from laceleaf.schema import digest
from laceleaf.storage.row_types import _row_hash
from laceleaf.ui.routes import _parse_expected_unit_refs
from laceleaf.units.citation_model import citation_ref
from laceleaf.units.locations import Box, TextSpan, TimeRange, WholeFile, WholeUnit
from laceleaf.units.plugins import OpaqueLocation

FIXTURES = Path(__file__).with_name("fixtures")
VECTORS = json.loads((FIXTURES / "identity_v2.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", VECTORS["digest"])
def test_digest(case):
    assert digest(*case["parts"], size=case["size"]) == case["expected"]


@pytest.mark.parametrize("case", VECTORS["row_hash"])
def test_row_hash(case):
    assert _row_hash(case["row"], case["columns"]) == case["expected"]


@pytest.mark.parametrize("case", VECTORS["citation_ref"])
def test_citation_ref(case):
    kinds = {c.__name__: c for c in (Box, TextSpan, TimeRange, WholeFile, WholeUnit, OpaqueLocation)}
    location = kinds[case["kind"]](*case["args"])
    if isinstance(location, TextSpan):
        assert location.quote_of(case["text"]) == case["expected_quote"]
    assert citation_ref(case["unit"], location, **case.get("options", {})) == case["expected"]


def _tool(row):
    return row


@pytest.mark.parametrize("case", VECTORS["tool"])
def test_versioned_tool(case):
    identity, _, _ = _file_fingerprint(_tool, name=case["name"], version=case["version"], tag=case["tag"])
    assert identity == case["expected"]


def test_patch_edit_preconditions():
    patch = json.loads((FIXTURES / "patch_v2.json").read_text(encoding="utf-8"))
    edit, = patch["edits"]
    refs = _parse_expected_unit_refs(
        edit["expected_unit_refs"], tuple(edit["key"]), {"page": "BIGINT", "code": "VARCHAR"}, edit["rows"]
    )
    assert refs == {(7, "007"): None, (7, "old"): "labels:1.0"}
