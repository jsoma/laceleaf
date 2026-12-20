"""`laceleaf_tools.extract(schema={...})`: a plain dict of field types, every field optional, names allowed for JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Any, get_args

import pytest
from conftest import found_fields
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.core.spec import fingerprint
from tests.conftest import make_pdf


class Invoice(BaseModel):
    vendor: str | None = None
    amount: float | None = None


def test_dict_schema_extracts_like_the_equivalent_model(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "inv.pdf", ["Acme Corp paid $500"])
    prompts: list[str] = []

    def respond(system: str, user: str) -> dict[str, Any]:
        prompts.append(system + user)
        return found_fields({
            "vendor": {"value": "Acme Corp", "quote": "Acme Corp", "page": 1},
            "amount": {"value": 500.0, "quote": "$500", "page": 1},
        })

    laceleaf_tools.register_extractor("test_dict_schema", respond, version="1")
    try:
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            schema = {"vendor": "str", "amount": {"type": float, "description": "total paid in dollars"}}
            rel = b["docs"].run(laceleaf_tools.extract(schema=schema, engine="test_dict_schema"), into="inv", strict=True)
            (row,) = rel.rows()
            assert (row["vendor"], row["amount"]) == ("Acme Corp", 500.0)
            assert row["cite"] and row["cite"][0].to_dict()["status"] == "located"
            assert dict(zip(b["inv"].columns, map(str, b["inv"].types), strict=True))["amount"] == "DOUBLE"
            assert any("total paid in dollars" in p for p in prompts)
    finally:
        laceleaf_tools.unregister_extractor("test_dict_schema")


def test_the_same_dict_schema_reuses_saved_rows() -> None:
    one = laceleaf_tools.extract(schema={"vendor": str, "amount": "float"}, model="openai/gpt-x")
    two = laceleaf_tools.extract(schema={"vendor": "str", "amount": float}, model="openai/gpt-x")
    other = laceleaf_tools.extract(schema={"vendor": str, "amount": "int"}, model="openai/gpt-x")
    assert fingerprint(one.settings) == fingerprint(two.settings)
    assert fingerprint(one.settings) != fingerprint(other.settings)


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"amount": "money"}, "unknown type 'money'"),
        ({"total amount": float}, "identifiers"),
        ({"amount": {"type": float, "description": 3}}, "description must be text"),
        ({"amount": dict}, "type must be one of"),
        ({"amount": 42}, "type must be one of"),
        ({"_amount": float}, "do not start with _"),
        ({}, "at least one field"),
    ],
)
def test_bad_dict_schemas_name_the_problem(schema: dict[str, Any], message: str) -> None:
    with pytest.raises(laceleaf.LaceleafError, match=message):
        laceleaf_tools.extract(schema=schema, model="openai/gpt-x")


def test_frisket_form_column_type_names_are_accepted() -> None:
    tool = laceleaf_tools.extract(schema={"vendor": "VARCHAR", "amount": "DOUBLE", "count": "BIGINT", "ok": "BOOLEAN"},
                               model="openai/gpt-x")
    fields = tool.settings["schema"].model_fields
    assert {k: v.annotation for k, v in fields.items()} == {
        "vendor": str | None, "amount": float | None, "count": int | None, "ok": bool | None,
    }


def test_choices_become_a_closed_set_and_unknown_spec_keys_are_refused(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "inv.pdf", ["Acme paved Elm Street"])
    answer = {"kind": "paving"}

    def respond(_system: str, _user: str) -> dict[str, Any]:
        return found_fields({"kind": {"value": answer["kind"], "quote": "paved Elm Street", "page": 1}})

    laceleaf_tools.register_extractor("test_choices", respond, version="1")
    try:
        tool = laceleaf_tools.extract(schema={"kind": {"choices": ["paving", "signs"]}}, engine="test_choices")
        literal = next(a for a in get_args(tool.settings["schema"].model_fields["kind"].annotation) if a is not type(None))
        assert set(get_args(literal)) == {"paving", "signs"}
        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("docs", [pdf])
            (row,) = b["docs"].run(tool, into="kinds", strict=True).rows()
            assert row["kind"] == "paving"
            assert dict(zip(b["kinds"].columns, map(str, b["kinds"].types), strict=True))["kind"] == "VARCHAR"
            answer["kind"] = "landscaping"
            off_list = b["docs"].run(tool, reuse=False).rows
            assert off_list[0]["kind"] is None   # a value outside the choices is not stored
    finally:
        laceleaf_tools.unregister_extractor("test_choices")


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"type": "str", "choise": ["a"]}, "unknown key"),
        ({"type": "str", "ge": 0}, "bounds"),
        ({"type": "int", "ge": 0.5}, "whole numbers"),
        ({"type": "float", "le": float("inf")}, "finite"),
        ({"type": "float", "ge": True}, "finite"),
        ({"type": "float", "ge": 1, "le": 0}, "exceed"),
        ({"choices": [1, 2], "le": 0}, "choices"),
        ({"choices": []}, "non-empty list"),
        ({"choices": ["a", 1]}, "all text or all numbers"),
        ({"type": "float", "choices": ["a", "b"]}, "does not match its choices"),
        ({"choices": [1.0, float("nan")]}, "finite numbers"),
    ],
)
def test_bad_field_specs_name_the_problem(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(laceleaf.LaceleafError, match=message):
        laceleaf_tools.extract(schema={"kind": spec}, model="openai/gpt-x")


@pytest.mark.parametrize(
    ("spec", "json_type", "values"),
    [
        ({"type": "DOUBLE", "choices": [1, 2]}, "number", [1.0, 2.0]),
        ({"type": "BIGINT", "choices": [1, 2.0]}, "integer", [1, 2]),
        ({"choices": [1, 2.5]}, "number", [1.0, 2.5]),
        ({"choices": [1, 2]}, "integer", [1, 2]),
    ],
)
def test_numeric_choices_follow_the_declared_type(spec: dict[str, Any], json_type: str, values: list[Any]) -> None:
    schema = laceleaf_tools.extract(schema={"price": spec}, model="openai/gpt-x").settings["schema"].model_json_schema()
    (option,) = [o for o in schema["properties"]["price"]["anyOf"] if o.get("type") != "null"]
    assert option["type"] == json_type and option["enum"] == values


def test_whole_number_type_refuses_fractional_choices() -> None:
    with pytest.raises(laceleaf.LaceleafError, match="whole-number choices"):
        laceleaf_tools.extract(schema={"price": {"type": "BIGINT", "choices": [1.5, 2.5]}}, model="openai/gpt-x")


def test_numeric_bounds_on_optional_fields():
    schema = {"score": {"type": "number", "ge": 0, "le": 1}, "count": {"type": int, "ge": 1}}
    model = laceleaf_tools.extract(schema=schema, model="openai/gpt-x").settings["schema"]
    assert model().score is None
    assert model(score=None).score is None
    assert model(score=0, count=1).score == 0
    assert model(score=1).score == 1
    for invalid in ({"score": -0.01}, {"score": 1.01}, {"count": 0}):
        with pytest.raises(ValueError):
            model(**invalid)


def test_whole_float_integer_bounds_share_fingerprint():
    def settings(lower):
        return laceleaf_tools.extract(schema={"n": {"type": int, "ge": lower}}, model="openai/gpt-x").settings

    assert fingerprint(settings(1)) == fingerprint(settings(1.0))
