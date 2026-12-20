"""The shared model-evidence layer (`laceleaf_tools.extraction._evidence`) through extract: the flat `found` wire format,
per-entry decoding and validation, repair, and per-field reasoning and confidence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pytest
from conftest import make_pdf
from pydantic import BaseModel, create_model

import laceleaf
import laceleaf_tools
from laceleaf_tools.extraction.extract import _response_format


class Mixed(BaseModel):
    name: str | None = None
    count: int | None = None
    paid: bool | None = None
    tags: list[str] | None = None
    total: float | None = None


class Finding(BaseModel):
    vendor: str | None = None


class Required(BaseModel):
    vendor: str
    amount: float


def _engine(name: str, replies: list[Any], seen: list[str] | None = None) -> None:
    def fn(system_prompt: str, user_content: Any) -> Any:
        if seen is not None:
            seen.append(user_content if isinstance(user_content, str) else json.dumps(user_content))
        return replies.pop(0)

    laceleaf_tools.register_extractor(name, fn, version="1")


@pytest.fixture
def engines() -> Any:
    names: list[str] = []
    yield names
    for n in names:
        laceleaf_tools.unregister_extractor(n)


def _rows(b: laceleaf.Bucket, text: str, name: str = "docs") -> None:
    b.add_table(name, pa.table({"id": [1], "body": [text]}), key="id")


def _cites(b: laceleaf.Bucket, layer: str) -> list[laceleaf.Citation]:
    return [b.read(ref) for (refs,) in b.sql(f"SELECT cite FROM {layer}").fetchall() for ref in refs or []]


def _count_unions(node: Any) -> int:
    if isinstance(node, dict):
        own = int("anyOf" in node or "oneOf" in node or isinstance(node.get("type"), list))
        return own + sum(_count_unions(v) for v in node.values())
    if isinstance(node, list):
        return sum(_count_unions(v) for v in node)
    return 0


def _objects(node: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if node.get("type") == "object":
            out.append(node)
        for v in node.values():
            out.extend(_objects(v))
    elif isinstance(node, list):
        for v in node:
            out.extend(_objects(v))
    return out


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("flags", [(False, False), (True, True)])
def test_flat_shape_is_constant_as_fields_grow(multi: bool, flags: tuple[bool, bool]) -> None:
    reasoning, confidence = flags
    shapes = []
    for n in (1, 5, 40):
        model = create_model(f"M{n}", **{f"f{i}": (int | None, None) for i in range(n)})  # type: ignore[call-overload]
        rf = _response_format(model, include_page=True, include_bbox=True, multi=multi,
                              reasoning=reasoning, confidence=confidence)
        schema = rf["json_schema"]["schema"]
        assert _count_unions(schema) == 0
        assert "$defs" not in schema
        for obj in _objects(schema):
            assert obj["additionalProperties"] is False
            assert obj["required"] == list(obj["properties"])
        entry = (schema["properties"]["items"]["items"] if multi else schema)["properties"]["found"]["items"]
        assert entry["properties"]["field"]["enum"] == [f"f{i}" for i in range(n)]
        shapes.append(json.dumps({**entry, "properties": {**entry["properties"], "field": None}}, sort_keys=True))
        keys = list(entry["properties"])
        expected = ["field", *(["reasoning"] if reasoning else []), "quote", "value", "page", "bbox",
                    *(["confidence"] if confidence else [])]
        assert keys == expected
    assert len(set(shapes)) == 1


def test_decodes_zero_false_and_empty_list_as_values(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Count: 0. Paid: no. Tags: none. Total: 0.00. Name: Acme.")
    engines.append("ev_falsy")
    _engine("ev_falsy", [json.dumps({"found": [
        {"field": "total", "quote": "Total: 0.00", "value": "0.00"},
        {"field": "name", "quote": "Acme", "value": "Acme"},
        {"field": "count", "quote": "Count: 0", "value": "0"},
        {"field": "paid", "quote": "Paid: no", "value": "false"},
        {"field": "tags", "quote": "Tags: none", "value": "[]"},
    ]})])
    b["docs"].run(laceleaf_tools.extract(schema=Mixed, source="body", engine="ev_falsy"), into="out", strict=True)
    assert b.sql("SELECT name, count, paid, tags, total FROM out").fetchone() == ("Acme", 0, False, [], 0.0)
    # Citations follow the schema's field order, not the reply's.
    assert [c.label for c in _cites(b, "out")] == ["name", "count", "paid", "tags", "total"]


def test_text_values_stay_strings_and_typed_values_decode_json(b: laceleaf.Bucket, engines: list[str]) -> None:
    class Rec(BaseModel):
        code: str | None = None
        status: Literal["open", "closed"] | None = None
        tags: list[str] | None = None

    _rows(b, "Code 0042 is open; tags a and b.")
    engines.append("ev_types")
    _engine("ev_types", [{"found": [
        {"field": "code", "quote": "0042", "value": "0042"},
        {"field": "status", "quote": "open", "value": "open"},
        {"field": "tags", "quote": "tags a and b", "value": '["a", "b"]'},
    ]}])
    b["docs"].run(laceleaf_tools.extract(schema=Rec, source="body", engine="ev_types"), into="out", strict=True)
    assert b.sql("SELECT code, status, tags FROM out").fetchone() == ("0042", "open", ["a", "b"])


def test_missing_required_field_is_none_without_a_retry(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Acme Corp sent a letter.")
    seen: list[str] = []
    engines.append("ev_missing")
    _engine("ev_missing", [{"found": [{"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp"}]}], seen)
    b["docs"].run(laceleaf_tools.extract(schema=Required, source="body", engine="ev_missing"), into="out", strict=True)
    assert len(seen) == 1
    assert b.sql("SELECT vendor, amount FROM out").fetchone() == ("Acme Corp", None)
    assert [c.label for c in _cites(b, "out")] == ["vendor"]


class Three(BaseModel):
    vendor: str
    count: int
    city: str


def test_value_still_invalid_after_repair_is_none_with_the_error_and_siblings_kept(
    b: laceleaf.Bucket, engines: list[str],
) -> None:
    _rows(b, "Acme Corp shipped about forty crates to Dayton.")
    seen: list[str] = []
    reply = {"found": [
        {"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp"},
        {"field": "count", "quote": "about forty crates", "value": "about forty"},
        {"field": "city", "quote": "Dayton", "value": "Dayton"},
    ]}
    engines.append("ev_badval")
    _engine("ev_badval", [reply, reply], seen)
    b["docs"].run(laceleaf_tools.extract(schema=Three, source="body", engine="ev_badval"), into="out", strict=True)
    assert len(seen) == 2 and "found[1].value (count)" in seen[1]
    assert b.sql("SELECT vendor, count, city FROM out").fetchone() == ("Acme Corp", None, "Dayton")
    cites = {c.label: c for c in _cites(b, "out")}
    assert "integer" in cites["count"].meta["value_error"]
    assert cites["count"].meta["attempted_quote"] == "about forty crates"
    assert "value_error" not in (cites["vendor"].meta or {}) and "value_error" not in (cites["city"].meta or {})


def test_duplicate_field_entry_is_repaired_then_first_kept(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Acme Corp billed 400.00, then Beta LLC billed 9.00.")
    seen: list[str] = []
    dup = {"found": [
        {"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp"},
        {"field": "amount", "quote": "400.00", "value": "400.00"},
        {"field": "vendor", "quote": "Beta LLC", "value": "Beta LLC"},
    ]}
    engines.append("ev_dup")
    _engine("ev_dup", [dup, dup], seen)
    b["docs"].run(laceleaf_tools.extract(schema=Required, source="body", engine="ev_dup"), into="out", strict=True)
    assert len(seen) == 2
    assert "found[2].field" in seen[1] and "one entry per field" in seen[1]
    assert b.sql("SELECT vendor, amount FROM out").fetchone() == ("Acme Corp", 400.0)
    assert [(c.label, c.quote) for c in _cites(b, "out")] == [("vendor", "Acme Corp"), ("amount", "400.00")]


def test_bad_location_is_repaired_then_reported_while_siblings_survive(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    b.add_files("memos", [make_pdf(tmp_path / "memo.pdf", ["Vendor Acme Corp owes 400.00", "Page two"])])
    seen: list[str] = []
    bad = {"found": [
        {"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp", "page": 7, "bbox": []},
        {"field": "amount", "quote": "400.00", "value": "400.00", "page": 1, "bbox": [0.5, 0.5, 0.2, 0.2]},
    ]}
    engines.append("ev_loc")
    _engine("ev_loc", [bad, bad], seen)
    b["memos"].run(laceleaf_tools.extract(schema=Required, input_mode="pdf", engine="ev_loc"), into="out", strict=True)
    assert len(seen) == 2
    assert "found[0].page" in seen[1] and "found[1].bbox" in seen[1]
    assert b.sql("SELECT vendor, amount FROM out").fetchone() == ("Acme Corp", 400.0)
    by_label = {c.label: c for c in _cites(b, "out")}
    assert by_label["vendor"].page is None
    assert by_label["vendor"].meta["grounding"] == "unit"
    assert by_label["vendor"].meta["attempted_page"] == 7
    assert "page" in by_label["vendor"].meta["location_error"]
    assert by_label["amount"].page == 1
    assert by_label["amount"].meta["grounding"] == "page"
    assert by_label["amount"].meta["model_bbox"] == [0.5, 0.5, 0.2, 0.2]
    assert by_label["amount"].meta["attempted_quote"] == "400.00"


def test_multi_item_bad_location_keeps_other_items(b: laceleaf.Bucket, tmp_path: Path, engines: list[str]) -> None:
    class Line(BaseModel):
        payee: str | None = None

    b.add_files("ledgers", [make_pdf(tmp_path / "ledger.pdf", ["Acme 10.00 Beta 20.00 Gamma 30.00"])])
    reply = {"items": [
        {"found": [{"field": "payee", "quote": "Acme 10.00", "value": "Acme", "page": 1, "bbox": []}]},
        {"found": [{"field": "payee", "quote": "Beta", "value": "Beta", "page": 9, "bbox": []}]},
        {"found": [{"field": "payee", "quote": "Gamma", "value": "Gamma", "page": 1, "bbox": []}]},
    ]}
    engines.append("ev_multi")
    _engine("ev_multi", [reply, reply])
    b["ledgers"].run(laceleaf_tools.extract(schema=Line, multi=True, input_mode="pdf", engine="ev_multi"),
                     into="out", strict=True)
    rows = b.sql("SELECT payee, cite FROM out ORDER BY payee").fetchall()
    assert [r[0] for r in rows] == ["Acme", "Beta", "Gamma"]
    cites = {payee: b.read(refs[0]) for payee, refs in rows}
    assert {payee: c.meta["grounding"] for payee, c in cites.items()} == {
        "Acme": "text_match", "Beta": "unit", "Gamma": "text_match"}
    assert cites["Acme"].quote == "Acme"   # the longer quote is narrowed to the value


def test_invalid_confidence_becomes_none_without_a_retry(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Acme Corp billed 400.00.")
    seen: list[str] = []
    engines.append("ev_conf")
    _engine("ev_conf", [{"found": [
        {"field": "vendor", "reasoning": "named as biller", "quote": "Acme Corp", "value": "Acme Corp", "confidence": 0.9},
        {"field": "amount", "reasoning": "the amount billed", "quote": "400.00", "value": "400.00", "confidence": -0.1},
    ]}], seen)
    b["docs"].run(laceleaf_tools.extract(schema=Required, source="body", engine="ev_conf", reasoning=True, confidence=True),
                  into="out", strict=True)
    assert len(seen) == 1
    by_label = {c.label: c.meta for c in _cites(b, "out")}
    assert by_label["vendor"]["confidence"] == 0.9 and by_label["vendor"]["reasoning"] == "named as biller"
    assert by_label["amount"]["confidence"] is None and by_label["amount"]["reasoning"] == "the amount billed"


def test_reasoning_and_confidence_off_by_default(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Acme Corp billed 400.00.")
    prompts: list[str] = []
    formats: list[dict[str, Any]] = []

    def fn(system_prompt: str, user_content: Any, *, response_format: dict[str, Any]) -> Any:
        prompts.append(system_prompt)
        formats.append(response_format)
        return {"found": [{"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp",
                           "reasoning": "ignored", "confidence": 0.5}]}

    laceleaf_tools.register_extractor("ev_flags", fn, version="1")
    engines.append("ev_flags")
    b["docs"].run(laceleaf_tools.extract(schema=Required, source="body", engine="ev_flags"), into="flags_off", strict=True)
    b["docs"].run(laceleaf_tools.extract(schema=Required, source="body", engine="ev_flags", reasoning=True, confidence=True),
                  into="flags_on", strict=True)
    off_entry = formats[0]["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
    on_entry = formats[1]["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
    assert "reasoning" not in off_entry and "confidence" not in off_entry
    assert list(on_entry) == ["field", "reasoning", "quote", "value", "confidence"]
    assert "reasoning" not in prompts[0] and '"reasoning"' in prompts[1] and '"confidence"' in prompts[1]
    (off_cite,) = _cites(b, "flags_off")
    assert not ({"reasoning", "confidence"} & set(off_cite.meta or {}))
    (on_cite,) = _cites(b, "flags_on")
    assert on_cite.meta["reasoning"] == "ignored" and on_cite.meta["confidence"] == 0.5


def test_flags_must_be_bools() -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf_tools.extract(schema=Required, source="body", model="x/y", reasoning="yes")  # type: ignore[arg-type]
    assert exc.value.code == "invalid_argument"


def test_region_maps_crop_box_to_page_and_reports_a_bad_box_on_the_region(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str]
) -> None:
    class Two(BaseModel):
        vendor: str | None = None
        amount: str | None = None

    b.add_files("memos", [make_pdf(tmp_path / "memo.pdf", ["Vendor Acme Corp owes 400.00"])])
    seen: list[str] = []
    reply = {"found": [
        {"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp", "bbox": [0.0, 0.0, 0.5, 0.5]},
        {"field": "amount", "quote": "400.00", "value": "400.00", "bbox": [0.9, 0.9, 0.1, 0.1]},
    ]}
    engines.append("ev_region")
    _engine("ev_region", [reply, reply], seen)
    rows = b.run(laceleaf_tools.extract(schema=Two, engine="ev_region"), over=b.regions("memos", box=(0.5, 0.5, 1.0, 1.0)),
                 into="out", strict=True).rows()
    assert len(seen) == 2 and "found[1].bbox" in seen[1]
    assert (rows[0]["vendor"], rows[0]["amount"]) == ("Acme Corp", "400.00")
    by_label = {c.label: b.read(c.ref) for c in rows[0]["cite"]}
    assert by_label["vendor"].meta == {"grounding": "model_bbox"}
    assert by_label["vendor"].highlights()[0].rect == (0.5, 0.5, 0.75, 0.75)
    assert by_label["amount"].meta["grounding"] == "region"
    assert by_label["amount"].meta["model_bbox"] == [0.9, 0.9, 0.1, 0.1]
    assert by_label["amount"].highlights()[0].rect == (0.5, 0.5, 1.0, 1.0)


def test_repair_keeps_validated_siblings_and_only_takes_the_fields_it_was_asked_about(
    b: laceleaf.Bucket, engines: list[str],
) -> None:
    _rows(b, "Acme Corp shipped 40 crates to Dayton.")
    first = {"found": [
        {"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp"},
        {"field": "count", "quote": "40 crates", "value": "bad"},
        {"field": "city", "quote": "Dayton", "value": "Dayton"},
    ]}
    # The repair answers only the count, and also changes the vendor it was not asked about.
    repair = {"found": [
        {"field": "count", "quote": "40 crates", "value": "40"},
        {"field": "vendor", "quote": "shipped", "value": "Someone Else"},
    ]}
    engines.append("ev_merge")
    _engine("ev_merge", [first, repair])
    b["docs"].run(laceleaf_tools.extract(schema=Three, source="body", engine="ev_merge"), into="out", strict=True)
    assert b.sql("SELECT vendor, count, city FROM out").fetchone() == ("Acme Corp", 40, "Dayton")
    assert [(c.label, c.quote) for c in _cites(b, "out")] == [
        ("vendor", "Acme Corp"), ("count", "40"), ("city", "Dayton")]


class Counted(BaseModel):
    name: str
    count: int


def _item(name: str, count: Any) -> dict[str, Any]:
    return {"found": [{"field": "name", "quote": name, "value": name},
                      {"field": "count", "quote": str(count), "value": str(count)}]}


def test_multi_complete_reordered_repair_replaces_all_items(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Ann has 3. Bee has 7.")
    engines.append("ev_multi_reorder")
    _engine("ev_multi_reorder", [{"items": [_item("Ann", "three"), _item("Bee", "seven")]},
                                 {"items": [_item("Bee", 7), _item("Ann", 3)]}])
    b["docs"].run(laceleaf_tools.extract(schema=Counted, source="body", engine="ev_multi_reorder", multi=True),
                  into="out", strict=True)
    assert b.sql("SELECT name, count FROM out ORDER BY name").fetchall() == [("Ann", 3), ("Bee", 7)]


def test_multi_short_repair_keeps_both_original_people_with_value_errors(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Ann has 3. Bee has 7.")
    seen: list[str] = []
    engines.append("ev_multi_short")
    _engine("ev_multi_short", [{"items": [_item("Ann", "three"), _item("Bee", "seven")]}, {"items": [_item("Bee", 7)]}],
            seen)
    b["docs"].run(laceleaf_tools.extract(schema=Counted, source="body", engine="ev_multi_short", multi=True),
                  into="out", strict=True)
    assert "complete list" in seen[1]
    # Bee's count is never stored against Ann; both names come from the first reply.
    assert b.sql("SELECT name, count FROM out ORDER BY name").fetchall() == [("Ann", None), ("Bee", None)]
    errors = sorted(c.meta["attempted_quote"] for c in b["out"].citations() if (c.meta or {}).get("value_error"))
    assert errors == ["seven", "three"]


def test_multi_unusable_repair_keeps_the_first_items_with_value_errors(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Ann has 3. Bee has 7.")
    engines.append("ev_multi_keep")
    _engine("ev_multi_keep", [{"items": [_item("Ann", 3), _item("Bee", "seven")]}, {"items": "not a list"}])
    b["docs"].run(laceleaf_tools.extract(schema=Counted, source="body", engine="ev_multi_keep", multi=True),
                  into="out", strict=True)
    assert b.sql("SELECT name, count FROM out ORDER BY name").fetchall() == [("Ann", 3), ("Bee", None)]
    (err,) = [c for c in b["out"].citations() if (c.meta or {}).get("value_error")]
    assert err.label == "count" and err.meta["attempted_quote"] == "seven"


@pytest.mark.parametrize("page", [False, 0.0])
def test_row_page_zero_must_be_an_int(b: laceleaf.Bucket, engines: list[str], page: Any) -> None:
    b.add_table("pt", [{"id": 1, "file": "a.pdf", "page": 1, "text": "hello A"},
                       {"id": 2, "file": "a.pdf", "page": None, "text": "hello B"}], key="id")
    seen: list[str] = []
    engines.append("ev_bad_zero")
    _engine("ev_bad_zero", [{"found": [{"field": "vendor", "quote": "hello B", "value": "B", "page": p}]}
                            for p in (page, 0)], seen)
    b["pt"].per("file").run(laceleaf_tools.extract(schema=Finding, engine="ev_bad_zero", input="selection"),
                            into="out", strict=True)
    assert len(seen) == 2 and "found[0].page" in seen[1]
    (cite,) = b["out"].citations()
    assert cite.meta["grounding"] == "text_match" and b.read(cite.ref).unit_ref.endswith("2.0")


def test_rows_with_only_null_pages_repair_any_named_page(b: laceleaf.Bucket, engines: list[str]) -> None:
    b.add_table("pt", pa.table({"id": [1], "file": ["a.pdf"], "page": pa.array([None], type=pa.int64()),
                                "text": ["hello B"]}), key="id")
    seen: list[str] = []
    engines.append("ev_all_null")
    _engine("ev_all_null", [{"found": [{"field": "vendor", "quote": "hello B", "value": "B", "page": p}]}
                            for p in (99, 0)], seen)
    b["pt"].run(laceleaf_tools.extract(schema=Finding, engine="ev_all_null"), into="out", strict=True)
    assert len(seen) == 2 and "found[0].page" in seen[1]
    (cite,) = b["out"].citations()
    assert cite.meta["grounding"] == "text_match"


def _litellm_replies(monkeypatch: pytest.MonkeyPatch, replies: list[str]) -> list[dict[str, Any]]:
    import sys
    import types

    calls: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        msg = types.SimpleNamespace(content=replies.pop(0), refusal=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    return calls


def test_model_path_rejects_an_unrelated_object_and_accepts_an_empty_found_list(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _rows(b, "Acme Corp sent a letter.")
    calls = _litellm_replies(monkeypatch, ['{"oops": true}', '{"oops": true}', '{"found": []}'])
    tool = laceleaf_tools.extract(schema=Mixed, source="body", model="openai/gpt-4.1-mini", retries=1)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["docs"].run(tool, into="bad", strict=True)
    assert exc.value.code == "invalid_result" and len(calls) == 2
    res = b["docs"].run(laceleaf_tools.extract(schema=Mixed, source="body", model="openai/gpt-4.1-mini"), into="empty",
                        strict=True)
    assert res.summary.failed == 0 and len(calls) == 3
    assert b.sql("SELECT name, count, paid, tags, total FROM empty").fetchall() == [(None, None, None, None, None)]
    assert b["empty"].citations() == []


def test_custom_engine_requires_flat_reply(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Acme Corp sent 3 letters.")
    engines.append("ev_per_field")
    response = {"name": {"value": "Acme Corp", "quote": "Acme Corp"}, "count": 3}
    _engine("ev_per_field", [response, response])
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["docs"].run(laceleaf_tools.extract(schema=Mixed, source="body", engine="ev_per_field"), into="bad", strict=True)
    assert exc.value.code == "invalid_result"


def test_unresolved_page_in_a_page_selection_invents_no_page_evidence(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str],
) -> None:
    b.add_files("docs", [make_pdf(tmp_path / "a.pdf", ["Vendor: Acme Corp", "Amount 400.00"])])
    bad = {"found": [{"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp", "page": 9, "bbox": []},
                     {"field": "amount", "quote": "400.00", "value": "400.00", "page": 2, "bbox": []}]}
    engines.append("ev_sel_page")
    _engine("ev_sel_page", [bad, bad])
    b.pages("docs").per("file").run(
        laceleaf_tools.extract(schema=Required, engine="ev_sel_page", input="selection", input_mode="pdf"),
        into="out", strict=True)
    assert b.sql("SELECT vendor, amount FROM out").fetchone() == ("Acme Corp", 400.0)
    # A selection has no unit a tool can cite, so the unresolved vendor gets no citation at all.
    assert [(c.label, c.page) for c in b["out"].citations()] == [("amount", 2)]


def test_unresolved_page_on_a_single_row_cites_that_row_without_a_page(b: laceleaf.Bucket, engines: list[str]) -> None:
    b.add_table("pt", [{"id": 1, "file": "a.pdf", "page": 1, "text": "Vendor: Acme Corp"}], key="id")
    bad = {"found": [{"field": "vendor", "quote": "Beta LLC", "value": "Beta LLC", "page": 9}]}
    engines.append("ev_row_page")
    _engine("ev_row_page", [bad, bad])
    b["pt"].run(laceleaf_tools.extract(schema=Finding, engine="ev_row_page"), into="out", strict=True)
    (cite,) = b["out"].citations()
    assert cite.found_in == "pt" and cite.meta["grounding"] == "unit"
    assert cite.meta["attempted_page"] == 9 and cite.meta["attempted_quote"] == "Beta LLC"
    assert "page" in cite.meta["location_error"]


def test_row_value_error_without_a_quote_stays_inspectable(b: laceleaf.Bucket, engines: list[str]) -> None:
    _rows(b, "Acme Corp shipped some crates to Dayton.")
    reply = {"found": [{"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp"},
                       {"field": "count", "quote": "", "value": "some"},
                       {"field": "city", "quote": "Dayton", "value": "Dayton"}]}
    engines.append("ev_noquote")
    _engine("ev_noquote", [reply, reply])
    b["docs"].run(laceleaf_tools.extract(schema=Three, source="body", engine="ev_noquote"), into="out", strict=True)
    (count,) = [c for c in b["out"].citations() if c.label == "count"]
    assert count.found_in == "docs" and count.meta["grounding"] == "unit" and count.meta["value_error"]
    assert "attempted_quote" not in count.meta


@pytest.mark.parametrize("raw", [10**310, -(10**310), 2, float("inf"), float("nan"), True, "0.5", 1.5])
def test_confidence_out_of_range_or_not_a_number_is_none(raw: Any) -> None:
    from laceleaf_tools.extraction._evidence import _confidence

    assert _confidence(raw) is None


def test_confidence_in_range_is_kept() -> None:
    from laceleaf_tools.extraction._evidence import _confidence

    assert (_confidence(0), _confidence(1), _confidence(0.25)) == (0.0, 1.0, 0.25)


def test_multi_item_with_unrelated_keys_retries_then_fails(
    b: laceleaf.Bucket, engines: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _rows(b, "Ann has 3.")
    engines.append("ev_multi_wrong")
    _engine("ev_multi_wrong", [{"items": [{"wrong_key": 123}]}, {"items": [{"wrong_key": 123}]}])
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["docs"].run(laceleaf_tools.extract(schema=Counted, source="body", engine="ev_multi_wrong", multi=True),
                      into="custom", strict=True)
    assert exc.value.code == "invalid_result" and "items[0].found" in str(exc.value)
    calls = _litellm_replies(monkeypatch, ['{"items": [{"wrong_key": 123}]}'] * 2)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["docs"].run(laceleaf_tools.extract(schema=Counted, source="body", model="openai/gpt-4.1-mini", multi=True),
                      into="model", strict=True)
    assert exc.value.code == "invalid_result" and len(calls) == 2


def test_row_with_empty_quote_keeps_its_metadata(b: laceleaf.Bucket, engines: list[str]) -> None:
    b.add_table("pt", [{"id": 1, "file": "a.pdf", "page": 1, "text": "Acme shipped forty crates."}], key="id")
    reply = {"found": [{"field": "count", "quote": "", "value": "forty", "page": 99, "confidence": 0.4}]}
    engines.append("ev_row_empty")
    _engine("ev_row_empty", [reply, reply])
    b["pt"].run(laceleaf_tools.extract(schema=Three, engine="ev_row_empty", confidence=True), into="out", strict=True)
    (cite,) = b["out"].citations()
    assert cite.found_in == "pt" and cite.meta["grounding"] == "unit"
    assert cite.meta["attempted_page"] == 99 and cite.meta["value_error"] and cite.meta["confidence"] == 0.4


@pytest.mark.parametrize("mode", ["text", "images"])
def test_page_with_no_quote_keeps_value_error_and_flags(
    b: laceleaf.Bucket, tmp_path: Path, engines: list[str], mode: str,
) -> None:
    b.add_files("docs", [make_pdf(tmp_path / "a.pdf", ["Acme shipped forty crates."])])
    reply = {"found": [{"field": "count", "quote": "", "value": "forty", "reasoning": "spelled out",
                        "confidence": 0.3, "bbox": []}]}
    engines.append(f"ev_page_empty_{mode}")
    _engine(f"ev_page_empty_{mode}", [reply, reply])
    b.pages("docs").run(laceleaf_tools.extract(schema=Three, engine=f"ev_page_empty_{mode}", input_mode=mode,
                                            reasoning=True, confidence=True), into="out", strict=True)
    (cite,) = b["out"].citations()
    assert cite.page == 1 and cite.meta["value_error"]
    assert (cite.meta["reasoning"], cite.meta["confidence"]) == ("spelled out", 0.3)


def test_row_page_zero_matches_only_rows_without_a_page(b: laceleaf.Bucket, engines: list[str]) -> None:
    b.add_table("pt", [
        {"id": 1, "file": "a.pdf", "page": 1, "text": "Vendor: Acme Corp"},
        {"id": 2, "file": "a.pdf", "page": None, "text": "Cover note from Acme Corp"},
    ], key="id")
    engines.append("ev_zero")
    _engine("ev_zero", [{"found": [{"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp", "page": 0}]}])
    b["pt"].per("file").run(laceleaf_tools.extract(schema=Finding, engine="ev_zero", input="selection"),
                            into="out", strict=True)
    (cite,) = b["out"].citations()
    assert cite.meta["grounding"] == "text_match" and cite.quote == "Acme Corp" and cite.field == "text"
    assert b.read(cite.ref).unit_ref.endswith("2.0")


def test_page_zero_is_repaired_when_every_row_has_a_page(b: laceleaf.Bucket, engines: list[str]) -> None:
    b.add_table("pt", [{"id": 1, "file": "a.pdf", "page": 1, "text": "Vendor: Acme Corp"}], key="id")
    seen: list[str] = []
    engines.append("ev_zero_bad")
    _engine("ev_zero_bad", [{"found": [{"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp", "page": 0}]},
                            {"found": [{"field": "vendor", "quote": "Acme Corp", "value": "Acme Corp", "page": 1}]}],
            seen)
    b["pt"].run(laceleaf_tools.extract(schema=Finding, engine="ev_zero_bad"), into="out", strict=True)
    assert len(seen) == 2 and "found[0].page" in seen[1]
    (cite,) = b["out"].citations()
    assert cite.meta["grounding"] == "text_match"


@pytest.mark.parametrize("stored", [0, None, [1, 2], "2"])
def test_a_stored_row_page_that_is_not_a_positive_int_is_no_page(
    b: laceleaf.Bucket, engines: list[str], stored: Any,
) -> None:
    b.add_table("pt", [{"id": 1, "page": stored, "text": "Acme here"}], key="id")
    seen: list[str] = []
    engines.append("ev_stored_page")
    _engine("ev_stored_page", [{"found": [{"field": "vendor", "quote": "Acme", "value": "Acme", "page": 0}]}], seen)
    b["pt"].run(laceleaf_tools.extract(schema=Finding, source="text", engine="ev_stored_page"), into="out", strict=True)
    assert len(seen) == 1 and "--- PAGE" not in seen[0]
    (cite,) = b["out"].citations()
    assert cite.meta["grounding"] == "text_match" and cite.quote == "Acme"


@pytest.mark.parametrize("named", [2, True, 1.0, "1"])
def test_a_named_page_must_be_a_page_the_rows_show(
    b: laceleaf.Bucket, engines: list[str], named: Any,
) -> None:
    b.add_table("pt", [{"id": 1, "file": "a.pdf", "page": 1, "text": "Acme here"},
                       {"id": 2, "file": "a.pdf", "page": 0, "text": "Cover"}], key="id")
    seen: list[str] = []
    engines.append("ev_named_page")
    _engine("ev_named_page", [{"found": [{"field": "vendor", "quote": "Acme", "value": "Acme", "page": p}]}
                              for p in (named, 1)], seen)
    b["pt"].per("file").run(laceleaf_tools.extract(schema=Finding, engine="ev_named_page", input="selection"),
                            into="out", strict=True)
    assert len(seen) == 2 and "found[0].page" in seen[1]
    assert "--- PAGE 1 ---" in seen[0] and "--- PAGE 0 ---" not in seen[0]
    (cite,) = b["out"].citations()
    assert cite.meta["grounding"] == "text_match" and b.read(cite.ref).unit_ref.endswith("1.0")
