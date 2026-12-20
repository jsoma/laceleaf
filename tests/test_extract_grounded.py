"""Unit tests for `grounded: bool = True` on `laceleaf_tools.extract` and `laceleaf_tools.extraction._evidence`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from laceleaf.core.spec import fingerprint
from laceleaf_tools.extraction import _evidence
from laceleaf_tools.extraction.extract import _extract_spec, _extract_tool, _response_format
from tests.conftest import make_pdf


class Capital(BaseModel):
    capital: str | None = None


class CountryInfo(BaseModel):
    capital: str | None = None
    population_millions: float | None = None
    un_member_year: int | None = None
    landlocked: bool | None = None


@pytest.fixture
def engines() -> Any:
    names: list[str] = []
    yield names
    for name in names:
        laceleaf_tools.unregister_extractor(name)


@pytest.mark.parametrize("multi", [False, True])
def test_ungrounded_wire_schema_and_prompt_omit_location_fields(multi: bool) -> None:
    rf = _response_format(
        Capital,
        include_page=True,
        include_bbox=True,
        multi=multi,
        grounded=False,
    )
    schema = rf["json_schema"]["schema"]
    entry = (schema["properties"]["items"]["items"] if multi else schema)["properties"]["found"]["items"]
    props = entry["properties"]
    expected = ["field", "value"]
    assert list(props) == expected
    assert entry["required"] == expected
    assert entry["additionalProperties"] is False
    assert not ({"quote", "page", "bbox"} & set(props))

    spec = _extract_spec(
        Capital,
        "Use English names.",
        multi=multi,
        grounded=False,
    )
    prompt = spec.system_prompt(_evidence.Shape(page=True, bbox=True))
    assert "explicitly present" not in prompt.lower()
    assert "verbatim" not in prompt.lower()
    assert '"quote"' not in prompt
    assert '"page"' not in prompt
    assert '"bbox"' not in prompt
    assert "when a value repeats" not in prompt.lower()
    assert "general knowledge" in prompt.lower()
    assert "genuinely does not apply or cannot be determined" in prompt.lower()
    assert "Use English names." in prompt


def test_grounded_true_prompt_and_schema_unchanged() -> None:
    rf_default = _response_format(Capital, include_page=True, include_bbox=True)
    rf_true = _response_format(Capital, include_page=True, include_bbox=True, grounded=True)
    assert rf_default == rf_true
    entry = rf_true["json_schema"]["schema"]["properties"]["found"]["items"]
    assert list(entry["properties"]) == ["field", "quote", "value", "page", "bbox"]

    prompt = _extract_spec(Capital, "", grounded=True).system_prompt(_evidence.Shape(page=True, bbox=True))
    assert "explicitly present in the source" in prompt
    assert "Leave a field out of found when it is not explicitly present." in prompt
    assert "When a value repeats in the source" in prompt
    assert '"quote"' in prompt


def test_regression_17312_country_capital_grounded_vs_ungrounded(
    b: laceleaf.Bucket, engines: list[str],
) -> None:
    """#17312: row enrichment fills capital cleanly with grounded=False and zero not_located cites."""
    b.add_table("countries", [{"id": 1, "Country": "Afghanistan"}], key="id")

    empty_calls: list[dict[str, Any]] = []
    ungrounded_quote_calls: list[dict[str, Any]] = []
    enrich_calls: list[dict[str, Any]] = []

    def reply_empty(system_prompt: str, user_content: Any, *, response_format: Any = None) -> dict[str, Any]:
        empty_calls.append({"system": system_prompt, "user": user_content, "rf": response_format})
        return {"found": []}

    def reply_ungrounded_quote(system_prompt: str, user_content: Any, *, response_format: Any = None) -> dict[str, Any]:
        ungrounded_quote_calls.append({"system": system_prompt, "user": user_content, "rf": response_format})
        return {"found": [{"field": "capital", "value": "Kabul", "quote": "Kabul"}]}

    def reply_enrich(system_prompt: str, user_content: Any, *, response_format: Any = None) -> dict[str, Any]:
        enrich_calls.append({"system": system_prompt, "user": user_content, "rf": response_format})
        return {"found": [{"field": "capital", "value": "Kabul"}]}

    for name, fn in (
        ("g17312_empty", reply_empty),
        ("g17312_bad_quote", reply_ungrounded_quote),
        ("g17312_enrich", reply_enrich),
    ):
        engines.append(name)
        laceleaf_tools.register_extractor(name, fn, version="1")

    # 1. grounded=True with empty found -> capital=None, no citations
    b["countries"].run(
        laceleaf_tools.extract(schema=Capital, source="Country", engine="g17312_empty", grounded=True),
        into="grounded_empty",
        strict=True,
    )
    row_empty = b["grounded_empty"].rows()[0]
    assert row_empty["capital"] is None
    assert row_empty["cite"] is None
    assert b["grounded_empty"].citations() == []
    assert len(empty_calls) == 1

    # 2. grounded=True with ungrounded quote "Kabul" -> capital="Kabul", but citation is not_located
    b["countries"].run(
        laceleaf_tools.extract(schema=Capital, source="Country", engine="g17312_bad_quote", grounded=True),
        into="grounded_not_located",
        strict=True,
    )
    row_bad = b["grounded_not_located"].rows()[0]
    assert row_bad["capital"] == "Kabul"
    assert len(row_bad["cite"]) == 1
    assert row_bad["cite"][0].to_dict()["status"] == "not_located"
    assert row_bad["cite"][0].to_dict()["attempted_quote"] == "Kabul"

    # 3. grounded=False -> capital="Kabul", cite=[] at tool output / None in saved layer, zero not_located, zero retries
    b["countries"].run(
        laceleaf_tools.extract(schema=Capital, source="Country", engine="g17312_enrich", grounded=False),
        into="ungrounded_enriched",
        strict=True,
    )
    row_ok = b["ungrounded_enriched"].rows()[0]
    assert row_ok["capital"] == "Kabul"
    assert row_ok["cite"] is None
    assert b["ungrounded_enriched"].citations() == []
    assert len(enrich_calls) == 1
    rf_props = enrich_calls[0]["rf"]["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
    assert list(rf_props) == ["field", "value"]

    # Direct _extract_tool.fn check verifies _folder emits row["cite"] == []
    direct_results: list[dict[str, Any]] = []

    @laceleaf.tool(columns={"ok": bool})
    def probe(row: laceleaf.Row) -> dict[str, Any]:
        direct_results.append(
            _extract_tool.fn(
                row,
                schema=Capital,
                source="Country",
                engine="g17312_enrich",
                grounded=False,
            )
        )
        return {"ok": True}

    b["countries"].run(probe)
    assert direct_results == [{"capital": "Kabul", "cite": []}]


def test_ungrounded_choices_typed_fields_multi_and_source(
    b: laceleaf.Bucket, engines: list[str],
) -> None:
    b.add_table(
        "places",
        [{"id": 1, "Country": "Afghanistan", "note": "Central/South Asia"}],
        key="id",
    )

    typed_calls = 0

    def reply_typed(_sys: str, user: Any) -> dict[str, Any]:
        nonlocal typed_calls
        typed_calls += 1
        assert "Afghanistan" in str(user)
        assert "Central/South Asia" in str(user)
        return {
            "found": [
                {"field": "capital", "value": "Kabul"},
                {"field": "population_millions", "value": "41.1"},
                {"field": "un_member_year", "value": "1946"},
                {"field": "landlocked", "value": "true"},
                {"field": "region", "value": "Asia"},
            ]
        }

    multi_calls = 0

    def reply_multi(_sys: str, _user: Any) -> dict[str, Any]:
        nonlocal multi_calls
        multi_calls += 1
        return {
            "items": [
                {"found": [{"field": "city", "value": "Kabul"}, {"field": "rank", "value": "1"}]},
                {"found": [{"field": "city", "value": "Kandahar"}, {"field": "rank", "value": "2"}]},
            ]
        }

    engines.extend(["g_typed", "g_multi"])
    laceleaf_tools.register_extractor("g_typed", reply_typed, version="1")
    laceleaf_tools.register_extractor("g_multi", reply_multi, version="1")

    dict_schema = {
        "capital": str,
        "population_millions": float,
        "un_member_year": int,
        "landlocked": bool,
        "region": {"choices": ["Africa", "Americas", "Asia", "Europe", "Oceania"]},
    }
    b["places"].run(
        laceleaf_tools.extract(
            schema=dict_schema,
            source=["Country", "note"],
            engine="g_typed",
            grounded=False,
        ),
        into="enriched",
        strict=True,
    )
    row = b["enriched"].rows()[0]
    assert (row["capital"], row["population_millions"], row["un_member_year"], row["landlocked"], row["region"]) == (
        "Kabul", 41.1, 1946, True, "Asia",
    )
    assert row["cite"] is None
    assert b["enriched"].citations() == []
    assert typed_calls == 1

    b["places"].run(
        laceleaf_tools.extract(
            schema={"city": str, "rank": int},
            source="Country",
            multi=True,
            key="city",
            engine="g_multi",
            grounded=False,
        ),
        into="cities",
        strict=True,
    )
    city_rows = sorted(b["cities"].rows(), key=lambda r: r["rank"])
    assert [(r["city"], r["rank"], r["cite"]) for r in city_rows] == [
        ("Kabul", 1, None),
        ("Kandahar", 2, None),
    ]
    assert b["cities"].citations() == []
    assert multi_calls == 1


def test_ungrounded_still_repairs_invalid_values_but_ignores_bogus_locations(
    b: laceleaf.Bucket, engines: list[str], tmp_path: Path,
) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", ["Page one", "Page two"])
    b.add_files("docs", [pdf])

    # Even if the model includes bogus page/bbox/quote keys on a multi-page PDF, ungrounded ignores them (no retry).
    pdf_calls = 0

    def reply_pdf(system_prompt: str, _user: Any, *, response_format: Any = None) -> dict[str, Any]:
        nonlocal pdf_calls
        pdf_calls += 1
        assert "report the page number" not in system_prompt.lower()
        rf_props = response_format["json_schema"]["schema"]["properties"]["found"]["items"]["properties"]
        assert list(rf_props) == ["field", "value"]
        return {
            "found": [
                {"field": "capital", "value": "Kabul", "quote": "not in pdf", "page": 999, "bbox": [9, 9, 9, 9]},
            ]
        }

    # Invalid value (not in choices) STILL triggers schema validation repair.
    b.add_table("items", [{"id": 1, "Country": "Afghanistan"}], key="id")
    repair_replies = [
        {"found": [{"field": "region", "value": "Atlantis"}]},
        {"found": [{"field": "region", "value": "Asia"}]},
    ]
    repair_calls = 0

    def reply_repair(_sys: str, _user: Any) -> dict[str, Any]:
        nonlocal repair_calls
        repair_calls += 1
        return repair_replies.pop(0)

    engines.extend(["g_pdf_bogus", "g_val_repair"])
    laceleaf_tools.register_extractor("g_pdf_bogus", reply_pdf, version="1")
    laceleaf_tools.register_extractor("g_val_repair", reply_repair, version="1")

    b["docs"].run(
        laceleaf_tools.extract(schema=Capital, input_mode="images", engine="g_pdf_bogus", grounded=False),
        into="pdf_out",
        strict=True,
    )
    assert pdf_calls == 1
    assert b["pdf_out"].rows()[0]["capital"] == "Kabul"
    assert b["pdf_out"].rows()[0]["cite"] is None
    assert b["pdf_out"].citations() == []

    b["items"].run(
        laceleaf_tools.extract(
            schema={"region": {"choices": ["Africa", "Asia", "Europe"]}},
            source="Country",
            engine="g_val_repair",
            retries=1,
            grounded=False,
        ),
        into="repaired",
        strict=True,
    )
    assert repair_calls == 2
    assert b["repaired"].rows()[0]["region"] == "Asia"
    assert b["repaired"].rows()[0]["cite"] is None


@pytest.mark.parametrize("flag_kwargs", [{"reasoning": True}, {"confidence": True}, {"reasoning": True, "confidence": True}])
def test_ungrounded_rejects_citation_metadata_flags(flag_kwargs: dict[str, bool]) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf_tools.extract(schema=Capital, model="openai/gpt-4.1-mini", grounded=False, **flag_kwargs)
    assert exc.value.code == "invalid_argument"
    assert "grounded=True" in str(exc.value)

    with pytest.raises(laceleaf.LaceleafError) as exc2:
        _extract_tool.fn(None, schema=Capital, source="Country", grounded=False, **flag_kwargs)  # type: ignore[arg-type]
    assert exc2.value.code == "invalid_argument"


def test_ungrounded_value_error_emits_no_located_citation(
    b: laceleaf.Bucket, engines: list[str],
) -> None:
    """Even after retries exhaust on an invalid value, grounded=False never emits a located citation."""
    b.add_table("countries", [{"id": 1, "Country": "Afghanistan"}], key="id")

    def always_bad(_sys: str, _user: Any) -> dict[str, Any]:
        return {"found": [{"field": "region", "value": "NotARegion"}]}

    engines.append("g_bad_val")
    laceleaf_tools.register_extractor("g_bad_val", always_bad, version="1")

    b["countries"].run(
        laceleaf_tools.extract(
            schema={"region": {"choices": ["Asia", "Europe"]}},
            source="Country",
            engine="g_bad_val",
            retries=0,
            grounded=False,
        ),
        into="bad_val",
        strict=True,
    )
    row = b["bad_val"].rows()[0]
    assert row["region"] is None
    assert row["cite"] is None


def test_grounded_default_preserves_8bb36ac_settings_keys() -> None:
    t_default = laceleaf_tools.extract(schema=Capital, model="openai/gpt-4.1-mini")
    t_true = laceleaf_tools.extract(schema=Capital, model="openai/gpt-4.1-mini", grounded=True)
    t_false = laceleaf_tools.extract(schema=Capital, model="openai/gpt-4.1-mini", grounded=False)
    assert "grounded" not in t_default.settings
    assert "grounded" not in t_true.settings
    assert t_false.settings["grounded"] is False
    assert fingerprint(t_default.settings) == fingerprint(t_true.settings)
    assert fingerprint(t_true.settings) != fingerprint(t_false.settings)


@pytest.mark.parametrize("bad_value", ["false", "true", 0, 1, None, []])
def test_grounded_validation_rejects_non_bool(bad_value: Any) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf_tools.extract(schema=Capital, model="openai/gpt-4.1-mini", grounded=bad_value)  # type: ignore[arg-type]
    assert exc.value.code == "invalid_argument"
    assert "grounded" in str(exc.value)

    with pytest.raises(laceleaf.LaceleafError) as exc2:
        _extract_tool.fn(None, schema=Capital, source="Country", grounded=bad_value)  # type: ignore[arg-type]
    assert exc2.value.code == "invalid_argument"
    assert "grounded" in str(exc2.value)


def test_grounded_flag_separates_tool_fingerprint_and_run_cache(
    b: laceleaf.Bucket, engines: list[str],
) -> None:
    b.add_table("countries", [{"id": 1, "Country": "Afghanistan"}], key="id")

    calls: list[bool] = []

    def reply(system_prompt: str, _user: Any) -> dict[str, Any]:
        is_grounded = "explicitly present" in system_prompt
        calls.append(is_grounded)
        if is_grounded:
            return {"found": []}
        return {"found": [{"field": "capital", "value": "Kabul"}]}

    engines.append("g_cache")
    laceleaf_tools.register_extractor("g_cache", reply, version="1")

    t_default = laceleaf_tools.extract(schema=Capital, source="Country", engine="g_cache")
    t_true = laceleaf_tools.extract(schema=Capital, source="Country", engine="g_cache", grounded=True)
    t_false = laceleaf_tools.extract(schema=Capital, source="Country", engine="g_cache", grounded=False)

    assert t_default.settings is not None and t_true.settings is not None and t_false.settings is not None
    assert "grounded" not in t_default.settings
    assert "grounded" not in t_true.settings
    assert t_false.settings["grounded"] is False
    assert fingerprint(t_default.settings) == fingerprint(t_true.settings)
    assert fingerprint(t_true.settings) != fingerprint(t_false.settings)

    # Run with default (grounded=True): cache populated.
    b["countries"].run(t_default, into="capitals", strict=True)
    assert b["capitals"].rows()[0]["capital"] is None
    assert calls == [True]

    # Explicit grounded=True hits cache (0 reruns).
    plan_same = b.plan(t_true, over="countries", into="capitals")
    assert plan_same.to_run == 0
    assert plan_same.rerun == {}

    # Switching to grounded=False invalidates cache with settings changed.
    plan_switched = b.plan(t_false, over="countries", into="capitals")
    assert plan_switched.rerun == {"settings changed": 1}

    b["countries"].run(t_false, into="capitals", strict=True)
    assert b["capitals"].rows()[0]["capital"] == "Kabul"
    assert b["capitals"].rows()[0]["cite"] is None
    assert calls == [True, False]
