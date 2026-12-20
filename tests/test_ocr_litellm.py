"""`ocr_pages(engine="litellm:<model>")` reads pages with a LiteLLM vision model, no registration step; line boxes
come back in the coordinate dialect declared for the model family."""
from __future__ import annotations

import base64
import importlib
import io
import json
from pathlib import Path
from typing import Any

import litellm
import pytest
from conftest import make_pdf
from PIL import Image

import laceleaf
import laceleaf_tools
from laceleaf.ui import citation_url, dispatch

_ocr = importlib.import_module("laceleaf_tools.pdfs.ocr")

MODEL = "gemini/gemini-test-vision"
ENGINE = f"litellm:{MODEL}"
TEXT = "NOTICE OF HEARING\nThe water main hearing is on Tuesday."


@pytest.fixture(autouse=True)
def _forget_litellm_engines():  # type: ignore[no-untyped-def]
    yield
    for name in laceleaf_tools.ocr_engines():
        if name.startswith("litellm:"):
            laceleaf_tools.unregister_ocr_engine(name)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {
            "choices": [{"message": {"content": f"```text\n{TEXT}\n```"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 30, "cost": 0.0004},
        }

    monkeypatch.setattr(litellm, "completion", completion)
    return seen


@pytest.fixture
def scan(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    src = tmp_path / "drop"
    src.mkdir()
    make_pdf(src / "scan.pdf", [""])
    b.add_files("files", str(src / "*.pdf"), root=str(src))
    return b


def test_litellm_engine_sends_the_page_image_and_a_plain_text_reply_is_stored_without_boxes(
    scan: laceleaf.Bucket, calls: list[dict[str, Any]],
) -> None:
    b = scan
    summary = b.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE, dpi=400), into="ocr_text", strict=True).summary

    (call,) = calls
    assert call["model"] == MODEL
    (message,) = call["messages"]
    text_part, image_part = message["content"]
    assert text_part["type"] == "text" and "reading order" in text_part["text"]
    assert image_part["type"] == "image_url"
    url = image_part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    sent = Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2])))
    assert max(sent.size) > 2048   # sent at the size it renders (400 dpi), with no cap of our own
    assert summary.usage[MODEL]["tokens_in"] == 1200

    (row,) = b["ocr_text"].rows()
    assert (row["method"], row["text"]) == (f"ocr:{ENGINE}", TEXT)   # outer fence stripped
    assert (row["lines"], row["words"]) == ([], [])
    assert {r["text"] for r in b["ocr_text"].search("hearing").rows()} == {TEXT}

    cite = b.cite(row["input_unit_ref"], quote="water main")
    as_dict = cite.to_dict(highlights=True)
    assert (as_dict["status"], as_dict["quote"], as_dict["highlights"]) == ("located", "water main", [])
    assert dispatch(b, "GET", citation_url(cite.ref)).status == 200  # type: ignore[union-attr]


def test_read_pages_takes_a_litellm_engine_with_colons_in_the_model(
    scan: laceleaf.Bucket, calls: list[dict[str, Any]],
) -> None:
    laceleaf_tools.read_pages(scan, ocr="litellm:ollama/llava:13b")
    assert [c["model"] for c in calls] == ["ollama/llava:13b"]
    (row,) = scan["page_text"].rows()
    assert (row["method"], row["text"]) == ("ocr:litellm:ollama/llava:13b", TEXT)


def test_model_name_is_part_of_the_engine_identity(scan: laceleaf.Bucket, calls: list[dict[str, Any]]) -> None:
    other = "litellm:anthropic/claude-test"
    tag_a = _ocr._REGISTRY.version_tag("v", {"engine": ENGINE}, default="rapidocr")
    tag_b = _ocr._REGISTRY.version_tag("v", {"engine": other}, default="rapidocr")
    assert tag_a != tag_b and MODEL in tag_a

    pages = scan.pages("files")
    pages.run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
    pages.run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
    assert len(calls) == 1   # same model: the saved row is reused
    pages.run(laceleaf_tools.ocr_pages(engine=other), into="ocr_text", strict=True)
    assert [c["model"] for c in calls] == [MODEL, "anthropic/claude-test"]


def test_unknown_provider_is_a_clear_error_before_any_call(scan: laceleaf.Bucket, calls: list[dict[str, Any]]) -> None:
    with pytest.raises(laceleaf.LaceleafError, match="does not know the provider") as exc:
        laceleaf_tools.ocr_pages(engine="litellm:nosuchprovider/some-model")
    assert exc.value.code == "invalid_argument"
    assert calls == []


def test_provider_failure_is_a_laceleaf_error(scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    def completion(**_kwargs: Any) -> Any:
        raise litellm.AuthenticationError("bad key", llm_provider="gemini", model=MODEL)

    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(laceleaf.LaceleafError, match="bad key") as exc:
        scan.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
    assert exc.value.code == "tool_error"


def test_plan_counts_litellm_ocr_as_paid_and_local_ocr_as_free(scan: laceleaf.Bucket) -> None:
    pages = scan.pages("files")
    assert laceleaf_tools.ocr_pages(engine=ENGINE).paid is True
    assert laceleaf_tools.ocr_pages().paid is False
    assert pages.plan(laceleaf_tools.ocr_pages(engine=ENGINE), into="hosted").paid_calls == 1
    assert pages.plan(laceleaf_tools.ocr_pages(), into="local").paid_calls == 0


def test_paid_may_be_a_function_of_settings() -> None:
    @laceleaf.tool(paid=lambda settings: settings.get("model") == "hosted")
    def maybe_paid(unit, *, model="local"):  # type: ignore[no-untyped-def]
        return []

    assert maybe_paid(model="hosted").paid is True
    assert maybe_paid().paid is False
    with pytest.raises(laceleaf.LaceleafError, match="paid must be"):
        laceleaf.tool(paid="yes")  # type: ignore[arg-type]


def test_a_refusal_fails_the_page_instead_of_saving_empty_text(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    def completion(**_kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": None, "refusal": "I can't help with that."}, "finish_reason": "stop"}]}

    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(laceleaf.LaceleafError, match="refused"):
        scan.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)


def _reply(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1500, "completion_tokens": 90},
    }


def _fake(monkeypatch: pytest.MonkeyPatch, content: str) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return _reply(content)

    monkeypatch.setattr(litellm, "completion", completion)
    return seen


def _sent_image(call: dict[str, Any]) -> tuple[Image.Image, dict[str, Any], str]:
    text_part, image_part = call["messages"][0]["content"]
    url = image_part["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))), image_part["image_url"], text_part["text"]


def _ocr_row(b: laceleaf.Bucket, engine: str) -> dict[str, Any]:
    b.pages("files").run(laceleaf_tools.ocr_pages(engine=engine, dpi=400), into="ocr_text", strict=True)
    (row,) = b["ocr_text"].rows()
    return row


def _boxes(row: dict[str, Any]) -> list[tuple[str, tuple[float, ...]]]:
    return [(ln["text"], tuple(round(ln[k], 3) for k in ("x0", "y0", "x1", "y1"))) for ln in row["lines"]]


def test_gemini_lines_come_back_with_boxes_and_cites_get_highlights(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {"lines": [
        {"text": "NOTICE OF HEARING", "box_2d": [100, 120, 140, 600]},   # [ymin, xmin, ymax, xmax] per mille
        {"text": "The water main hearing is on Tuesday.", "box_2d": [200, 100, 240, 900]},
    ]}
    calls = _fake(monkeypatch, f"```json\n{json.dumps(reply)}\n```")
    row = _ocr_row(scan, ENGINE)

    (call,) = calls
    schema = call["response_format"]["response_schema"]
    assert call["response_format"]["type"] == "json_object"
    assert set(schema["properties"]["lines"]["items"]["properties"]) == {"text", "box_2d"}
    sent, image_url, prompt = _sent_image(call)
    assert max(sent.size) > 2048 and "detail" not in image_url
    assert f"{sent.width} by {sent.height} pixels" in prompt and "[y_min, x_min, y_max, x_max]" in prompt

    assert row["text"] == TEXT
    assert _boxes(row) == [
        ("NOTICE OF HEARING", (0.12, 0.1, 0.6, 0.14)),
        ("The water main hearing is on Tuesday.", (0.1, 0.2, 0.9, 0.24)),
    ]
    (hl,) = scan.cite(row["input_unit_ref"], quote="water main").highlights()
    assert hl.rect == pytest.approx((0.1, 0.2, 0.9, 0.24), abs=1e-3)   # the line holding the quote


def test_claude_pixel_boxes_are_read_in_the_resized_image_sent(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A 400 dpi letter page is 3400x4400; Claude 4.7+ takes at most 2576 px and 4784 28-px tiles: 1688x2184 (4758).
    w, h = 1688, 2184
    reply = {"lines": [
        {"text": "NOTICE OF HEARING", "bbox_pixels_xyxy": [0.1 * w, 0.1 * h, 0.6 * w, 0.14 * h]},
        {"label": "The water main hearing is on Tuesday.", "bbox_pixels_xyxy": [0.1 * w, 0.2 * h, 0.9 * w, 0.24 * h]},
    ]}
    calls = _fake(monkeypatch, json.dumps(reply))
    row = _ocr_row(scan, "litellm:anthropic/claude-haiku-5-5")

    (call,) = calls
    sent, _, prompt = _sent_image(call)
    assert sent.size == (w, h) and f"{w} by {h} pixels" in prompt
    assert call["response_format"]["type"] == "json_schema"
    assert "bbox_pixels_xyxy" in call["response_format"]["json_schema"]["schema"]["properties"]["lines"]["items"]["required"]
    assert _boxes(row) == [
        ("NOTICE OF HEARING", (0.1, 0.1, 0.6, 0.14)),
        ("The water main hearing is on Tuesday.", (0.1, 0.2, 0.9, 0.24)),
    ]


def test_unknown_family_uses_the_generic_xyxy_per_mille_field(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {"lines": [{"text": "NOTICE OF HEARING", "bbox_xyxy_1000": [120, 100, 600, 140]}]}
    calls = _fake(monkeypatch, json.dumps(reply))
    row = _ocr_row(scan, "litellm:ollama/llava:13b")

    (call,) = calls
    assert "response_format" not in call   # LiteLLM reports no schema support: the prompt asks for the JSON
    assert '"bbox_xyxy_1000"' in _sent_image(call)[2]
    assert _boxes(row) == [("NOTICE OF HEARING", (0.12, 0.1, 0.6, 0.14))]


@pytest.mark.parametrize("bad", [None, [1, 2, 3], [100, 120, 100, 600], [100, 120, 140, 1200], ["a", 0, 1, 2]])
def test_one_bad_box_makes_the_whole_page_text_only(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch, bad: Any,
) -> None:
    second: dict[str, Any] = {"text": "The water main hearing is on Tuesday."}
    if bad is not None:
        second["box_2d"] = bad
    reply = {"lines": [{"text": "NOTICE OF HEARING", "box_2d": [100, 120, 140, 600]}, second]}
    _fake(monkeypatch, json.dumps(reply))
    row = _ocr_row(scan, ENGINE)
    assert (row["text"], row["lines"]) == (TEXT, [])
    assert scan.cite(row["input_unit_ref"], quote="water main").to_dict(highlights=True)["highlights"] == []


def test_an_empty_lines_list_is_an_empty_page(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake(monkeypatch, '{"lines": []}')
    assert _ocr_row(scan, ENGINE)["text"] == ""


def test_a_reply_that_is_not_json_is_stored_as_plain_text(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake(monkeypatch, f"Here it is:\n{TEXT}")
    row = _ocr_row(scan, ENGINE)
    assert (row["text"], row["lines"]) == (f"Here it is:\n{TEXT}", [])


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["NOTICE", "Hearing Tuesday"], "NOTICE\nHearing Tuesday"),
        ([{"text": "NOTICE", "box_2d": [100, 100, 150, 600]}, "Hearing Tuesday"], "NOTICE\nHearing Tuesday"),
    ],
)
def test_bare_string_lines_are_kept_in_order_without_boxes(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch, lines: list[Any], expected: str
) -> None:
    def completion(**_kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": json.dumps({"lines": lines})}, "finish_reason": "stop"}]}

    monkeypatch.setattr(litellm, "completion", completion)
    scan.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
    (row,) = scan["ocr_text"].rows()
    assert row["text"] == expected
    assert row["lines"] == []


def test_unrecognizable_lines_fail_the_page_instead_of_saving_blank_text(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    def completion(**_kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": json.dumps({"lines": [{"words": "NOTICE"}]})}, "finish_reason": "stop"}]}

    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(laceleaf.LaceleafError, match="no text or label"):
        scan.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)


def test_a_box_that_rounds_to_zero_height_makes_the_page_text_only(
    scan: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = [{"text": "NOTICE", "box_2d": [100.0, 120.0, 100.004, 600.0]}]

    def completion(**_kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": json.dumps({"lines": lines})}, "finish_reason": "stop"}]}

    monkeypatch.setattr(litellm, "completion", completion)
    scan.pages("files").run(laceleaf_tools.ocr_pages(engine=ENGINE), into="ocr_text", strict=True)
    (row,) = scan["ocr_text"].rows()
    assert (row["text"], row["lines"]) == ("NOTICE", [])
