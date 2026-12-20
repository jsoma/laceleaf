"""`Template(..., prev=b["recipe"])`: a template reads another recipe's rows through `define()` and `refresh()`, and a
handle the recipe may not read is refused when it is defined."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import found_fields
from pydantic import BaseModel

import laceleaf
import laceleaf_tools


@laceleaf.tool(columns={"tag": str}, version=1)
def tag_alert_v1(row: laceleaf.Row) -> dict[str, Any]:
    return {"tag": f"v1:{row['text']}"}


@laceleaf.tool(columns={"tag": str}, version=2)
def tag_alert_v2(row: laceleaf.Row) -> dict[str, Any]:
    return {"tag": f"v2:{row['text']}"}


class AlertOut(BaseModel):
    summary: str


@laceleaf.tool(columns={"tag": str})
def tag_file(file: laceleaf.File) -> dict[str, str]:
    return {"tag": file.file}


def test_define_and_refresh_template_with_recipe_handle(b: laceleaf.Bucket) -> None:
    b.add_table("feed", pa.table({"id": [1, 2], "text": ["bridge leak", "pump fault"]}), key="id")
    b.define("alerts_plain", tag_alert_v1, over="feed")

    seen_prompts: list[str] = []

    def ext_backend(system_prompt: str, user_content: str) -> dict[str, Any]:
        seen_prompts.append(user_content)
        return found_fields({"summary": {"value": user_content.strip(), "quote": None}})

    laceleaf_tools.register_extractor("test_tpl_ext", ext_backend, version="1")
    try:
        tpl = laceleaf_tools.Template(
            "Item: {{ text }} | Prev: {% for p in prev | sort(attribute='tag') %}{{ p.tag }};{% endfor %}",
            prev=b["alerts_plain"],
        )
        b.define(
            "alerts_v2",
            laceleaf_tools.extract(schema=AlertOut, source=tpl, engine="test_tpl_ext"),
            over="feed",
        )

        p1 = b.plan()
        assert p1["alerts_plain"].state == "planned" and p1["alerts_plain"].to_run == 2
        assert p1["alerts_v2"].state == "pending" and p1["alerts_v2"].pending == "alerts_plain"

        b.refresh("alerts_v2")
        assert len(seen_prompts) == 2
        rows = sorted(r[0] for r in b.sql("SELECT summary FROM alerts_v2").fetchall())
        assert rows == [
            "Item: bridge leak | Prev: v1:bridge leak;v1:pump fault;",
            "Item: pump fault | Prev: v1:bridge leak;v1:pump fault;",
        ]

        p2 = b.plan()
        assert p2["alerts_plain"].reused == 2 and p2["alerts_v2"].reused == 2

        # Redefining upstream alerts_plain invalidates alerts_v2 cleanly
        b.define("alerts_plain", tag_alert_v2, over="feed")
        p3 = b.plan()
        assert p3["alerts_plain"].to_run == 2
        assert p3["alerts_v2"].state == "pending" and p3["alerts_v2"].pending == "alerts_plain"

        b.refresh("alerts_v2")
        rows2 = sorted(r[0] for r in b.sql("SELECT summary FROM alerts_v2").fetchall())
        assert rows2 == [
            "Item: bridge leak | Prev: v2:bridge leak;v2:pump fault;",
            "Item: pump fault | Prev: v2:bridge leak;v2:pump fault;",
        ]
    finally:
        laceleaf_tools.unregister_extractor("test_tpl_ext")


def test_define_template_with_project_recipe_table_and_using_tool(b: laceleaf.Bucket) -> None:
    b.add_table("feed", pa.table({"id": [1, 2], "text": ["alpha", "beta"]}), key="id")
    b.add_table("notes", pa.table({"id": [1], "memo": ["note-1"]}), key="id")

    def ext_backend(system_prompt: str, user_content: str) -> dict[str, Any]:
        return found_fields({"summary": {"value": user_content.strip(), "quote": None}})

    @laceleaf.tool(columns={"combined": str})
    def combine_per_unit(row: laceleaf.Row, *, source: laceleaf_tools.Template) -> dict[str, str]:
        prev_rows = row.using[source.layers["prev"]]
        return {"combined": f"{row['text']}=>{prev_rows[0]['tag']}"}

    laceleaf_tools.register_extractor("test_tpl_ext", ext_backend, version="1")
    try:
        desk = b.project("desk")
        desk.define("alerts_plain", tag_alert_v1, over="feed")
        desk.define(
            "alerts_v2",
            laceleaf_tools.extract(
                schema=AlertOut,
                source=laceleaf_tools.Template(
                    "{{ text }}|{% for p in prev | sort(attribute='tag') %}{{ p.tag }},{% endfor %}|{% for n in notes %}{{ n.memo }}{% endfor %}",
                    prev=desk["alerts_plain"],
                    notes=b["notes"],
                ),
                engine="test_tpl_ext",
            ),
            over="feed",
        )
        desk.define(
            "per_unit",
            combine_per_unit(source=laceleaf_tools.Template("{{ text }}", prev=desk["alerts_plain"])),
            over="feed",
        )
        desk.refresh()
        assert sorted(r[0] for r in desk.sql("SELECT summary FROM alerts_v2").fetchall()) == [
            "alpha|v1:alpha,v1:beta,|note-1",
            "beta|v1:alpha,v1:beta,|note-1",
        ]
        assert sorted(r[0] for r in desk.sql("SELECT combined FROM per_unit").fetchall()) == [
            "alpha=>v1:alpha",
            "beta=>v1:beta",
        ]

        # Updating table referenced via Template invalidates desk.alerts_v2
        b.add_table("notes", pa.table({"id": [1], "memo": ["note-2"]}), key="id")
        assert desk.plan()["desk.alerts_v2"].to_run == 2
        desk.refresh("alerts_v2")
        assert sorted(r[0] for r in desk.sql("SELECT summary FROM alerts_v2").fetchall()) == [
            "alpha|v1:alpha,v1:beta,|note-2",
            "beta|v1:alpha,v1:beta,|note-2",
        ]
    finally:
        laceleaf_tools.unregister_extractor("test_tpl_ext")


@pytest.fixture
def extract_from(request: pytest.FixtureRequest) -> Any:
    """Build an extract tool whose template reads the rows of the handle it is given."""
    def backend(system_prompt: str, user_content: str) -> dict[str, Any]:
        return found_fields({"summary": {"value": "ok", "quote": None}})

    laceleaf_tools.register_extractor("test_tpl_ext", backend, version="1")
    request.addfinalizer(lambda: laceleaf_tools.unregister_extractor("test_tpl_ext"))

    def extract(prev: Any) -> Any:
        return laceleaf_tools.extract(
            schema=AlertOut, source=laceleaf_tools.Template("{{ text }}", prev=prev), engine="test_tpl_ext")

    return extract


def test_define_refuses_a_filtered_projected_or_foreign_recipe_handle(
    b: laceleaf.Bucket, tmp_path: Path, extract_from: Any
) -> None:
    b.add_table("feed", pa.table({"id": [1], "text": ["hello"]}), key="id")
    b.define("alerts_plain", tag_alert_v1, over="feed")
    alice, bob = b.project("alice"), b.project("bob")
    alice.define("only_alice", tag_alert_v1, over="feed")

    with laceleaf.open(tmp_path / "other", create=True) as other_b:
        other_b.add_table("feed", pa.table({"id": [1], "text": ["hi"]}), key="id")
        other_b.define("alerts_plain", tag_alert_v1, over="feed")
        for project, prev in (
            (b, b["alerts_plain"].filter("tag = 'x'")),
            (b, b["alerts_plain"].project("tag")),
            (bob, alice["only_alice"]),       # another project's recipe
            (b, other_b["alerts_plain"]),     # another bucket's recipe
        ):
            with pytest.raises(laceleaf.LaceleafError) as exc:
                project.define("bad", extract_from(prev), over="feed")
            assert exc.value.code == "invalid_argument"
    assert set(b.plan()) == {"alerts_plain", "alice.only_alice"}   # nothing refused was defined

    # run() reads saved layers only, so its refusal points at define()
    with pytest.raises(laceleaf.LaceleafError, match=r"define\(\)") as exc:
        b["feed"].run(extract_from(b["alerts_plain"]), into="bad_run")
    assert exc.value.code == "invalid_argument"


def test_define_refuses_a_same_named_handle_of_another_project(
    b: laceleaf.Bucket, tmp_path: Path, extract_from: Any
) -> None:
    """Two projects defining the same recipe share its layer, but one's handle is still refused in the other."""
    (tmp_path / "alice.txt").write_text("alice body")
    (tmp_path / "bob.txt").write_text("bob body")
    b.add_files("files", [tmp_path / "alice.txt", tmp_path / "bob.txt"])
    alice = b.project("alice", files="SELECT file FROM files WHERE file = 'alice.txt'")
    bob = b.project("bob", files="SELECT file FROM files WHERE file = 'bob.txt'")
    for project in (alice, bob):
        project.define("tags", tag_file, over="files")
    b.refresh()
    assert alice.default("tags") == bob.default("tags")
    assert alice["tags"].project("tag").fetchall() == [("alice.txt",)]
    assert bob["tags"].project("tag").fetchall() == [("bob.txt",)]

    u_alice, u_bob = b.project("u_alice"), b.project("u_bob")   # not limited to files=
    for project in (u_alice, u_bob, b):
        project.define("tags", tag_file, over="files")
    for project, prev in ((bob, alice["tags"]), (u_bob, u_alice["tags"]), (bob, b["tags"])):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            project.define("bad", extract_from(prev), over="tags")
        assert exc.value.code == "invalid_argument"
    assert not any(name.endswith("bad") for name in b.plan())


def test_define_rejects_scoped_project_recipe_handle_in_template_reference(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    """files=-scoped bob['tags'] in Template whole-recipe reference cannot leak alice.txt."""
    (tmp_path / "alice.txt").write_text("alice body")
    (tmp_path / "bob.txt").write_text("bob body")
    b.add_files("files", [tmp_path / "alice.txt", tmp_path / "bob.txt"])

    alice = b.project("alice", files="SELECT file FROM files WHERE file = 'alice.txt'")
    bob = b.project("bob", files="SELECT file FROM files WHERE file = 'bob.txt'")
    sub = bob.project("sub")
    alice.define("tags", tag_file, over="files")
    bob.define("tags", tag_file, over="files")
    b.refresh()

    calls: list[str] = []

    def echo_backend(system_prompt: str, user_content: str) -> dict[str, Any]:
        calls.append(user_content)
        return found_fields({"summary": {"value": user_content.strip(), "quote": None}})

    @laceleaf.tool(columns={"seen": str})
    def per_unit_reader(file: laceleaf.File, *, source: laceleaf_tools.Template) -> dict[str, str]:
        rows = file.using[source.layers["prev"]]
        return {"seen": ";".join(str(r["tag"]) for r in rows)}

    laceleaf_tools.register_extractor("test_tpl_ext", echo_backend, version="1")
    try:
        tpl = laceleaf_tools.Template(
            "{% for p in prev | sort(attribute='tag') %}{{ p.tag }};{% endfor %}",
            prev=bob["tags"],
        )
        # Whole-recipe reference handle on a files=-scoped project is refused at define() before execution
        with pytest.raises(laceleaf.LaceleafError) as exc_scoped:
            bob.define(
                "bad_scoped",
                laceleaf_tools.extract(schema=AlertOut, source=tpl, engine="test_tpl_ext"),
                over="tags",
            )
        assert exc_scoped.value.code == "invalid_argument"
        assert "bad_scoped" not in b.store.manifest.get("projects", {}).get("bob", {}).get("names", {})
        assert calls == []

        # Child project inheriting parent's files= scope is also refused at define()
        with pytest.raises(laceleaf.LaceleafError) as exc_child:
            sub.define(
                "bad_child",
                laceleaf_tools.extract(
                    schema=AlertOut,
                    source=laceleaf_tools.Template(
                        "{% for p in prev | sort(attribute='tag') %}{{ p.tag }};{% endfor %}",
                        prev=sub["tags"],
                    ),
                    engine="test_tpl_ext",
                ),
                over="tags",
            )
        assert exc_child.value.code == "invalid_argument"
        assert calls == []

        # Project initially unscoped that later adds files= is refused at plan() and refresh() before execution
        carol = b.project("carol")
        carol.define("tags", tag_file, over="files")
        carol.define(
            "later_scoped",
            laceleaf_tools.extract(
                schema=AlertOut,
                source=laceleaf_tools.Template(
                    "{% for p in prev | sort(attribute='tag') %}{{ p.tag }};{% endfor %}",
                    prev=carol["tags"],
                ),
                engine="test_tpl_ext",
            ),
            over="tags",
        )
        b.project("carol", files="SELECT file FROM files WHERE file = 'bob.txt'")
        with pytest.raises(laceleaf.LaceleafError) as exc_plan:
            carol.plan("later_scoped")
        assert exc_plan.value.code == "invalid_argument"
        with pytest.raises(laceleaf.LaceleafError) as exc_refresh:
            carol.refresh("later_scoped")
        assert exc_refresh.value.code == "invalid_argument"
        assert calls == []

        # Per-unit using= with bob["tags"] (non-reference tool) still works and sees ONLY bob.txt
        bob.define(
            "per_unit_ok",
            per_unit_reader(source=laceleaf_tools.Template("{{ prev }}", prev=bob["tags"])),
            over="files",
        )
        bob.refresh("per_unit_ok")
        assert bob.sql("SELECT seen FROM per_unit_ok").fetchall() == [("bob.txt",)]

        bob.define(
            "extract_using_ok",
            laceleaf_tools.extract(
                schema=AlertOut,
                source=laceleaf_tools.Template(
                    "{{ tag }}|{% for p in prev %}{{ p.tag }};{% endfor %}",
                    prev="tags",
                ),
                engine="test_tpl_ext",
            ),
            over="tags",
            reference="tags",
        )
        # An explicit reference="tags" (a name, not a handle) reads the whole layer: both files
        bob.refresh("extract_using_ok")
        assert len(calls) == 1
        assert "alice.txt" in calls[0] and "bob.txt" in calls[0]
    finally:
        laceleaf_tools.unregister_extractor("test_tpl_ext")


def test_scoped_project_allows_per_unit_recipe_handle_with_explicit_same_name_reference(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    """Per-unit using handle previous=bob['tags'] + explicit reference='tags' must work."""
    (tmp_path / "alice.txt").write_text("alice body")
    (tmp_path / "bob.txt").write_text("bob body")
    b.add_files("docs", [tmp_path / "alice.txt", tmp_path / "bob.txt"])

    alice = b.project("alice", files="SELECT file FROM docs WHERE file = 'alice.txt'")
    bob = b.project("bob", files="SELECT file FROM docs WHERE file = 'bob.txt'")
    alice.define("tags", tag_file, over="docs")
    bob.define("tags", tag_file, over="docs")
    b.refresh()

    @laceleaf.tool(columns={"mine": int, "whole": int})
    def inspect_tag(file: laceleaf.File, *, previous: Any) -> dict[str, int]:
        return {
            "mine": len(file.using[previous]),
            "whole": len(file.reference["tags"].fetchall()),
        }

    bob.define("inspect", inspect_tag(previous=bob["tags"]), over="docs", reference="tags")
    assert bob.plan("inspect")["bob.inspect"].to_run == 1
    bob.refresh("inspect")
    assert bob.sql("SELECT mine, whole FROM inspect").fetchall() == [(1, 2)]
