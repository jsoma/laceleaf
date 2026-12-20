"""Wave 1 regression tests for plugins, splitters, Tantivy query prep, and offline attachment AST matching."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.search.fts_index import _prepare_tantivy_query
from laceleaf.sources import attach
from laceleaf.units import Box, TextSpan, TimeRange, WholeFile, WholeUnit, plugins

# ---- Bug 4: built-in whole_unit location protection --------------------------------------------------------

def test_builtin_whole_unit_cannot_be_unregistered(tmp_path: Path) -> None:
    """Built-in `whole_unit` location cannot be unregistered, matching the other built-ins."""
    for kind in ("text_span", "time_range", "box", "whole_file", "whole_unit"):
        with pytest.raises(LaceleafError) as exc:
            laceleaf.unregister_location(kind)
        assert exc.value.code == "invalid_argument", kind
        assert plugins.location_spec_for_kind(kind) is not None

    # Built-in row citations (WholeUnit) still work after the rejected unregister attempt.
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": "r1", "label": "alpha"}], key="id")
        ref = b.sql("SELECT unit_ref FROM items").fetchone()[0]
        cite = b.cite(ref)
        assert isinstance(cite.location, WholeUnit)
        assert isinstance(b.read(cite.ref).location, WholeUnit)

    # Custom plugin locations still register and unregister normally.
    @dataclass(frozen=True, slots=True)
    class TempLoc:
        tag: str
        kind = "wave1_temp_loc"
        version = 1

        def to_record(self) -> dict[str, Any]:
            return {"tag": self.tag}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> TempLoc:
            return cls(str(data["tag"]))

    laceleaf.register_location(TempLoc)
    try:
        assert plugins.location_spec_for_kind("wave1_temp_loc") is not None
        laceleaf.unregister_location("wave1_temp_loc")
        assert plugins.location_spec_for_kind("wave1_temp_loc") is None
    finally:
        laceleaf.unregister_location("wave1_temp_loc")


def test_builtin_locations_cannot_be_overwritten_and_custom_replacement_works() -> None:
    """`register_location` rejects overwriting any built-in kind or class while allowing custom replacements."""
    @dataclass(frozen=True, slots=True)
    class HijackLoc:
        tag: str

        def to_record(self) -> dict[str, Any]:
            return {"tag": self.tag}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> HijackLoc:
            return cls(str(data["tag"]))

    builtin_samples: list[tuple[str, Any]] = [
        ("text_span", TextSpan(0, 4)),
        ("time_range", TimeRange(0.0, 1.0)),
        ("box", Box(0.1, 0.1, 0.5, 0.5)),
        ("whole_file", WholeFile()),
        ("whole_unit", WholeUnit()),
    ]
    for kind, sample in builtin_samples:
        orig_spec = plugins.location_spec_for_kind(kind)
        assert orig_spec is not None
        with pytest.raises(LaceleafError) as exc_kind:
            laceleaf.register_location(HijackLoc, kind=kind)
        assert exc_kind.value.code == "invalid_argument", kind
        assert plugins.location_spec_for_kind(kind) is orig_spec
        assert plugins.location_spec_for_instance(sample) is orig_spec
        assert plugins.serialize_location(sample)[0] == kind

        with pytest.raises(LaceleafError) as exc_cls:
            laceleaf.register_location(
                type(sample),
                kind="wave1_hijack_alias",
                to_record=lambda _loc: {},
                from_record=lambda _data, _ver, s=sample: s,
            )
        assert exc_cls.value.code == "invalid_argument", kind
        assert plugins.location_spec_for_kind("wave1_hijack_alias") is None
        assert plugins.location_spec_for_kind(kind) is orig_spec
        assert plugins.location_spec_for_instance(sample) is orig_spec
        assert plugins.serialize_location(sample)[0] == kind

    # Third-party custom location replacement still works cleanly.
    @dataclass(frozen=True, slots=True)
    class CustomV1:
        val: str
        kind = "wave1_replaceable_loc"
        version = 1

        def to_record(self) -> dict[str, Any]:
            return {"val": self.val}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> CustomV1:
            return cls(str(data["val"]))

    @dataclass(frozen=True, slots=True)
    class CustomV2:
        val: str
        kind = "wave1_replaceable_loc"
        version = 2

        def to_record(self) -> dict[str, Any]:
            return {"val": self.val}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 2) -> CustomV2:
            return cls(str(data["val"]))

    try:
        laceleaf.register_location(CustomV1)
        assert plugins.serialize_location(CustomV1("a")) == ("wave1_replaceable_loc", 1, '{"val":"a"}')
        laceleaf.register_location(CustomV2)
        assert plugins.location_spec_for_kind("wave1_replaceable_loc") is not None
        assert plugins.location_spec_for_kind("wave1_replaceable_loc").cls is CustomV2  # type: ignore[union-attr]
        assert plugins.location_spec_for_instance(CustomV1("a")) is None
        assert plugins.serialize_location(CustomV2("b")) == ("wave1_replaceable_loc", 2, '{"val":"b"}')
    finally:
        laceleaf.unregister_location("wave1_replaceable_loc")


# ---- Bug 9a: splitter SQL classification with comments and TABLE -------------------------------------------

def test_splitter_selection_sql_and_region_source_accept_commented_sql_and_table(tmp_path: Path) -> None:
    """Leading/trailing comments and `TABLE ...` run as SQL in both `selection_sql` and `_read_region_source`."""
    make_pdf(tmp_path / "a.pdf", ["Alpha one", "Alpha two"])
    make_pdf(tmp_path / "b.pdf", ["Beta one"])

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        b.add_table(
            "boxes",
            [
                {"id": "b1", "file": "a.pdf", "page": 1, "x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5},
                {"id": "b2", "file": "b.pdf", "page": 1, "x0": 0.2, "y0": 0.2, "x1": 0.6, "y1": 0.6},
            ],
            key="id",
        )

        # selection_sql path via b.pages() and template b.regions(..., box=...)
        sql_variants = [
            ("-- pick b.pdf\nSELECT * FROM files WHERE file = 'b.pdf'", [("b.pdf", 1)]),
            ("/* note */ SELECT * FROM files WHERE file = 'b.pdf'", [("b.pdf", 1)]),
            ("/* outer /* nested */ */ SELECT * FROM files WHERE file = 'b.pdf'", [("b.pdf", 1)]),
            ("SELECT * FROM files WHERE file = 'b.pdf' -- trailing comment", [("b.pdf", 1)]),
            ("TABLE files", [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]),
            ("-- lead\nTABLE files -- trail", [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]),
        ]
        for query, expected in sql_variants:
            got_pages = sorted(b.pages(query).project("file, page").fetchall())
            assert got_pages == expected, query
            got_tpl_regions = sorted(
                b.regions(query, box=(0.1, 0.1, 0.5, 0.5)).project("file, page").fetchall()
            )
            assert got_tpl_regions == expected, query

        # _read_region_source path via saved b.regions(query)
        saved_variants = [
            ("-- pick b2\nSELECT * FROM boxes WHERE id = 'b2'", [("b.pdf", 1)]),
            ("/* block */ SELECT * FROM boxes WHERE id = 'b1'", [("a.pdf", 1)]),
            ("/* outer /* nested */ */ SELECT * FROM boxes WHERE id = 'b2'", [("b.pdf", 1)]),
            ("SELECT * FROM boxes WHERE id = 'b1' -- trailing", [("a.pdf", 1)]),
            ("TABLE boxes", [("a.pdf", 1), ("b.pdf", 1)]),
        ]
        for query, expected in saved_variants:
            got_saved = sorted(b.regions(query).project("file, page").fetchall())
            assert got_saved == expected, query

        # Unknown bare relation names still raise unknown_name.
        for missing in ("no_such_view", "proj.no_such_view"):
            with pytest.raises(LaceleafError) as exc_p:
                b.pages(missing)
            assert exc_p.value.code == "unknown_name", missing
            with pytest.raises(LaceleafError) as exc_r:
                b.regions(missing)
            assert exc_r.value.code == "unknown_name", missing

        # Invalid or non-SELECT SQL raises invalid_sql.
        for bad_sql in ("SELECT * FROM", "-- comment\nSELECT * FROM", "DELETE FROM files"):
            with pytest.raises(LaceleafError) as exc_p:
                b.pages(bad_sql)
            assert exc_p.value.code == "invalid_sql", bad_sql
            with pytest.raises(LaceleafError) as exc_r:
                b.regions(bad_sql)
            assert exc_r.value.code == "invalid_sql", bad_sql


# ---- Bug 9b: Tantivy query prep preserves quoted phrases with colons ---------------------------------------

def test_prepare_tantivy_query_preserves_quoted_phrases_with_colons() -> None:
    """Colons and field-like tokens inside double-quoted phrases must not be rewritten or escaped."""
    mapping = {"title": "f0", "body": "f1", "time": "f2"}

    # Quoted phrases containing colons stay completely intact for both double and single quotes.
    assert _prepare_tantivy_query('"time: 12:30"', mapping) == '"time: 12:30"'
    assert _prepare_tantivy_query('"title: foo"', mapping) == '"title: foo"'
    assert _prepare_tantivy_query('"unknown: 12:30"', mapping) == '"unknown: 12:30"'
    assert _prepare_tantivy_query("'time: 12:30'", mapping) == "'time: 12:30'"
    assert _prepare_tantivy_query("'title: foo'", mapping) == "'title: foo'"
    assert _prepare_tantivy_query("'unknown: 12:30'", mapping) == "'unknown: 12:30'"

    # Field qualifiers outside quotes still rewrite, while the quoted phrase stays intact.
    assert _prepare_tantivy_query('title:"title: foo"', mapping) == 'f0:"title: foo"'
    assert _prepare_tantivy_query('body:"time: 12:30"', mapping) == 'f1:"time: 12:30"'
    assert _prepare_tantivy_query("title:'title: foo'", mapping) == "f0:'title: foo'"
    assert _prepare_tantivy_query("body:'time: 12:30'", mapping) == "f1:'time: 12:30'"

    # Escaped quotes and backslashes inside quoted phrases are respected for both delimiters.
    assert (
        _prepare_tantivy_query(r'body:"say \"title: hi\"" title:bar 12:30', mapping)
        == r'f1:"say \"title: hi\"" f0:bar 12\:30'
    )
    assert (
        _prepare_tantivy_query(r'body:"trailing \\" title:bar', mapping)
        == r'f1:"trailing \\" f0:bar'
    )
    assert (
        _prepare_tantivy_query(r"body:'say \'title: hi\'' title:bar 12:30", mapping)
        == r"f1:'say \'title: hi\'' f0:bar 12\:30"
    )
    assert (
        _prepare_tantivy_query(r"body:'trailing \\' title:bar", mapping)
        == r"f1:'trailing \\' f0:bar"
    )

    # Apostrophes in contractions/possessives outside quotes do not swallow following field selectors.
    assert _prepare_tantivy_query("don't title:foo", mapping) == "don't f0:foo"
    assert _prepare_tantivy_query("dogs' title:foo", mapping) == "dogs' f0:foo"
    assert _prepare_tantivy_query("it's a 'title: foo' title:bar", mapping) == "it's a 'title: foo' f0:bar"
    assert _prepare_tantivy_query('''body:'say "title: foo"' title:bar''', mapping) == '''f1:'say "title: foo"' f0:bar'''
    assert _prepare_tantivy_query('''body:"it's title: foo" title:bar''', mapping) == '''f1:"it's title: foo" f0:bar'''

    # Existing unquoted field selector and unknown-colon escaping behavior remains intact.
    assert _prepare_tantivy_query("title:foo", mapping) == "f0:foo"
    assert _prepare_tantivy_query("TITLE:foo", mapping) == "f0:foo"
    assert _prepare_tantivy_query("12:30", mapping) == r"12\:30"
    assert _prepare_tantivy_query("unknown:bar", mapping) == r"unknown\:bar"
    assert _prepare_tantivy_query(r"12\:30", mapping) == r"12\:30"


def test_fts_search_matches_quoted_phrases_with_colons_end_to_end(tmp_path: Path) -> None:
    """End-to-end FTS search matches literal double/single-quoted phrases containing colons and column names."""
    with laceleaf.open(tmp_path / "fts_bucket", create=True) as b:
        b.add_table(
            "docs",
            pa.table(
                {
                    "id": ["d1", "d2", "d3", "d4", "d5"],
                    "title": ["schedule", "title: foo", "f0: foo", "foo", "don't panic"],
                    "body": [
                        "meeting at time: 12:30 sharp in room 4",
                        "header notes title: foo in the notice",
                        "literal f0: foo text only",
                        'echo "title: foo" and \'title: foo\' aloud',
                        "needle match in body",
                    ],
                }
            ),
            key="id",
        )

        # Literal double- and single-quoted phrases with colons match their exact documents (never rewriting to f0:).
        assert b["docs"].search('"time: 12:30"', columns=["title", "body"]).project("id").fetchall() == [("d1",)]
        assert b["docs"].search("'time: 12:30'", columns=["title", "body"]).project("id").fetchall() == [("d1",)]
        assert sorted(
            b["docs"].search('"title: foo"', columns=["title", "body"]).project("id").fetchall()
        ) == [("d2",), ("d4",)]
        assert sorted(
            b["docs"].search("'title: foo'", columns=["title", "body"]).project("id").fetchall()
        ) == [("d2",), ("d4",)]
        assert b["docs"].search("title:'title: foo'", columns=["title", "body"]).project("id").fetchall() == [("d2",)]
        assert b["docs"].search('title:"title: foo"', columns=["title", "body"]).project("id").fetchall() == [("d2",)]

        # Escaped quote delimiters inside both double- and single-quoted phrases stay intact.
        assert b["docs"].search(r'body:"echo \"title: foo\""', columns=["title", "body"]).project("id").fetchall() == [
            ("d4",)
        ]
        assert b["docs"].search(r"body:'echo \'title: foo\''", columns=["title", "body"]).project("id").fetchall() == [
            ("d4",)
        ]

        # Contractions outside quotes still allow subsequent column selectors to rewrite properly.
        assert b["docs"].search("don't body:needle", columns=["title", "body"], conjunctive=True).project("id").fetchall() == [
            ("d5",)
        ]

        # Field-qualified search outside quotes still targets the named column.
        assert sorted(b["docs"].search("title:foo", columns=["title", "body"]).project("id").fetchall()) == [
            ("d2",),
            ("d3",),
            ("d4",),
        ]
        assert b["docs"].search('body:"time: 12:30"', columns=["title", "body"]).project("id").fetchall() == [("d1",)]

        # Unquoted literal colon (time) still matches cleanly.
        assert b["docs"].search("12:30", columns=["title", "body"]).project("id").fetchall() == [("d1",)]


# ---- Codex #10903 item 4: offline attachment AST relation-ref matching -------------------------------------

@laceleaf.tool(columns={"vendor": str, "amount": int})
def _parse_vendor(page: Any) -> dict[str, Any] | None:
    words = page.text().split()
    if len(words) < 4 or words[0] != "Vendor":
        return None
    return {"vendor": words[1], "amount": int(words[3]), "cite": page.cite(f"{words[1]} total {words[3]}")}


def test_offline_attachment_ast_matching_and_false_positive_suppression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline diagnostics use parsed SQL relation refs instead of raw SQL regex matching."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    remote_dir = tmp_path / "remote"
    remote_url = remote_dir.as_uri()

    # Build and publish an upstream bucket.
    with laceleaf.open(tmp_path / "desk", create=True) as desk:
        pdf = make_pdf(tmp_path / "acme.pdf", ["Vendor Acme total 100"])
        desk.add_files("files", [pdf])
        desk.define("vendors", _parse_vendor, over=desk.pages("files"))
        desk.refresh()
        desk.publish(remote_url)

    # Attach it as `archive` and save a view referencing `archive.vendors`.
    beat_path = tmp_path / "beat"
    with laceleaf.open(beat_path, create=True) as beat:
        beat.add_table("beat", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        beat.attach("archive", remote_url)
        beat.save_view("archive_summary", "SELECT vendor, amount FROM archive.vendors")
        assert beat.sql("SELECT vendor, amount FROM archive_summary").fetchall() == [("Acme", 100)]

    # Make the upstream unreachable and clear the remote cache, then reopen beat.
    shutil.move(remote_dir, tmp_path / "remote_gone")
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "empty_cache"))

    with laceleaf.open(beat_path) as offline:
        # Force binding so `archive` is recorded in st.errors and `archive_summary` in st.offline_views.
        assert offline.sql("SELECT vendor FROM beat").fetchall() == [("Acme",)]
        st = attach._state(offline.core)
        assert "archive" in st.errors
        assert "archive_summary" in st.offline_views

        # 1. Genuine offline alias/view references MUST report `unreachable`.
        genuine_offline_queries = [
            "SELECT * FROM archive.vendors",
            'SELECT * FROM "archive"."vendors"',
            'SELECT * FROM "ARCHIVE".vendors',
            "SELECT * FROM archive.missing_view",
            "SELECT * FROM (SELECT * FROM archive.vendors) s",
            "SELECT * FROM beat WHERE EXISTS (SELECT 1 FROM archive.vendors)",
            "SELECT * FROM beat b JOIN archive.vendors v ON b.vendor = v.vendor",
            "WITH c AS (SELECT * FROM archive.vendors) SELECT * FROM c",
            "SELECT * FROM archive_summary",
            "SELECT * FROM main.archive_summary",
            "WITH archive_summary AS (SELECT * FROM archive_summary) SELECT * FROM archive_summary",
        ]
        for query in genuine_offline_queries:
            with pytest.raises(LaceleafError) as exc:
                offline.sql(query)
            assert exc.value.code == "unreachable", query

        # 2. Comments, string literals, column names/aliases, CTE shadowing, and different catalogs
        #    MUST preserve the real DuckDB error (`invalid_sql`), NOT falsely claim `unreachable`.
        non_offline_queries = [
            "SELECT * FROM missing /* archive.vendors */",
            "SELECT * FROM missing -- archive.vendors",
            "SELECT * FROM missing /* archive_summary */",
            "SELECT 'archive.vendors' FROM missing",
            "SELECT 'archive_summary' FROM missing",
            "SELECT 1 AS archive_summary FROM missing",
            "SELECT archive.vendors FROM missing",
            "WITH archive AS (SELECT 1 AS vendors) SELECT archive.vendors FROM archive JOIN missing ON true",
            "WITH archive_summary AS (SELECT 1 AS x) SELECT * FROM archive_summary JOIN missing ON true",
            (
                "WITH RECURSIVE archive_summary AS ("
                "SELECT 1 AS x UNION ALL SELECT x + 1 FROM archive_summary WHERE x < 2"
                ") SELECT * FROM archive_summary JOIN missing ON true"
            ),
            'SELECT * FROM other."archive".vendors',
        ]
        for query in non_offline_queries:
            # Direct explain() must NOT raise.
            attach.explain(offline.core, query)
            # Bucket.sql() must surface DuckDB's real invalid_sql error mentioning the missing relation/catalog.
            with pytest.raises(LaceleafError) as exc:
                offline.sql(query)
            assert exc.value.code == "invalid_sql", f"{query} -> {exc.value}"

        # 3. Unparseable SQL preserves the original error and never crashes or guesses via regex.
        bad_sql = "SELECT * FROM ( /* archive.vendors */"
        attach.explain(offline.core, bad_sql)
        with pytest.raises(LaceleafError) as exc_bad:
            offline.sql(bad_sql)
        assert exc_bad.value.code == "invalid_sql"

        # 4. note_offline_view also ignores comments/literals and only marks genuine dependencies.
        assert not attach.note_offline_view(offline.core, "fake_view", "SELECT 'archive.vendors' FROM missing")
        assert "fake_view" not in st.offline_views
        assert not attach.note_offline_view(offline.core, "fake_view", "SELECT * FROM missing /* archive.vendors */")
        assert "fake_view" not in st.offline_views
        assert attach.note_offline_view(offline.core, "real_view", "SELECT * FROM archive.vendors")
        assert "real_view" in st.offline_views
