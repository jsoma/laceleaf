"""Regression and query-count tests for batched citation unit validation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf, make_wav
from read_spy import spy_reads

import laceleaf
import laceleaf_tools
from laceleaf.citations import write as cite_write
from laceleaf.storage.refs import page_ref
from laceleaf.units import Box, Citation, TextSpan, WholeFile, citation_ref


def test_page_text_batches_citation_unit_lookups(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`b.pages('files').run(laceleaf_tools.page_text(), into='pt')` uses O(1) batched lookups per flush batch."""
    src = tmp_path / "pdfs"
    src.mkdir()
    pdf_paths = [
        make_pdf(
            src / f"doc_{i:02d}.pdf",
            [f"Document {i:02d} page {p} body text for extraction." for p in range(1, 7)],
        )
        for i in range(10)
    ]
    b.add_files("files", pdf_paths, root=src)

    lookup_unit_calls = 0
    lookup_many_calls = 0
    real_lookup_unit = cite_write._lookup_unit
    real_lookup_many = cite_write._lookup_units_many

    def count_lookup_unit(*args: Any, **kwargs: Any) -> Any:
        nonlocal lookup_unit_calls
        lookup_unit_calls += 1
        return real_lookup_unit(*args, **kwargs)

    def count_lookup_many(*args: Any, **kwargs: Any) -> Any:
        nonlocal lookup_many_calls
        lookup_many_calls += 1
        return real_lookup_many(*args, **kwargs)

    monkeypatch.setattr(cite_write, "_lookup_unit", count_lookup_unit)
    monkeypatch.setattr(cite_write, "_lookup_units_many", count_lookup_many)
    spy = spy_reads(monkeypatch, b)

    res = b.pages("files").run(laceleaf_tools.page_text(), into="pt", strict=True)

    assert (res.summary.with_results, res.summary.failed) == (60, 0)
    assert lookup_unit_calls == 0, f"expected 0 per-citation _lookup_unit calls, got {lookup_unit_calls}"
    assert 1 <= lookup_many_calls <= 4, f"expected O(1) batched lookup calls, got {lookup_many_calls}"

    point_lookups = [
        s for s in spy.queries('"files"') if "WHERE unit_ref = ?" in s
    ]
    batch_lookups = [
        s for s in spy.queries('"files"') if "WHERE unit_ref IN (SELECT unnest(?::VARCHAR[]))" in s
    ]
    assert point_lookups == [], f"unexpected N+1 point queries: {point_lookups[:3]}"
    assert 1 <= len(batch_lookups) <= 4

    sample = b.sql("SELECT text, cite[1] FROM pt WHERE text LIKE '%Document 05 page 4%'").fetchone()
    assert sample is not None
    cited = b.read(str(sample[1]))
    assert cited.page == 4
    assert cited.file == "doc_05.pdf"


def test_table_and_derived_chain_batch_citation_validation(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Table citations (scalar, list, multi-field, synthetic) and derived-chain forwarding execute O(1) queries."""
    count = 40
    b.add_table(
        "docs",
        [
            {"id": i, "body": f"Alpha-{i:02d} body", "notes": f"Note-{i:02d} text"}
            for i in range(count)
        ],
        key="id",
    )

    @laceleaf.tool(columns={"doc_id": int})
    def stage1(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for row in batch:
            idx = int(row["id"])
            cites: list[Any] = [row.cite(f"Alpha-{idx:02d}", field="body"), f"unit:{row.ref}"]
            if idx == 0:
                cites.append(row.cite(f"Note-{idx:02d}", field="notes"))
            out.append(row.result(doc_id=idx, cite=cites))
        return out

    lookup_unit_calls = 0
    is_carried_calls = 0
    real_lookup_unit = cite_write._lookup_unit
    real_is_carried = cite_write._is_cite_carried

    def count_lookup_unit(*args: Any, **kwargs: Any) -> Any:
        nonlocal lookup_unit_calls
        lookup_unit_calls += 1
        return real_lookup_unit(*args, **kwargs)

    def count_is_carried(*args: Any, **kwargs: Any) -> Any:
        nonlocal is_carried_calls
        is_carried_calls += 1
        return real_is_carried(*args, **kwargs)

    monkeypatch.setattr(cite_write, "_lookup_unit", count_lookup_unit)
    monkeypatch.setattr(cite_write, "_is_cite_carried", count_is_carried)

    s1 = b["docs"].run(stage1, into="s1", batch=count, strict=True).summary
    assert (s1.with_results, s1.failed) == (count, 0)
    assert lookup_unit_calls == 0
    assert is_carried_calls == 0

    @laceleaf.tool(columns={"doc_id": int})
    def stage2(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        return [
            row.result(doc_id=int(row["doc_id"]), cite=list(row["cite"]))
            for row in batch
        ]

    s2 = b["s1"].run(stage2, into="s2", batch=count, strict=True).summary
    assert (s2.with_results, s2.failed) == (count, 0)
    assert lookup_unit_calls == 0
    assert is_carried_calls == 0

    row0 = b.sql("SELECT cite FROM s2 WHERE doc_id = 0").fetchone()
    assert row0 is not None
    cites0 = [b.read(ref) for ref in row0[0]]
    assert [c.quote for c in cites0] == ["Alpha-00", None, "Note-00"]


def test_batch_validation_out_of_range_page_and_clip(
    b: laceleaf.Bucket,
    tmp_path: Path,
) -> None:
    """Out-of-range page refs, location.page bounds, and clip refs raise `citation_mismatch`."""
    pdf = make_pdf(tmp_path / "two_pages.pdf", ["Page one alpha", "Page two beta"])
    wav = make_wav(tmp_path / "short.wav", seconds=2.0)
    b.add_files("files", [pdf, wav], root=tmp_path)

    pdf_uref = str(b.sql("SELECT unit_ref FROM files WHERE file = 'two_pages.pdf'").fetchone()[0])
    wav_uref = str(b.sql("SELECT unit_ref FROM files WHERE file = 'short.wav'").fetchone()[0])

    # 1. Out-of-range page in page unit_ref -> citation_mismatch ("is no longer live")
    bad_page_uref = page_ref(pdf_uref, 99)
    bad_page_loc = WholeFile()
    bad_page_cite = Citation(
        citation_ref(bad_page_uref, bad_page_loc),
        bad_page_uref,
        "two_pages.pdf",
        bad_page_loc,
        _bucket_id=b.core.bucket_id,
    )
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_bad_page_ref", [{"id": 1, "cite": bad_page_cite}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"
    assert "no longer live" in str(exc.value)

    # 2. Out-of-range location.page on live whole-file unit_ref (TextSpan and Box)
    bad_span = TextSpan(0, 4, page=99)
    bad_span_cite = Citation(
        citation_ref(pdf_uref, bad_span, quote="Page"),
        pdf_uref,
        "two_pages.pdf",
        bad_span,
        quote="Page",
        _bucket_id=b.core.bucket_id,
    )
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_bad_loc_page", [{"id": 1, "cite": bad_span_cite}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"
    assert "exceeds page_count" in str(exc.value)

    bad_box = Box(0.1, 0.1, 0.5, 0.5, page=99)
    bad_box_cite = Citation(
        citation_ref(pdf_uref, bad_box),
        pdf_uref,
        "two_pages.pdf",
        bad_box,
        _bucket_id=b.core.bucket_id,
    )
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_bad_box_page", [{"id": 1, "cite": bad_box_cite}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"

    # 3. Out-of-range clip unit_ref on WAV file
    wav_entity, _, wav_ver = wav_uref.rpartition(".")
    bad_clip_uref = f"{wav_entity}c99u1000000.{wav_ver}"
    bad_clip_cite = Citation(
        citation_ref(bad_clip_uref, WholeFile()),
        bad_clip_uref,
        "short.wav",
        WholeFile(),
        _bucket_id=b.core.bucket_id,
    )
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_bad_clip", [{"id": 1, "cite": bad_clip_cite}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"


def test_batch_validation_missing_deleted_and_invalid_utf8(b: laceleaf.Bucket) -> None:
    """Deleted target rows, nonexistent relations, and invalid UTF-8 raise exact `citation_mismatch` errors."""
    b.add_table("docs", [{"id": 1, "body": "hello world"}, {"id": 2, "body": "delete me"}], key="id")

    doc1_uref = str(b.sql("SELECT unit_ref FROM docs WHERE id = 1").fetchone()[0])
    doc2_uref = str(b.sql("SELECT unit_ref FROM docs WHERE id = 2").fetchone()[0])
    doc1_cite = b.cite(doc1_uref, "hello", field="body")
    doc2_cite = b.cite(doc2_uref, "delete me", field="body")

    # 1. Deleted target row (Citation object, unsaved string ref, and synthetic `unit:` ref)
    b.delete_rows("docs", [2])
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_deleted_obj", [{"id": 1, "cite": doc2_cite}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"
    assert "no longer live" in str(exc.value)

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_deleted_str", [{"id": 1, "cite": doc2_cite.ref}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_deleted_syn", [{"id": 1, "cite": f"unit:{doc2_uref}"}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"
    assert "not live" in str(exc.value)

    # 2. Nonexistent relation in synthetic unit_ref
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_missing_rel", [{"id": 1, "cite": "unit:ghost:1.0"}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "citation_mismatch"

    # 3. Invalid UTF-8 lone surrogate mixed with a valid citation in the same batch
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table(
            "t_bad_utf8",
            [{"id": 1, "cite": doc1_cite}, {"id": 2, "cite": "bad\ud800ref"}],
            key="id",
            types={"cite": laceleaf.Citation},
        )
    assert exc.value.code == "citation_mismatch"
    assert "UTF-8" in str(exc.value)


def test_batch_validation_accepted_sources_historical_refs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Historical `.0` citations preserved by `accept_changes` validate in batches, while out-of-range/deleted fail."""
    src = tmp_path / "src"
    src.mkdir()
    make_pdf(src / "a.pdf", ["Original A page 1", "Original A page 2"])
    make_pdf(src / "b.pdf", ["Original B page 1", "Original B page 2"])

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("files", src)
        b.pages("files").run(laceleaf_tools.page_text(), into="pt", strict=True)

        # Edit a.pdf and accept changes on `pt` so historical `.0` page refs live in `accepted_sources`.
        make_pdf(src / "a.pdf", ["Edited A page 1", "Edited A page 2", "Edited A page 3"])
        b.sync_folder("files", src)
        acc = b.accept_changes("pt", files=["a.pdf"])
        assert acc.accepted == 2

        a_orig_cites = [
            str(r[0])
            for r in b.sql("SELECT cite[1] FROM pt WHERE text LIKE 'Original A%' ORDER BY text").fetchall()
        ]
        assert len(a_orig_cites) == 2

        lookup_unit_calls = 0
        real_lookup_unit = cite_write._lookup_unit

        def count_lookup_unit(*args: Any, **kwargs: Any) -> Any:
            nonlocal lookup_unit_calls
            lookup_unit_calls += 1
            return real_lookup_unit(*args, **kwargs)

        monkeypatch.setattr(cite_write, "_lookup_unit", count_lookup_unit)

        @laceleaf.tool(columns={"snippet": str})
        def forward_pt(batch: laceleaf.Batch) -> list[dict[str, Any]]:
            return [row.result(snippet=str(row["text"]), cite=row["cite"]) for row in batch]

        res = b["pt"].run(forward_pt, into="pt_fwd", batch=10, strict=True)
        assert (res.summary.with_results, res.summary.failed) == (4, 0)
        assert lookup_unit_calls == 0

        for ref in a_orig_cites:
            cited = b.read(ref)
            assert cited.file == "a.pdf"
            assert cited.quote is not None and cited.quote.startswith("Original A page ")

        # Out-of-range page against the historical `.0` accepted file (which had page_count=2) is still rejected.
        old_file_ref = a_orig_cites[0].partition("#")[0]
        entity, _, ver = old_file_ref.rpartition(".")
        old_base_file_ref = f"{entity.partition('p')[0]}.{ver}"
        bad_hist_page = page_ref(old_base_file_ref, 3)
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.add_table(
                "t_bad_hist_page",
                [{"id": 1, "cite": f"unit:{bad_hist_page}"}],
                key="id",
                types={"cite": laceleaf.Citation},
            )
        assert exc.value.code == "citation_mismatch"


def test_batch_validation_copy_false_edited_and_deleted_originals(
    b: laceleaf.Bucket,
    tmp_path: Path,
) -> None:
    """`copy=False` files whose original was edited or deleted still fail with `gone` during batched validation."""
    src = tmp_path / "linked"
    src.mkdir()
    edited_pdf = make_pdf(src / "edited.pdf", ["Alpha linked original"])
    deleted_pdf = make_pdf(src / "deleted.pdf", ["Beta linked original"])
    b.add_files("files", [edited_pdf, deleted_pdf], root=src, copy=False)

    edited_ref = str(b.sql("SELECT unit_ref FROM files WHERE file = 'edited.pdf'").fetchone()[0])
    deleted_ref = str(b.sql("SELECT unit_ref FROM files WHERE file = 'deleted.pdf'").fetchone()[0])
    c_edited = b.cite(edited_ref, "Alpha", page=1)
    c_deleted = b.cite(deleted_ref, "Beta", page=1)

    make_pdf(edited_pdf, ["Mutated linked content"])
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_edited", [{"id": 1, "cite": c_edited}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "gone"

    deleted_pdf.unlink()
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("t_deleted", [{"id": 1, "cite": c_deleted}], key="id", types={"cite": laceleaf.Citation})
    assert exc.value.code == "gone"


def test_batch_validation_custom_plugin_check_unit_mixed_with_builtin(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom plugin `check_unit` requiring arbitrary row columns falls back safely while built-ins stay batched."""

    @dataclass(frozen=True, slots=True)
    class _SecretCheckLoc:
        kind = "test_batch_secret_check_loc"
        expected: str

        def to_record(self) -> dict[str, Any]:
            return {"expected": self.expected}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> _SecretCheckLoc:
            assert version == 1
            return cls(str(data["expected"]))

    laceleaf.register_location(
        _SecretCheckLoc,
        readable_against=lambda loc, unit, is_files: (not is_files) and unit.get("secret") == loc.expected,
    )
    try:
        b.add_table(
            "docs",
            [
                {"id": i, "body": f"Item {i}", "secret": f"sec-{i}"}
                for i in range(10)
            ],
            key="id",
        )
        urefs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM docs ORDER BY id").fetchall()]
        mixed_rows = [
            {
                "id": 0,
                "cite": [
                    b.cite(urefs[0], "Item 0", field="body"),
                    b.cite(urefs[0], quote="Item 0", location=_SecretCheckLoc("sec-0")),
                ],
            },
            *[
                {"id": i, "cite": [b.cite(urefs[i], f"Item {i}", field="body")]}
                for i in range(1, 10)
            ],
        ]

        lookup_unit_calls = 0
        real_lookup_unit = cite_write._lookup_unit

        def count_lookup_unit(*args: Any, **kwargs: Any) -> Any:
            nonlocal lookup_unit_calls
            lookup_unit_calls += 1
            return real_lookup_unit(*args, **kwargs)

        monkeypatch.setattr(cite_write, "_lookup_unit", count_lookup_unit)
        b.add_table("hits", mixed_rows, key="id", types={"cite": list[laceleaf.Citation]})
        # Only the 1 custom-plugin citation should fall back to `_lookup_unit`; all 10 built-in cites are batched.
        assert lookup_unit_calls == 1

        # Custom check_unit still rejects mismatched row state.
        bad_custom = Citation(
            citation_ref(urefs[1], _SecretCheckLoc("wrong-secret"), quote="Item 1"),
            urefs[1],
            "docs",
            _SecretCheckLoc("wrong-secret"),
            quote="Item 1",
            _bucket_id=b.core.bucket_id,
        )
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.add_table("bad_hits", [{"id": 1, "cite": bad_custom}], key="id", types={"cite": laceleaf.Citation})
        assert exc.value.code == "citation_mismatch"
    finally:
        laceleaf.unregister_location("test_batch_secret_check_loc")
