"""`b.attach(alias, url)`: read another bucket's published edition under an alias, pinned by edition id, cite into it,
and rerun only the rows whose keyed slice changed when the pin moves. Every test runs over file://."""
from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pytest
from conftest import make_pdf
from pr3_fakes import counts

import laceleaf

CALLS: Counter[str] = Counter()
PREFIX = "edition/"


@laceleaf.tool(columns={"vendor": str, "amount": int})
def vendor_line(page: Any) -> dict[str, Any] | None:
    """A desk page reads `Vendor <name> total <amount>`."""
    words = page.text().split()
    if len(words) < 4 or words[0] != "Vendor":
        return None
    return {"vendor": words[1], "amount": int(words[3]), "cite": page.cite(f"{words[1]} total {words[3]}")}


@laceleaf.tool(columns={"amount": int})
def match_vendor(row: Any) -> dict[str, Any] | None:
    """Pass on the desk's amount and its citation for the beat row's vendor."""
    CALLS[row["vendor"]] += 1
    hits = row.reference["docs.vendors"].project("amount, cite").fetchall()
    if not hits:
        return None
    amount, cite = hits[0]
    return {"amount": amount, "cite": cite}


@laceleaf.tool(columns={"n": int})
def count_all(row: Any) -> dict[str, Any]:
    CALLS["count_all"] += 1
    return {"n": len(row.reference["docs.vendors"].fetchall())}


def _write_pages(tmp_path: Path, amounts: dict[str, int]) -> list[Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return [make_pdf(tmp_path / f"{v.lower()}.pdf", [f"Vendor {v} total {n}"]) for v, n in amounts.items()]


def _desk(tmp_path: Path) -> laceleaf.Bucket:
    a = laceleaf.open(tmp_path / "desk", create=True)
    a.add_files("files", _write_pages(tmp_path / "v1", {"Acme": 100, "Birch": 200, "Cobalt": 300, "Delta": 400}))
    a.define("vendors", vendor_line, over=a.pages("files"))
    a.refresh()
    return a


def _republish(a: laceleaf.Bucket, tmp_path: Path, url: str, amounts: dict[str, int], tag: str) -> str:
    a.add_files("files", _write_pages(tmp_path / tag, amounts), root=tmp_path / tag)
    a.refresh()
    return str(a.publish(url)["edition"])


def _latest(url: str) -> str:
    return str(json.loads((Path(url.removeprefix("file://")) / "latest").read_text())["manifest"])


def _manifest(remote_dir: Path) -> dict[str, Any]:
    latest = json.loads((remote_dir / "latest").read_text())["manifest"]
    return dict(json.loads((remote_dir / "manifests" / f"{latest}.json").read_text()))


def _mount_s3(monkeypatch: pytest.MonkeyPatch, routes: dict[str, Path]) -> None:
    """Route synthetic `s3://` remote URLs to local directories for published remote-attachment tests."""
    from laceleaf.sources import remote

    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
    real_connect = remote.connect
    monkeypatch.setattr(
        remote,
        "connect",
        lambda u, endpoint_url=None: remote.FileRemote(routes[u]) if u in routes else real_connect(u, endpoint_url),
    )


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[laceleaf.Bucket, laceleaf.Bucket, str]]:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    CALLS.clear()
    a = _desk(tmp_path)
    url = (tmp_path / "remote").as_uri()
    a.publish(url)
    b = laceleaf.open(tmp_path / "beat", create=True)
    b.add_table("beat", pa.table({"id": [1, 2, 3], "vendor": ["Acme", "Birch", "Cobalt"]}), key="id")
    yield a, b, url
    b.close()
    a.close()


def _hits(b: laceleaf.Bucket) -> dict[str, tuple[int, str]]:
    rows = b.sql("SELECT t.vendor, h.amount, h.cite[1] FROM beat_hits h JOIN beat t ON h.input_unit_ref = t.unit_ref")
    return {v: (n, c) for v, n, c in rows.fetchall()}


def _define(b: laceleaf.Bucket) -> None:
    b.define("beat_hits", match_vendor, over="beat", reference={"docs.vendors": "vendor"})


def test_attach_pins_latest_and_exposes_its_public_names_under_the_alias(setup: Any) -> None:
    _a, b, url = setup
    pinned = b.attach("docs", url)
    assert pinned["edition"] == _latest(url) and pinned["alias"] == "docs" and pinned["previous"] is None
    assert b.store.manifest["attachments"]["docs"] == {"url": url, "endpoint": None, "edition": _latest(url)}
    rows = b.sql("SELECT vendor, amount FROM docs.vendors ORDER BY vendor").fetchall()
    assert rows == [("Acme", 100), ("Birch", 200), ("Cobalt", 300), ("Delta", 400)]
    assert b.sql("SELECT count(*) FROM docs.files").fetchall() == [(4,)]
    joined = b.sql("SELECT t.vendor, v.amount FROM beat t JOIN docs.vendors v USING (vendor) ORDER BY 1").fetchall()
    assert joined == [("Acme", 100), ("Birch", 200), ("Cobalt", 300)]
    b.close()
    with laceleaf.open(b.path) as again:   # the pin lives in the manifest
        assert again.sql("SELECT count(*) FROM docs.vendors").fetchall() == [(4,)]


def test_a_swapped_read_database_is_refused_before_any_row_is_returned(setup: Any, tmp_path: Path) -> None:
    _a, b, url = setup
    remote_dir = tmp_path / "remote"
    read = _manifest(remote_dir)["read"]
    db = remote_dir / "files" / read["file"]
    schema, _, table = read["relations"]["vendors"]["stored"].partition(".")
    con = duckdb.connect(str(db))
    con.execute(f'UPDATE "{schema}"."{table}" SET amount = 999 WHERE vendor = \'Acme\'')
    con.execute("CHECKPOINT")
    con.close()
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.attach("docs", url)
    assert e.value.code == "corrupt_blob"
    assert "docs" not in (b.store.manifest.get("attachments") or {})
    assert not list((tmp_path / "cache").rglob(read["file"]))


def test_e5_a_recipe_cites_the_edition_and_show_renders_its_page(setup: Any) -> None:
    a, b, url = setup
    b.attach("docs", url)
    _define(b)
    assert counts(b.plan()) == "beat_hits: 3 to run"
    b.refresh()
    hits = _hits(b)
    assert {v: n for v, (n, _) in hits.items()} == {"Acme": 100, "Birch": 200, "Cobalt": 300}
    h1 = _latest(url)
    assert all(c.startswith(f"{PREFIX}{h1}/") for _, c in hits.values())   # the edition id travels in the cite

    row = next(r for r in b["beat_hits"].rows() if r["amount"] == 100)
    cite = row["cite"][0]
    assert isinstance(cite, laceleaf.Citation) and cite.quote == "Acme total 100" and cite.page == 1
    assert str(cite) == hits["Acme"][1]
    assert "<img" in cite.show().markup
    acme = a.sql("SELECT unit_ref FROM files WHERE file = 'acme.pdf'").fetchall()[0][0]
    assert cite.page_image().read_bytes() == a.render_page(acme, page=1).read_bytes()
    assert b.read(hits["Birch"][1]).quote == "Birch total 200"
    assert b.origin(hits["Birch"][1]) == {"cite": hits["Birch"][1], "from": url}


def test_e6_moving_the_pin_reruns_only_rows_whose_keyed_slice_changed(setup: Any, tmp_path: Path) -> None:
    a, b, url = setup
    b.attach("docs", url)
    _define(b)
    b.refresh()
    h1 = _latest(url)
    assert sum(CALLS.values()) == 3

    # an unrelated vendor's file changes, and a new file arrives: nothing B reads moved
    h2 = _republish(a, tmp_path, url, {"Delta": 401, "Echo": 500}, "v2")
    assert h2 != h1
    moved = b.attach("docs", url)
    assert moved["edition"] == h2 and moved["previous"] == h1
    assert b.sql("SELECT count(*) FROM docs.vendors").fetchall() == [(5,)]
    assert counts(b.plan()) == "beat_hits: 3 reused"
    b.refresh()
    assert sum(CALLS.values()) == 3

    # the one keyed row changes: only that row reruns
    h3 = _republish(a, tmp_path, url, {"Acme": 150}, "v3")
    b.attach("docs", url)
    assert counts(b.plan()) == "beat_hits: 1 to run, 1 rerun (reference changed), 2 reused"
    b.refresh()
    assert dict(CALLS) == {"Acme": 2, "Birch": 1, "Cobalt": 1}
    hits = _hits(b)
    assert hits["Acme"][0] == 150 and hits["Acme"][1].startswith(f"{PREFIX}{h3}/")
    # the rows that did not rerun still cite the edition they were read from, and it still resolves
    assert hits["Birch"][1].startswith(f"{PREFIX}{h1}/")
    assert b.read(hits["Birch"][1]).quote == "Birch total 200"
    assert b.read(hits["Acme"][1]).quote == "Acme total 150"


def test_an_unkeyed_reference_into_an_edition_reruns_everything_when_the_pin_moves(setup: Any, tmp_path: Path) -> None:
    a, b, url = setup
    b.attach("docs", url)
    b.define("n", count_all, over="beat", reference="docs.vendors")
    b.refresh()
    assert b.sql("SELECT DISTINCT n FROM n").fetchall() == [(4,)]
    assert counts(b.plan()) == "n: 3 reused"
    _republish(a, tmp_path, url, {"Echo": 500}, "v2")
    b.attach("docs", url)
    assert counts(b.plan()) == "n: 3 to run, 3 rerun (reference changed)"


def test_the_pin_holds_while_upstream_moves_and_old_citations_resolve(setup: Any, tmp_path: Path) -> None:
    a, b, url = setup
    b.attach("docs", url)
    _define(b)
    b.refresh()
    old = _hits(b)["Acme"][1]
    b.snapshot("before")
    _republish(a, tmp_path, url, {"Acme": 150}, "v2")

    # B still reads the pinned edition, in this handle and a fresh one; an unpinned reader sees the new latest
    assert b.sql("SELECT amount FROM docs.vendors WHERE vendor = 'Acme'").fetchall() == [(100,)]
    with laceleaf.open(b.path) as fresh:
        assert fresh.sql("SELECT amount FROM docs.vendors WHERE vendor = 'Acme'").fetchall() == [(100,)]
        assert counts(fresh.plan()) == "beat_hits: 3 reused"
    with laceleaf.open(url) as reader:
        assert reader.sql("SELECT amount FROM vendors WHERE vendor = 'Acme'").fetchall() == [(150,)]

    b.attach("docs", url)
    b.refresh()
    assert _hits(b)["Acme"][1] != old
    with laceleaf.open(b.path, snapshot="before") as then:   # B as it stood, against the edition it pinned
        assert then.read(old).quote == "Acme total 100"
        assert "<img" in then.read(old).show().markup


def test_an_alias_that_collides_with_a_local_name_is_refused(setup: Any) -> None:
    _a, b, url = setup
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.attach("beat", url)
    assert e.value.code == "name_collision"
    for bad in ("main", "_laceleaf", "a.b", "", "x y"):
        with pytest.raises(laceleaf.LaceleafError) as e:
            b.attach(bad, url)
        assert e.value.code == "invalid_argument"
    b.attach("docs", url)
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.add_table("docs", pa.table({"id": [1]}), key="id")
    assert e.value.code == "name_collision"
    assert set(b.store.manifest["attachments"]) == {"docs"}


def test_an_unreachable_upstream_is_a_clear_error_and_a_cached_pin_still_works(setup: Any, tmp_path: Path) -> None:
    _a, b, url = setup
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.attach("docs", (tmp_path / "nowhere").as_uri())
    assert e.value.code == "unreachable" and "nowhere" in str(e.value)
    assert "docs" not in (b.store.manifest.get("attachments") or {})

    b.attach("docs", url)
    _define(b)
    b.refresh()
    cite = _hits(b)["Acme"][1]
    b.read(cite).page_image()   # fetches the original into the cache
    pinned = b.store.manifest["attachments"]["docs"]["edition"]
    shutil.move(tmp_path / "remote", tmp_path / "gone")
    b.close()

    with laceleaf.open(b.path) as again:
        assert again.sql("SELECT count(*) FROM docs.vendors").fetchall() == [(4,)]
        assert "<img" in again.read(cite).show().markup
        with pytest.raises(laceleaf.LaceleafError) as e:
            again.attach("docs", url)
        assert e.value.code == "unreachable" and "remote" in str(e.value)
        assert again.store.manifest["attachments"]["docs"]["edition"] == pinned


def test_e3_a_retained_publish_copies_only_the_cited_files(setup: Any, tmp_path: Path) -> None:
    _a, b, url = setup
    b.attach("docs", url)
    _define(b)
    b.refresh()
    kept_dir = tmp_path / "kept"
    sent = b.publish(kept_dir.as_uri(), retain=True)
    assert sent["retained"] == 3
    published = _manifest(kept_dir)
    web = published.get("web") or {}
    web_files = {
        Path(p).name
        for p in (
            *(web.get("relations") or {}).values(),
            *(web.get("status_relations") or {}).values(),
            *([web["citations"]] if web.get("citations") else ()),
        )
    }
    own = set(published["files"].values()) | {published["read"]["file"]} | web_files
    copies = {p.name for p in (kept_dir / "files").iterdir()} - own
    assert len(copies) == 3 and all(n.endswith(".pdf") for n in copies)   # the three cited PDFs, not Delta's
    assert sorted(published["retained"]) == sorted(copies)
    hits = _hits(b)
    locators = {loc["cite"]: loc for loc in published["citation_locations"]}
    assert set(locators) == {c for _, c in hits.values()}
    acme = locators[hits["Acme"][1]]
    assert acme["quote"] == "Acme total 100" and acme["page"] == 1 and acme["file"] in copies
    assert len(acme["boxes"]) == 1 and all(0 <= v <= 1 for v in acme["boxes"][0])


def test_e3_without_the_upstream_a_fresh_reader_renders_from_the_overlays_own_copies(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a, b, _file_url = setup
    url = "s3://test/desk"
    _mount_s3(monkeypatch, {url: tmp_path / "remote"})
    b.attach("docs", url)
    _define(b)
    b.refresh()
    cites = [c for _, c in sorted(_hits(b).values())]
    kept, linked = (tmp_path / "kept").as_uri(), (tmp_path / "linked").as_uri()
    b.publish(kept, retain=True)
    assert "retained" not in b.publish(linked)

    with laceleaf.open(kept, cache=tmp_path / "reader-up") as reader:   # upstream still there
        assert reader.read(cites[0]).quote == "Acme total 100"
        assert reader.origin(cites[0]) == {"cite": cites[0], "from": url}

    shutil.move(tmp_path / "remote", tmp_path / "gone")
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "fresh-cache"))
    with laceleaf.open(kept, cache=tmp_path / "reader-kept") as reader:
        for ref, quote in zip(cites, ("Acme total 100", "Birch total 200", "Cobalt total 300"), strict=True):
            got = reader.read(ref)
            assert got.quote == quote and got.page == 1 and len(got.highlights()) == 1
            assert "<img" in got.show().markup and got.page_image().stat().st_size > 0
            assert reader.origin(ref) == {"cite": ref, "from": kept}
        rows = {str(r["cite"][0]): r["cite"][0] for r in reader["beat_hits"].rows()}
        assert all(isinstance(rows[ref], laceleaf.Citation) for ref in cites)
        with pytest.raises(laceleaf.LaceleafError) as e:   # the desk's rows were never copied
            reader.sql("SELECT count(*) FROM docs.vendors")
        assert e.value.code == "unreachable"
    with laceleaf.open(linked, cache=tmp_path / "reader-linked") as reader:
        with pytest.raises(laceleaf.LaceleafError) as e:
            reader.read(cites[0])
        assert e.value.code == "unreachable"
        assert reader.origin(cites[0]) == {"cite": cites[0], "from": None}


@laceleaf.tool(columns={"amount": int})
def from_bb(row: Any) -> dict[str, Any] | None:
    """Read only `bb.vendors`, though `aa.vendors` is declared too."""
    hits = row.reference["bb.vendors"].project("amount, cite").fetchall()
    return {"amount": hits[0][0], "cite": hits[0][1]} if hits else None


@pytest.mark.parametrize("order", [("aa", "bb"), ("bb", "aa")])
def test_a_passed_on_citation_names_the_edition_it_was_read_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, str]
) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    editions = {}
    for alias, amount in (("aa", 100), ("bb", 900)):
        desk = laceleaf.open(tmp_path / f"desk-{alias}", create=True)
        desk.add_files("files", _write_pages(tmp_path / f"pdf-{alias}", {"Acme": amount}))
        desk.define("vendors", vendor_line, over=desk.pages("files"))
        desk.refresh()
        editions[alias] = desk.publish((tmp_path / f"remote-{alias}").as_uri())["edition"]
        desk.close()
    with laceleaf.open(tmp_path / "beat", create=True) as b:
        b.add_table("beat", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        for alias in ("aa", "bb"):
            b.attach(alias, (tmp_path / f"remote-{alias}").as_uri())
        b.define("hits", from_bb, over="beat", reference=[f"{alias}.vendors" for alias in order])
        b.refresh()
        amount, cite = b.sql("SELECT amount, cite[1] FROM hits").fetchone()
        assert amount == 900 and cite.startswith(f"{PREFIX}{editions['bb']}/")
        assert b.read(cite).quote == "Acme total 900"


def test_rendering_falls_back_to_the_retained_copy_when_the_upstream_lost_the_file(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a, b, _file_url = setup
    url = "s3://test/desk"
    _mount_s3(monkeypatch, {url: tmp_path / "remote"})
    b.attach("docs", url)
    _define(b)
    b.refresh()
    cite = _hits(b)["Acme"][1]
    kept = (tmp_path / "kept").as_uri()
    b.publish(kept, retain=True)
    aside = tmp_path / "pdfs-aside"
    aside.mkdir()
    for pdf in (tmp_path / "remote" / "files").glob("*.pdf"):   # manifest, read database and parts stay
        shutil.move(pdf, aside / pdf.name)
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "fresh-cache"))
    from laceleaf.media import byte_facts as cache
    from laceleaf.sources import remote

    cache.BYTE_FACTS.clear()
    with laceleaf.open(kept, cache=tmp_path / "reader") as reader:
        got = reader.read(cite)
        assert got.quote == "Acme total 100" and len(got.highlights()) == 1
        assert got.page_image().stat().st_size > 0 and "<img" in got.show().markup
        assert reader.origin(cite) == {"cite": cite, "from": kept}
        # the page text is cached under the edition's own copy of the file, which the overlay served
        here = Path(str(got.path)).stat()
        assert any(k[:2] == (here.st_dev, here.st_ino) and k[6] == "text" for k in cache.BYTE_FACTS._entries)
        assert remote.served_from(Path(str(got.path))) == kept and "fresh-cache" in str(got.path)
    with laceleaf.open(url, cache=tmp_path / "upstream-reader") as upstream:   # with no copy, a clear error
        acme = upstream.sql("SELECT unit_ref FROM files WHERE file = 'acme.pdf'").fetchone()[0]
        with pytest.raises(laceleaf.LaceleafError) as e:
            upstream.render_page(acme, page=1)
        assert e.value.code == "unreachable"


@laceleaf.tool(columns={"amount": int})
def from_overlay(row: Any) -> dict[str, Any] | None:
    hits = row.reference["beat.beat_hits"].project("amount, cite").fetchall()
    return {"amount": hits[0][0], "cite": hits[0][1]} if hits else None


@pytest.mark.parametrize("retain", [False, True])
def test_a_citation_an_overlay_carries_into_its_own_upstream_keeps_its_edition(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retain: bool
) -> None:
    _a, b, _file_url = setup
    url = "s3://test/desk"
    _mount_s3(monkeypatch, {url: tmp_path / "remote"})
    b.attach("docs", url)
    _define(b)
    b.refresh()
    beat_url = (tmp_path / "beat-remote").as_uri()
    b.publish(beat_url, retain=retain)
    acme = _hits(b)["Acme"][1]
    if retain:   # A's files go away; B's retained copy is what is left
        for pdf in (tmp_path / "remote" / "files").glob("*.pdf"):
            pdf.unlink()
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "c-cache"))
    with laceleaf.open(tmp_path / "third", create=True) as c:
        c.add_table("leads", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        c.attach("beat", beat_url)
        assert c.sql("SELECT cite[1] FROM beat.beat_hits WHERE amount = 100").fetchone() == (acme,)
        c.define("leads_hits", from_overlay, over="leads", reference="beat.beat_hits")
        c.refresh()
        cite = c.sql("SELECT cite[1] FROM leads_hits").fetchone()[0]
        assert cite == acme   # not edition/<B>/edition/<A>/...
        got = c.read(cite)
        assert got.quote == "Acme total 100" and "<img" in got.show().markup
        assert c.origin(cite) == {"cite": cite, "from": beat_url if retain else url}


@laceleaf.tool(columns={"text": str})
def page_words(page: Any) -> dict[str, Any]:
    return {"text": page.text(), "cite": page.cite(page.text())}


@laceleaf.tool(columns={"vendor": str, "amount": int})
def vendor_from_text(row: Any) -> dict[str, Any] | None:
    words = row["text"].split()
    quote = f"{words[1]} total {words[3]}"
    return {"vendor": words[1], "amount": int(words[3]), "cite": row.cite(quote, field="text")}


@laceleaf.tool(columns={"amount": int})
def from_both(row: Any) -> dict[str, Any]:
    (a_amount, a_cite), = row.reference["aa.vendors"].project("amount, cite").fetchall()
    (b_amount, b_cite), = row.reference["bb.vendors"].project("amount, cite").fetchall()
    return {"amount": a_amount + b_amount, "cite": [a_cite, b_cite]}


def test_a_chained_citation_walks_its_chain_inside_its_own_edition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    for alias, amount in (("aa", 100), ("bb", 900)):
        desk = laceleaf.open(tmp_path / f"desk-{alias}", create=True)
        desk.add_files("files", _write_pages(tmp_path / f"pdf-{alias}", {"Acme": amount}))
        desk.pages("files").run(page_words, into="page_text")
        desk.define("vendors", vendor_from_text, over="page_text")
        desk.refresh()
        desk.publish((tmp_path / f"remote-{alias}").as_uri())
        desk.close()
    with laceleaf.open(tmp_path / "beat", create=True) as b:
        b.add_table("beat", pa.table({"id": [1]}), key="id")
        for alias in ("aa", "bb"):
            b.attach(alias, (tmp_path / f"remote-{alias}").as_uri())
        b.define("both", from_both, over="beat", reference=["aa.vendors", "bb.vendors"])
        b.refresh()
        refs = [str(r) for r, in b.sql("SELECT cite FROM both_evidence ORDER BY cite").fetchall()]
        assert len(refs) == 2 and refs[0].split("/")[1] != refs[1].split("/")[1]   # two editions
        cites = {c.quote: c for c in map(b.read, refs)}
        assert set(cites) == {"Acme total 100", "Acme total 900"}
        for quote, cite in cites.items():
            for _ in range(2):   # the second walk is served from the per-object cache
                chain = cite.chain()
                assert len(chain) >= 2 and chain[-1].quote == f"Vendor {quote}" and chain[-1].page == 1
            assert cite.page == 1 and "<img" in cite.show().markup
        a, z = cites["Acme total 100"], cites["Acme total 900"]
        assert a._chain_cache is not None and z._chain_cache is not None
        assert a._chain_cache[0] != z._chain_cache[0]   # keyed on each edition's own bucket
        assert a.chain()[1:] != z.chain()[1:]


def test_the_outermost_overlays_kept_copy_serves_a_file_its_upstreams_lost(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a, b, _file_url = setup   # A is the desk, B the beat, C the third bucket
    url, beat_url = "s3://test/desk", "s3://test/beat"
    _mount_s3(monkeypatch, {url: tmp_path / "remote", beat_url: tmp_path / "beat-remote"})
    b.attach("docs", url)
    _define(b)
    b.refresh()
    third_url = (tmp_path / "third-remote").as_uri()
    b.publish(beat_url)   # B keeps no copies
    with laceleaf.open(tmp_path / "third", create=True) as c:
        c.add_table("leads", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        c.attach("beat", beat_url)
        c.define("leads_hits", from_overlay, over="leads", reference="beat.beat_hits")
        c.refresh()
        cite = c.sql("SELECT cite[1] FROM leads_hits").fetchone()[0]
        assert c.publish(third_url, retain=True)["retained"] == 1
    kept = _manifest(tmp_path / "third-remote")["retained"]
    assert len(kept) == 1 and (tmp_path / "third-remote" / "files" / kept[0]).exists()
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cold-cache"))
    with laceleaf.open(third_url, cache=tmp_path / "cold-reader") as reader:   # A and C both have it: A's original
        assert reader.origin(cite) == {"cite": cite, "from": url}
    (tmp_path / "remote" / "files" / kept[0]).unlink()   # only A's PDF goes
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "fresh-cache"))
    with laceleaf.open(third_url, cache=tmp_path / "reader") as reader:
        got = reader.read(cite)
        assert got.quote == "Acme total 100" and "<img" in got.show().markup
        assert reader.origin(cite) == {"cite": cite, "from": third_url}


def test_where_the_bytes_came_from_survives_a_reopen_with_the_same_cache(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a, b, _file_url = setup
    url = "s3://test/desk"
    _mount_s3(monkeypatch, {url: tmp_path / "remote"})
    b.attach("docs", url)
    _define(b)
    b.refresh()
    cite = _hits(b)["Acme"][1]
    kept = (tmp_path / "kept").as_uri()
    b.publish(kept, retain=True)
    for pdf in (tmp_path / "remote" / "files").glob("*.pdf"):
        pdf.unlink()
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "reader-cache"))
    for _ in range(2):   # the second open finds the file in the cache
        with laceleaf.open(kept, cache=tmp_path / "reader") as reader:
            assert reader.origin(cite) == {"cite": cite, "from": kept}
            assert "<img" in reader.read(cite).show().markup
    for record in (tmp_path / "reader-cache").rglob(".*.from"):   # a cache filled before records were kept
        record.unlink()
    with laceleaf.open(kept, cache=tmp_path / "reader") as reader:
        assert reader.origin(cite) == {"cite": cite, "from": "unknown"}


def test_attaching_the_upstream_too_does_not_hide_an_overlays_kept_copy(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a, b, url = setup   # A is the desk; B keeps A's cited PDFs
    b.attach("docs", url)
    _define(b)
    b.refresh()
    beat_url = (tmp_path / "beat-remote").as_uri()
    b.publish(beat_url, retain=True)
    acme = _hits(b)["Acme"][1]
    pdf = Path(str(b.read(acme).path)).name
    assert pdf in _manifest(tmp_path / "beat-remote")["retained"]
    (tmp_path / "remote" / "files" / pdf).unlink()   # A loses only the PDF; its manifest still reads
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "c-cache"))
    with laceleaf.open(tmp_path / "third", create=True) as c:
        c.add_table("leads", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        c.attach("beat", beat_url)
        c.attach("desk", url)   # attached, but the recipe reads only B
        c.define("leads_hits", from_overlay, over="leads", reference="beat.beat_hits")
        c.refresh()
        cite = c.sql("SELECT cite[1] FROM leads_hits").fetchone()[0]
        assert cite == acme
        assert c.origin(cite) == {"cite": cite, "from": beat_url}
        got = c.read(cite)
        assert got.quote == "Acme total 100" and len(got.highlights()) == 1 and "<img" in got.show().markup


def test_attaching_an_overlay_later_in_the_same_handle_finds_its_kept_copy(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a, b, url = setup
    b.attach("docs", url)
    _define(b)
    b.refresh()
    beat_url = (tmp_path / "beat-remote").as_uri()
    b.publish(beat_url, retain=True)
    pdf = Path(str(b.read(_hits(b)["Acme"][1]).path)).name
    (tmp_path / "remote" / "files" / pdf).unlink()
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "c-cache"))
    with laceleaf.open(tmp_path / "third", create=True) as c:
        c.add_table("beat", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        c.attach("docs", url)
        _define(c)
        c.refresh()
        cite = c.sql("SELECT cite[1] FROM beat_hits").fetchone()[0]
        assert c.origin(cite) == {"cite": cite, "from": None}
        c.attach("kept", beat_url)   # an overlay that kept the PDF
        assert c.origin(cite) == {"cite": cite, "from": beat_url}
        assert "<img" in c.read(cite).show().markup


def test_repinning_an_alias_to_a_mirror_of_the_same_edition_reads_from_the_mirror(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a, b, url = setup
    mirror_url = (tmp_path / "mirror").as_uri()
    shutil.copytree(tmp_path / "remote", tmp_path / "mirror")
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "b-cache"))
    first = b.attach("docs", url)
    _define(b)
    b.refresh()
    cite = _hits(b)["Acme"][1]
    for pdf in (tmp_path / "remote" / "files").glob("*.pdf"):   # only the original location loses its PDFs
        pdf.unlink()
    assert b.origin(cite) == {"cite": cite, "from": None}
    assert b.attach("docs", mirror_url)["edition"] == first["edition"]
    assert b.origin(cite) == {"cite": cite, "from": mirror_url}
    assert "<img" in b.read(cite).show().markup


def test_repinning_an_alias_to_a_new_endpoint_for_the_same_url_reads_from_it(
    setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from laceleaf.sources import remote
    shutil.copytree(tmp_path / "remote", tmp_path / "replica")
    target = "s3://test/desk"
    endpoints = {"https://first.invalid": tmp_path / "remote", "https://mirror.invalid": tmp_path / "replica"}
    real_connect = remote.connect
    monkeypatch.setattr(remote, "connect", lambda u, endpoint_url=None: (
        remote.FileRemote(endpoints[endpoint_url]) if u == target else real_connect(u, endpoint_url)))
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "reader-cache"))
    with laceleaf.open(tmp_path / "consumer", create=True) as reader:
        reader.add_table("beat", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        first = reader.attach("docs", target, endpoint_url="https://first.invalid")
        _define(reader)
        reader.refresh(strict=True)
        cite = _hits(reader)["Acme"][1]
        for pdf in (tmp_path / "remote" / "files").glob("*.pdf"):   # only the first endpoint loses its PDFs
            pdf.unlink()
        assert reader.origin(cite)["from"] is None
        assert reader.attach("docs", target, endpoint_url="https://mirror.invalid")["edition"] == first["edition"]
        assert reader.origin(cite)["from"] == target
        assert "<img" in reader.read(cite).show().markup
