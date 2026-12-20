"""Media clips, time-range citations, and made documents (laceleaf.Document)."""
import pytest
from conftest import make_pdf, make_wav

import laceleaf


def test_clips_and_time_range_citations(b, tmp_path):
    wav = make_wav(tmp_path / "talk.wav", 2.5)
    b.add_files("audio", [wav])

    clips = b.clips("audio", seconds=1).fetchall()
    assert len(clips) == 3
    assert [(round(c[2], 2), round(c[3], 2)) for c in clips] == [(0.0, 1.0), (1.0, 2.0), (2.0, 2.5)]

    for bad in (0, -1, True, float("nan")):
        with pytest.raises(laceleaf.LaceleafError) as e:
            b.clips("audio", seconds=bad)
        assert e.value.code == "invalid_argument"

    @laceleaf.tool(columns={"label": str})
    def hear(clip):
        return {"label": f"c{clip.t0:.0f}", "cite": clip.cite("spoken", t0=clip.t0, t1=clip.t1)}

    assert b.run(hear, over=b.clips("audio", seconds=1), into="heard").summary.with_results == 3
    cite = b.sql("SELECT cite FROM heard WHERE label = 'c1'").fetchone()[0]
    ev = b.read(cite)
    assert (ev.t0, ev.t1, ev.quote, ev.text) == (1.0, 2.0, "spoken", None)

    # Out-of-window time range fails that unit
    @laceleaf.tool(columns={"label": str})
    def bad_range(clip):
        return {"label": "bad", "cite": clip.cite("x", t0=clip.t0, t1=clip.t1 + 5.0)}

    sb = b.run(bad_range, over=b.clips("audio", seconds=1), into="bad_heard").summary
    assert sb.failed == 3

    # Replacing audio file invalidates old time-range citation
    make_wav(wav, 1.0)
    b.add_files("audio", [wav])
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.read(cite)
    assert e.value.code == "gone"


def test_made_documents_pages_and_new_document(b, tmp_path):
    pdf = make_pdf(tmp_path / "packet.pdf", ["Agenda cover", "Item A budget", "Item B zoning"])
    b.add_files("packets", [pdf])

    @laceleaf.tool(columns={"kind": str, "doc": laceleaf.Document})
    def split(file):
        yield {"key": "item_a", "kind": "slice", "doc": file.pages(2, 3)}
        yield {"key": "snap", "kind": "image", "doc": file.new_document(
            b"\x89PNG\r\n\x1a\nfake", name="snap.png", cite=file.cite("Agenda cover", page=1))}

    assert b.run(split, over="packets", into="items").summary.with_results == 1
    assert b.sql('SELECT count(*) FROM "items.doc"').fetchone()[0] == 2
    assert len(b.pages("items.doc").fetchall()) == 2

    # Downstream tool reads pages of the made PDF and cites back to its parent page
    @laceleaf.tool(columns={"word": str})
    def scan(page):
        if "budget" in page.text():
            return {"word": "budget", "cite": page.cite("budget")}
        return []

    assert b.run(scan, over=b.pages("items.doc"), into="found").summary.with_results == 1
    cite = b.sql("SELECT cite FROM found").fetchone()[0]
    ev = b.read(cite)
    assert ev.quote == "budget" and ev.page == 1
    parent = b.read(ev.parent)
    assert parent.page == 2 and "Item A budget" in parent.text

    # Cannot drop made collection directly; dropping the owning layer drops it
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.drop("items.doc")
    assert e.value.code == "invalid_argument"

    b.drop("found")
    b.drop("items")
    with pytest.raises(laceleaf.LaceleafError) as e:
        b.pages("items.doc")
    assert e.value.code == "unknown_name"
