"""A plain HTML review page opens a bucket document and seeks its accompanying recording."""
from conftest import make_pdf, make_wav
from ui_browser import needs_browser, page_html, run_browser, serve

import laceleaf_tools

PAGE = """
<laceleaf-filter for="files" key="label" empty>Unlabelled</laceleaf-filter>
<laceleaf-table id="files" key="file"><template><tr><td data-text="file"></td></tr></template></laceleaf-table>
<laceleaf-inspector id="inspector"></laceleaf-inspector><laceleaf-entry id="entry"></laceleaf-entry>
<laceleaf-gallery id="gallery"></laceleaf-gallery><laceleaf-page-viewer id="viewer"></laceleaf-page-viewer>
<laceleaf-text-view id="passage"></laceleaf-text-view><laceleaf-citation id="source"></laceleaf-citation>
<laceleaf-transcript id="transcript"></laceleaf-transcript><laceleaf-player id="player" audio></laceleaf-player>
<script type="module">
import {fileUrl, pageImageUrl} from "/laceleaf/ui/index.js";
const {rows, citation, audio} = window.DATA;
files.rows = rows;
files.addEventListener("row-click", ({detail: {row}}) => {
  inspector.data = {fields: [{name: "file", value: row.file, citations: [citation]}]};
});
entry.addEventListener("entry-submit", ({detail: {text}}) => {
  files.rows = rows.map(row => row.file === "agenda.pdf" ? {...row, label: text} : row);
});
gallery.items = [{key: citation.ref, src: pageImageUrl(citation.surface), label: citation.file}];
gallery.addEventListener("item-select", () => viewer.show(citation));
passage.text = citation.quote;
passage.spans = [{start: 0, end: citation.quote.length}];
passage.addEventListener("span-select", () => { source.citation = citation; });
player.src = fileUrl(audio);
transcript.segments = [{t0: 1, t1: 2, text: citation.quote}];
transcript.addEventListener("segment-select", ({detail: {t0}}) => player.seek(t0));
window.__ready = true;
</script>
"""

CHECK = """
main(async page => {
  await page.locator("#files").getByText("agenda.pdf", {exact: true}).click();
  assert.equal(await page.locator("#inspector input").inputValue(), "agenda.pdf");
  await page.locator("#gallery button").click();
  await page.waitForSelector("#viewer[data-state=loaded]");
  assert.deepEqual(await page.locator("#viewer").evaluate(v => v.highlights), DATA.citation.highlights);
  await page.locator("#passage mark").click();
  assert.equal(await page.locator("#source mark").textContent(), DATA.citation.quote);
  await page.waitForFunction(() => player.duration >= 2);
  await page.locator("#transcript .laceleaf-segment").click();
  await page.waitForFunction(() => Math.abs(player.time - 1) < 0.05);
  await page.locator("#entry input").fill("Reviewed");
  await page.locator("#entry input").press("Enter");
  await page.locator("laceleaf-filter button").click();
  assert.deepEqual(await page.locator("#files .tt-row:visible").allTextContents(), ["meeting.wav"]);
});
"""


@needs_browser
def test_document_and_recording_on_one_page(b, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    make_pdf(docs / "agenda.pdf", ["The budget passed"])
    b.sync_folder("docs", docs)
    laceleaf_tools.read_pages(b, "docs")
    (hit,) = b["page_text"].search("budget").rows()
    citation = b.cite(hit["unit_ref"], quote="budget").to_dict()

    wav = tmp_path / "meeting.wav"
    make_wav(wav, 3)
    b.add_files("recordings", [wav], root=tmp_path, copy=True)
    (audio,) = b["recordings"].rows()
    rows = [{"file": row["file"]} for row in (*b["docs"].rows(), audio)]
    data = {"rows": rows, "citation": citation, "audio": audio["unit_ref"]}
    with serve(b, page_html(PAGE, data)) as url:
        run_browser(CHECK, url, data, tmp_path)
