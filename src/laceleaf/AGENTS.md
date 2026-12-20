# laceleaf for agents

Every Python block below runs in order on a `docs/` folder (`tests/test_agents_md.py`).
More detail: `help(laceleaf)`, `help(laceleaf_tools)`, `help(laceleaf.ui)`, `ui/ELEMENTS.md`, `example_app.py`, and `llms.txt` next to this file.

## 1. Pipeline

```python
import laceleaf, laceleaf_tools
from laceleaf import ui

b = laceleaf.open("project.bucket", create=True)
b.sync_folder("files", "docs")
laceleaf_tools.read_pages(b, "files")
hits = b["page_text"].search('"water main"', snippets=True, highlights=True).rows()
png = b.render_page(hits[0]["unit_ref"], page=hits[0]["page"])
```
Reruns skip unchanged files; `b.status()`, `b.errors()`, and `b.snapshot("before-edits")` inspect or version a bucket.

## 2. Mixed formats

```python
b.run(laceleaf_tools.html_text, over="files", into="web_text")
b.run(laceleaf_tools.plain_text, over="files", into="notes")
all_hits = b.search(["page_text", "web_text", "notes"], "harbor", snippets=True, highlights=True).rows()
text = b["web_text"].filter("file = ?", params=["press.html"]).rows()[0]["text"]
```

## 3. Cite and keyed table

```python
row = hits[0]
c = b.cite(row["unit_ref"], quote="water main")
saved = b.add_table("clips", [{"id": 1, "cite": c}], key="id", mode="append")
b.close()
b = laceleaf.open("project.bucket")
reopened = b.read(b["clips"].rows()[0]["cite"]).to_dict()
```
Save the `Citation` itself, not `c.ref` text. Pass `at=offset` if a quote appears twice; `sequence="id"` auto-numbers keys.

## 4. File-spanning extraction and saved corrections

```python
from pydantic import BaseModel

class Record(BaseModel):
    project: str | None = None
    amount: float | None = None

b.run(laceleaf_tools.extract(schema=Record, model="anthropic/claude-haiku-5-5", input="selection"),
      over=b["page_text"], group_by="file", into="records")
records = b["records"].to_records()
b.add_table("fixes", [{"file": records[0]["file"], "field": "amount", "value": "0"}], key=["file", "field"], mode="append")
```
Drop `input=`/`group_by=` for per-page extraction; see `example_app.py` for SQL `COALESCE` overlays and `delete_rows`.

## 5. Audio transcription and playback

```python
b.run(laceleaf_tools.transcribe_audio, over="files", into="transcripts")
thits = b["transcripts"].search("harbor", snippets=True).rows()
audio_url = ui.file_url(thits[0]["input_unit_ref"])
peaks_url = ui.peaks_url(thits[0]["input_unit_ref"])
segs = b["transcripts"].filter("file = ?", params=[thits[0]["file"]]).order("segment").rows()
```
In notebooks, `b.cite(unit_ref, t0=, t1=).show()` plays that clip inline (needs `laceleaf[media]`).

## 6. Re-OCR (wrong script or garbled PDF text layer)

```python
laceleaf_tools.ocr(b, "files", engine="rapidocr:auto")
```
Pass `pages=b["files"]` for whole files, or `engine="rapidocr:<script>"` and `reuse=False` (`help(laceleaf_tools.ocr)`).
To use your own OCR, `laceleaf_tools.register_ocr_engine("mine", fn)` then `engine="mine"`; `unregister_ocr_engine("mine")` removes it.

## 7. Web pages (`laceleaf.ui`)

Use the standalone `laceleaf.ui` components for documents, media, and review forms. See `ui/ELEMENTS.md` for the tags and events, or `example_app.py` for a page backed by a bucket.
In an HTTP handler’s `do_GET`, use `if ui.handle_http(self, b): return` to serve bucket routes.

## 8. Rules

1. Use `b.sync_folder` for changing folders (bucket beside or inside `--data`), and write a `@laceleaf.tool` (`help(laceleaf.tool)`) for unsupported formats instead of bypassing the bucket.
2. Use `laceleaf` for PDF text, OCR, search, page images, and transcription, and `laceleaf.ui` for highlight boxes, players, transcripts, and citation cards; do not reimplement them.
3. Save user edits in a keyed table (`mode="append"`), not JSON sidecars; pass `types=` only to pre-create an empty table (or when a first batch is all None). Record a person's verdict on a result (correct / incorrect, a note, per column) with `b.review(layer, ref, verdict)`, not a table of your own, so every tool reads it from `<layer>_reviews`.
4. Finish OCR before serving if startup search needs scans (`read_pages(..., ocr=None)` only when partial search is fine).
5. Search: bare words AND, `OR` for any, quote `"phrases"`. Index rows with `rel.rows()[0]`, not `rel[0]`.
6. Only `laceleaf`, `laceleaf_tools` (alias `laceleaf.tools`), `laceleaf.ui`, and `laceleaf.offline` are public.
