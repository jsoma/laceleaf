# laceleaf

laceleaf reads a folder of documents for a story: PDFs (scanned pages go through OCR), web pages, notes, spreadsheets, audio and video. It searches them, cites the exact words it found with their boxes on the page, and shows the page in a browser. A bucket remembers what was already done, so when files are added or changed, only those files are read again.

## Install

Python 3.12 or newer. From the checkout:

```bash
pip install -e ".[ocr,html]"     # base install plus OCR for scanned pages and web-page text
pip install -e ".[all]"          # every extra below
```

| Extra | Adds | For |
|---|---|---|
| `ocr` | `rapidocr`, `onnxruntime` | OCR of scanned pages (`laceleaf_tools.read_pages`, `ocr`) |
| `llm` | `litellm`, `jinja2` | LLM extraction (`laceleaf_tools.extract`, `find_mentions`), cluster labels, remote embeddings |
| `html` | `selectolax` | web pages: visible text and charset detection (`laceleaf_tools.html_text`, `parse_html`, `html_links`) |
| `e5` | `onnxruntime`, `tokenizers`, `huggingface-hub` | local multilingual embeddings (`embed(engine="e5_small")`) |
| `ann` | `usearch` | approximate nearest-neighbor vector search |
| `audio` | `av`, `faster-whisper` | transcription (`laceleaf_tools.transcribe_audio`) |
| `media` | `av` | audio and video clips, `laceleaf_tools.video_frames` |
| `s3` | `boto3` | publishing and opening buckets on `s3://` |

LLM calls go through LiteLLM: pass `model="provider/name"` (such as `"openai/gpt-4.1-mini"`) and set the provider's usual key variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...).

## Quickstart

```python
import laceleaf, laceleaf_tools

b = laceleaf.open("story.bucket", create=True)              # a directory; reopening it keeps all finished work
b.sync_folder("files", "docs", suffixes="pdf")           # mirror the folder: adds new, updates changed, drops deleted
laceleaf_tools.read_pages(b, "files")                       # every PDF page's text, OCR for scans -> b["page_text"]
hits = b["page_text"].search("harbor", snippets=True, highlights=True).rows()   # best first
cite = b.cite(hits[0]["unit_ref"], quote="harbor")       # cite.to_dict()["highlights"]: boxes of the quote
png = b.render_page(hits[0]["unit_ref"], page=hits[0]["page"])                  # Path to a PNG of that page
```

Each hit has `file`, `page`, `text`, `snippet`, `match_spans` and `highlights`, the boxes of every match as fractions of the page, origin top-left. Run the same lines again after the folder changes: only new and changed pages are read.

To show cited pages or play cited audio/video in a web app, mount `laceleaf.ui` (`ui.handle_http`, `ui.wsgi_app`, or `ui.asgi_app`) and drop `<laceleaf-page-viewer>` or `<laceleaf-player>` into your HTML. Read `help(laceleaf.ui)`, `src/laceleaf/ui/ELEMENTS.md`, and `src/laceleaf/example_app.py`.

## Common next steps

Tables. Load a CSV with a key and query it in SQL alongside the page text:

```python
b.add_table("vendors", "vendors.csv", key="vendor_id"); b.sql("SELECT name FROM vendors").fetchall()
```

LLM extraction. Fill a Pydantic model per file, with a citation for each value:

```python
b.run(laceleaf_tools.extract(schema=Payment, source=b["page_text"], model="openai/gpt-4.1-mini"), over="files", into="payments")
```

OCR again, in another language or for chosen pages:

```python
laceleaf_tools.ocr(b, "files", engine="rapidocr:ar", pages=b["files"].filter("file = 'scan.pdf'"))
```

Growing folder. Sync, then read only what changed (fast enough for a refresh button):

```python
b.sync_folder("files", "docs", suffixes="pdf"); laceleaf_tools.read_pages(b, "files")
```

Web pages and notes. Decode them, then search everything at once:

```python
b.sync_folder("web", "docs", suffixes="html"); b.run(laceleaf_tools.html_text, over="web", into="web_text")
b.search(["page_text", "web_text"], "harbor", snippets=True, highlights=True)
```

Sharing a bucket. Publish it, and open it read-only elsewhere:

```python
b.publish("s3://bucket/desk"); laceleaf.open("s3://bucket/desk")["page_text"].search("harbor")
```

CLI. Query a bucket from the shell (`laceleaf --help` lists every command):

```bash
laceleaf sql story.bucket "SELECT file, page FROM page_text WHERE text ILIKE '%harbor%'" --json
```

## Where to go next

- `help(laceleaf)`, `help(laceleaf_tools)`, `help(laceleaf.ui)`, and `help()` on any method: the API reference lives in the docstrings.
- [`src/laceleaf/AGENTS.md`](src/laceleaf/AGENTS.md): the pipeline, web components, corrections recipe and literal result shapes. It ships inside the package.
- [`src/laceleaf/example_app.py`](src/laceleaf/example_app.py): a short runnable web app using `ui.handle_http`, `<laceleaf-page-viewer>`, and a keyed bucket table for corrections.
- [`src/laceleaf/llms.txt`](src/laceleaf/llms.txt): one line per public entry point.
- [`examples/`](examples/): decision tables, search, and newsroom scenario scripts.
- [GLOSSARY.md](GLOSSARY.md): the words laceleaf uses in its API and output.

## Tests

```bash
pip install -e ".[all]" --group dev
pytest -q                     # everything
pytest -q -m "not slow"       # skips scale, performance and example tests
```

### Geocode a table

Set `GEOCODIO_API_KEY` in the environment. Each distinct address sent may incur a charge.
To reuse lookups, save a keyed address table and use a separate output layer per provider and settings.

```python
addresses = b.add_table("addresses", b.sql("SELECT DISTINCT address FROM permits WHERE address IS NOT NULL"), key="address")
locations = addresses.run(laceleaf_tools.geocode(provider="geocodio"), into="locations_geocodio")
```

[Geocodio](https://www.geocod.io/docs/) and [Mapbox](https://docs.mapbox.com/api/search/geocoding/) use native batch requests.
Mapbox uses permanent storage and requires an eligible account and `MAPBOX_API_KEY`.
Install `laceleaf[geocode]` for Google, HERE, OpenCage, Photon or Nominatim.
For bulk use, point Photon or Nominatim at your own server with `base_url=`.
Use `parallel=` for concurrency and `rate_limit=` for call starts per second across a run.
Return `unit.failure(message)` for individual errors alongside successful `unit.result(...)` entries.
A rerun retries failures. A timeout may still mean a provider processed and billed the request.
