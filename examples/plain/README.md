# Two pages on plain servers

Each page is a Python server on the standard library's `http.server` plus an HTML page that reads and writes with
`fetch`. The server has a dict of SQL reads (`GET /api/<name>?file=...`), a few write actions
(`POST /api/<action>`), and hands media and waveform peaks to `laceleaf.ui.handle_http` (`/laceleaf/file/<ref>`,
`/laceleaf/peaks/<ref>`). Copy a server and its page and change them.

| Page | What it does | Stores |
|---|---|---|
| `speakers_server.py` + `speakers.html` | Name the speakers of a recording: name a whole voice (Enter) or one section (Shift+Enter), mark a section unknown (`?`), mark problems, add notes at the playhead (Alt+N). | `section_names`, `voice_names`, `clip_notes` |
| `clips_server.py` + `clips.html` + `clips.js` | Tag transcript passages, filter by tag, add notes at the playhead (Alt+N), download tagged passages and notes as CSV (`/clips.csv`). | `clip_tags`, `clip_notes` |

Both servers create their tables empty at first start. They share `clip_notes`, so a note added on one page shows
on the other, and both can run on one bucket at the same time.

The elements (`<laceleaf-player>`, `<laceleaf-table>`, `<laceleaf-filter>`, `<laceleaf-entry>`) and their CSS come from
`laceleaf.ui`, which `ui.handle_http` serves at `/laceleaf/ui/index.js` and `/laceleaf/ui/laceleaf-ui.css`
(`src/laceleaf/ui/ELEMENTS.md` documents them). Each page links the CSS and imports `index.js` on one line, marked in
`speakers.html` and `clips.js`.

## Start them

From a checkout:

```
PYTHONPATH=src python examples/plain/build_fixture.py /tmp/x.bucket
PYTHONPATH=src python examples/plain/speakers_server.py /tmp/x.bucket --port 8001
PYTHONPATH=src python examples/plain/clips_server.py /tmp/x.bucket --port 8002
```

`build_fixture.py` makes a test bucket in a few seconds: `rec1.mp4` and `rec2.mp4` (synthetic audio and video) with
`sections`, `transcripts` and `voice_guesses`. On a bucket of your own, speakers needs `files` holding audio or
video, `sections` (`section_id`, `file`, `t0`, `t1`, `voice`), `transcripts` (`file`, `t0`, `t1`, `text`) and
`voice_guesses` (`file`, `voice`, `name`, `confidence`, `two_people_score`, `quote`); clips needs `files` and
`transcripts` with a `transcript_id` key. Each server prints its URL; `--port 0` picks a free port.

## Check

```
node examples/plain/check.mjs http://127.0.0.1:8001/ http://127.0.0.1:8002/ [shots-dir]
```

On a new fixture bucket it loads each page in headless Chrome, plays, names a voice (speakers) or tags a passage and
adds a note (clips), reloads, and checks the decisions are still there and no console error was logged.
`browser.mjs` finds Playwright and Chrome: `LACELEAF_PLAYWRIGHT` names a `node_modules` holding `playwright-core`,
`LACELEAF_CHROME` a Chrome executable.
