# Laceleaf web components and routes (`laceleaf.ui`)

Laceleaf ships zero-build web components and a framework-agnostic route helper (`laceleaf.ui`).

- **Viewers:** `<laceleaf-page-viewer>` (pages, scans, images), `<laceleaf-player>` (audio, video), `<laceleaf-text-view>` (text with marked spans), `<laceleaf-inspector>` (one row's fields, editable).
- **Lists:** `<laceleaf-table>` with `<laceleaf-filter>`, `<laceleaf-gallery>` (thumbnails of anything), `<laceleaf-transcript>` (lines on one recording's clock).
- **Small pieces:** `<laceleaf-citation>` (the cited spots behind a value), `<laceleaf-entry>` (type a name or tag).

Each takes plain data, emits DOM events, and draws no layout around itself. The components work standalone in any HTML page from plain URLs and JSON data (making zero implicit `/laceleaf/*` requests), or backed by a Laceleaf bucket through `ui.handle_http`, `ui.wsgi_app`, or `ui.asgi_app`.

## Routes (`laceleaf.ui`)

Mount once in stdlib `http.server` (`if ui.handle_http(self, bucket): return`), Flask/WSGI (`ui.wsgi_app(bucket)`), or FastAPI/ASGI (`ui.asgi_app(bucket)`):

| Route | Python URL builder | Response |
|---|---|---|
| `GET /laceleaf/page/<unit_ref>?page=1&dpi=150` | `ui.page_url(unit_ref, page=1, dpi=150)` | Rendered PNG page image |
| `GET /laceleaf/file/<unit_ref>` | `ui.file_url(unit_ref)` | Original file with HTTP `Range` (`206`) for audio/video seeking |
| `GET /laceleaf/peaks/<unit_ref>` | `ui.peaks_url(unit_ref)` | Cached waveform peaks JSON (`{peaks, duration}`) |
| `GET /laceleaf/citation?ref=...` | `ui.citation_url(ref)` | `bucket.read(ref).to_dict(highlights=True)` JSON |
| `GET /laceleaf/crop?ref=...&pad=0.35&dpi=150` | `ui.crop_url(ref, pad=0.35, dpi=150)` | Cached PNG cropped around the citation's highlight boxes with relative padding `pad` (in `[0, 2]`, default `0.35`) |
| `GET /laceleaf/citations?ref=…&ref=…` | Repeated ref parameters | Ordered `citations` array with per-ref status. Simultaneous `<laceleaf-citation>` requests share batches. |
| `GET /laceleaf/text?relation=…&column=…&unit_ref=…&start=…` | `tv.open(…)` | `{start, total, text}` in Unicode code points |
| `GET /laceleaf/ui/<asset>` | `ui.ui_url("index.js")` | Static JS/CSS (`codemirror-LICENSE.txt`, `codemirror-text-view.js`, `index.js`, `laceleaf-base.css`, `laceleaf-citation.js`, `laceleaf-client.js`, `laceleaf-entry.js`, `laceleaf-filter.js`, `laceleaf-gallery.js`, `laceleaf-inspector.js`, `laceleaf-offsets.js`, `laceleaf-page-viewer.js`, `laceleaf-player.js`, `laceleaf-table.js`, `laceleaf-text-view.js`, `laceleaf-transcript.js`, `laceleaf-ui.css`) |

To vendor the JS/CSS into a static build or another server without Laceleaf routes, run `laceleaf ui copy DEST` or `ui.copy_assets(dest)`.

```html
<link rel="stylesheet" href="/laceleaf/ui/laceleaf-ui.css">
<script type="module" src="/laceleaf/ui/index.js"></script>
```

## `connect()`: one client for a live bucket or a published edition

`laceleaf-client.js` exports `connect(source, options)`. `source` is either a route prefix served by `ui.handle_http` (such as `/laceleaf`) or the folder (or URL) that `b.publish("file://...")` or `b.publish("s3://...")` wrote. `connect` reads `<source>/latest`; if that names a manifest, the client reads the published edition, otherwise it calls the live routes. Pass `{kind: "live"}` to skip that request.

The client has the same methods in both cases. Each returns a promise.

| Method | Live bucket | Published edition |
|---|---|---|
| `query(sql, params, {limit})` | `POST /laceleaf/query`; resolves to `{columns, rows, truncated, revision}` | DuckDB-WASM over the edition's Parquet files; each relation is a view where the live bucket's DuckDB has it (`alice.housing.words` is `"alice__housing"."words"`; `relationRef(name)` builds that reference). `params` must be an array. Resolves to `{columns, rows, truncated}` |
| `save(table, rows, {key, partial, deleteKeys, expectedUnitRefs})` | `POST /laceleaf/tables/<table>/rows`; resolves to the summary, including on a 409 conflict | Rejects: the edition is read-only |
| `review(layer, target, verdict, {aspect, note, reviewer, sample})` | `POST /laceleaf/reviews`; resolves to `{review_id, revision}` | Rejects: the edition is read-only |
| `watch(onChange)` | Polls `GET /laceleaf/revision` every 1.5 s (paused while the tab is hidden) and calls `onChange(revision)` when it moves; returns a stop function | Returns a stop function and never calls `onChange` |
| `citation(ref)` | `GET /laceleaf/citation` | The same JSON, read from the edition's citations file |
| `pageImage(ref, page, {dpi})` | The `/laceleaf/page/...` URL | A PNG data URL of the page drawn with PDF.js; images resolve to their file URL |
| `fileUrl(ref)` | The `/laceleaf/file/...` URL | The file's URL under `files/` in the edition |
| `text({relation, column, unitRef, start})` | `GET /laceleaf/text` | The same `{start, total, text}`, from DuckDB-WASM |

The published side loads DuckDB-WASM and PDF.js from jsDelivr the first time it needs them. To serve them yourself, pass `{duckdb: "<module URL>", pdfjs: "<pdf.mjs URL>", pdfjsWorker: "<pdf.worker.mjs URL>"}`. Queries read the Parquet files with HTTP range requests, so a query fetches the parts it needs; on a server without range support each file a query touches is read whole.

`<laceleaf-page-viewer>`, `<laceleaf-text-view>`, `<laceleaf-citation>` and `<laceleaf-map>` take a `client` property. When it is set, they ask the client for citations, page images, text windows and map points instead of requesting `prefix` routes. `<laceleaf-map>` with a `client` and a `table` plots exact locations from a `point` struct column or `lat`/`lon` columns, up to 5,000 locations; its `query` attribute is not used.

```html
<laceleaf-citation id="cite"></laceleaf-citation>
<script type="module">
  import { connect } from "./laceleaf-client.js";
  import "./laceleaf-citation.js";

  const client = await connect(location.search.includes("live") ? "/laceleaf" : "./edition/");
  const { rows } = await client.query('SELECT vendor FROM "found" LIMIT 1');
  const cite = document.querySelector("#cite");
  cite.client = client;
  cite.ref = rows[0][0];
</script>
```

## Theming and customizing

Every rule in `laceleaf-ui.css` and `laceleaf-base.css` sits inside `@layer laceleaf`, so normal page styles override it without `!important`. Pick one of three paths depending on how much of Laceleaf's default look you want to keep:

1. **Restyle the default theme with tokens (`laceleaf-ui.css`):** Load `/laceleaf/ui/laceleaf-ui.css` and override custom properties on `:root` (or on a single component).
   - **Typography and shape:** `--laceleaf-font`, `--laceleaf-font-mono`, `--laceleaf-radius` (default `0px`).
   - **Surfaces, ink, and borders:** `--laceleaf-bg`, `--laceleaf-bg-muted`, `--laceleaf-bg-selected`, `--laceleaf-text`, `--laceleaf-text-muted`, `--laceleaf-border`, `--laceleaf-accent`, `--laceleaf-focus`.
   - **Highlights and status:** `--laceleaf-highlight`, `--laceleaf-highlight-bg`, `--laceleaf-highlight-active`, `--laceleaf-highlight-active-bg`, `--laceleaf-warn-text`, `--laceleaf-warn-bg`, `--laceleaf-warn-border`, `--laceleaf-bad-text`.
   - **Timeline and sizing:** `--laceleaf-band`, `--laceleaf-band-fg`, `--laceleaf-band-current`, `--laceleaf-wave`, `--laceleaf-wave-played` (optional played-progress waveform colour), `--laceleaf-playhead`, `--laceleaf-marker`, `--tp-media-width`, `--tp-map-height`, `--tp-lane-height`, `--tp-compact-height`, `--tp-band-height`, `--tc-page-width`.

   Dark mode preset (keeps highlights readable over white scanned PDF pages by setting `--laceleaf-highlight-bg` independently from `--laceleaf-highlight`):

   ```css
   :root {
     --laceleaf-bg: #111318;
     --laceleaf-bg-muted: #1a1d24;
     --laceleaf-bg-selected: #172554;
     --laceleaf-text: #f1f5f9;
     --laceleaf-text-muted: #94a3b8;
     --laceleaf-border: #2a2f3a;
     --laceleaf-accent: #38bdf8;
     --laceleaf-highlight: #d97706;
     --laceleaf-highlight-bg: rgba(245, 158, 11, 0.28);
     --laceleaf-highlight-active: #ea580c;
     --laceleaf-highlight-active-bg: rgba(234, 88, 12, 0.32);
     --laceleaf-radius: 6px;
     --laceleaf-band: #334155;
     --laceleaf-band-fg: #e2e8f0;
     --laceleaf-band-current: #38bdf8;
   }
   ```

   Editorial light preset (warm paper canvas, serif display, vermilion accent, subtle rounding):

   ```css
   :root {
     --laceleaf-font: "Inter", system-ui, sans-serif;
     --laceleaf-bg: #ffffff;
     --laceleaf-bg-muted: #f5f2eb;
     --laceleaf-bg-selected: #fff1eb;
     --laceleaf-text: #1c1917;
     --laceleaf-text-muted: #57534e;
     --laceleaf-border: #e5e0d8;
     --laceleaf-accent: #c2410c;
     --laceleaf-highlight: #ea580c;
     --laceleaf-highlight-bg: rgba(234, 88, 12, 0.16);
     --laceleaf-highlight-active: #9a3412;
     --laceleaf-highlight-active-bg: rgba(154, 52, 18, 0.24);
     --laceleaf-radius: 4px;
   }
   ```

2. **Bring your own design system or Tailwind (`laceleaf-base.css`):** Load `/laceleaf/ui/laceleaf-base.css` instead of `laceleaf-ui.css`. It keeps only required structural mechanics (overlay box positioning, waveform/timeline geometry, transcript scrolling, gallery grid/strip layout, `[hidden]` suppression) with zero colors, borders, radii, or typography chrome to undo. If you combine `laceleaf-ui.css` with Tailwind v4, declare `@layer laceleaf, theme, base, components, utilities;` before importing Tailwind so utility classes outrank `@layer laceleaf`.

   ```html
   <link rel="stylesheet" href="/laceleaf/ui/laceleaf-base.css">
   <script type="module" src="/laceleaf/ui/index.js"></script>
   ```

3. **Copy and edit locally (`laceleaf ui copy`):** Run `laceleaf ui copy static/laceleaf` (or `ui.copy_assets("static/laceleaf")`) to vendor every JS and CSS file into your own app and edit them directly. Re-running skips existing files unless `--force` is passed.

**Global hotkeys alongside Laceleaf components:** Interactive components call `e.preventDefault()` on keys they handle (such as Space, Enter, or arrows) without calling `stopPropagation()`. If your page registers global `keydown` shortcuts (`Space`, `Delete`, `j`/`k`), return early when `e.defaultPrevented` is true or when `e.target.closest("input, textarea, select, [contenteditable], laceleaf-table, laceleaf-gallery, laceleaf-transcript, laceleaf-entry")` matches.

## `<laceleaf-page-viewer>`: document page with highlight boxes

Set `viewer.zoom = 2` to double the frame width and request 300 dpi from the Laceleaf page route. Reset with `viewer.zoom = 1` to use the original URL (default 150 dpi). Put the viewer in a scrolling container.

Standalone (plain image URL or `data:` URI, zero server requests):

```html
<laceleaf-page-viewer id="viewer" src="page.png"></laceleaf-page-viewer>
<script type="module">
  // Pass a plain Citation.to_dict() object (sets highlights and quote caption; null clears):
  viewer.citation = { quote: "water main", file: "minutes.pdf", page: 2, highlights: [{ x0: 0.1, y0: 0.2, x1: 0.5, y1: 0.25 }] };
  // Or set raw normalized boxes directly (0..1, top-left origin):
  viewer.highlights = [{ x0: 0.1, y0: 0.2, x1: 0.5, y1: 0.25, label: "water main" }];
</script>
```

With a Laceleaf server (`ui.handle_http`), `viewer.show(hit)` accepts a `search(..., highlights=True).to_records()` row, a citation dict, or a citation `ref` string, sets the page image and boxes, and scrolls to the first match:

```js
viewer.show(hit);
viewer.note = hit.garbled ? "Stored text looks garbled; search may miss words." : null;
```

- **Attributes / properties:** `src`, `note`, `highlights` (optional `id` and `kind` on each box are copied to `data-id` and `data-kind` on `.laceleaf-page-box`), `citation`, `active`, `prefix` (default `"/laceleaf"`, used only by `show()`).
- **Methods:** `show(hitOrCitation, { dpi, silent })`, `reload()`, `scrollToHighlight(index)`. Given nothing showable (an empty list, or citations without a page image), `show()` clears the viewer, returns `false`, and logs a `console.warn`; pass `silent: true` when an empty list is expected, to skip the warning.
- **Events:** `laceleaf-highlight-select` (`{ index, box }`, cancelable), `laceleaf-page-error` (`{ src }`).

## `<laceleaf-player>`: audio/video player with waveform and timeline bands

Use `player.open({src, audio, peaksSrc})` to switch media and waveform in one operation. The media element preloads metadata. Omit `peaksSrc` for no waveform.

Pure media component: `src` is always a media URL (HTTP `Range` support is required for seeking); peaks come from `.peaks` (`{ peaks, duration }` or `[0.1, ...]`) or an optional `peaks-src` URL.

```html
<laceleaf-player id="player" audio keys src="/laceleaf/file/files:1.0" peaks-src="/laceleaf/peaks/files:1.0" label-key="speaker"></laceleaf-player>
<script type="module">
  player.rows = [{ id: "s1", t0: 1.2, t1: 4.8, speaker: "Chair" }];
  player.playRange(1.2, 4.8);
</script>
```

- **Attributes:** `src`, `peaks-src`, `audio` (toggles `<audio>` vs `<video>` and hides video box), `stacked` (a video sits above the timeline at the player's full width, capped at `60cqh` tall; no effect with `audio`), `compact` (single-row bar with Play, full-height waveform lane using `--tp-compact-height`, time readout, and `.tp-extra`, hiding the overview map, ticks, loop, rate, step buttons, and empty bands; defaults to the full duration when `rows` is empty), `keys` (Space play/pause, arrows seek; the page-wide key listener is removed when the player leaves the page), `label-key`, `band-attrs`.
- **Properties:** `src`, `audio`, `compact`, `stacked`, `rows` (`[{ t0, t1, ... }]`), `markers` (`[{ t, label?, ... }]`), `peaks`, `current`, `currentRow`, `time`, `duration`, `paused`, `loop`, `rate`, `view`. Set `--laceleaf-wave-played` on the element or `:root` to colour the played portion of the waveform differently from `--laceleaf-wave`.
- **Methods:** `playRange(t0, t1)`, `seek(t)`, `play()`, `pause()`, `toggle()`, `step(dir)`, `rangeAt(t)`, `redraw()` (re-draws timeline and waveform canvas, e.g. after a CSS `transform: scale()` change on an ancestor).
- **Events:** `time-change` (`{ t, duration, paused }`), `range-change` (`{ id, row, cause, t }`), `play-state` (`{ paused }`), `marker-click` (`{ index, marker, t }`).

## `<laceleaf-transcript>`: scrollable timed transcript reader

Standalone transcript list with timestamps and optional speakers; pairs with `<laceleaf-player>` or native `<audio>`/`<video>` via `time` and `segment-select`, or works alone without media.

```html
<laceleaf-transcript id="tx"></laceleaf-transcript>
<script type="module">
  tx.segments = [{ t0: 1.2, t1: 4.8, speaker: "Chair", text: "Call to order." }];
  tx.time = 2.0; // highlights the covering segment and scrolls unless the reader scrolled manually
  tx.addEventListener("segment-select", (e) => player.playRange(e.detail.t0, e.detail.t1));
</script>
```

- **Attributes / properties:** `segments` (`[{ t0, t1, text, speaker?, id?, ref? }]`), `time` (seconds or `null`), `active` (segment index or `null`), `activeSegment` (read-only).
- **Methods:** `scrollToSegment(index)`.
- **Events:** `segment-select` (`{ index, segment, t0, t1 }`, cancelable).

## `<laceleaf-text-view>`: text passage with marked spans

For a long cell, call `await tv.open({relation, column, unit_ref}, {start: 0, spans})`. This reads up to 20,000 code points per request from `GET /laceleaf/text?relation=…&column=…&unit_ref=…&start=…` and provides Previous, Next and citation jumps. Remote span offsets count code points from the beginning of the cell. `await tv.showSpan(i)` loads the relevant window. Assigning `.text` resumes local display.

Displays plain text, HTML text, OCR text, or table cell text with `<mark>` highlights, using Python code-point offsets by default (`pyToJs` / `spanToJs` exported from `laceleaf-offsets.js` and `index.js`).

```html
<laceleaf-text-view id="tv"></laceleaf-text-view>
<script type="module">
  tv.text = "🎉 Approved budget amendment.";
  tv.spans = [{ start: 2, end: 10, label: "match" }];
  tv.addEventListener("span-select", (e) => console.log(e.detail.span));
</script>
```

- **Attributes / properties:** `text`, `spans` (`[{ start, end, label?, id?, kind? }]`), `offsets` (`"py"` default or `"js"`), `window` (`{ start, end }` or `null`), `active` (span index or `null`), `dir` (optional explicit `"rtl"` or `"ltr"`, overriding the default per-paragraph `"auto"` direction).
- **Methods:** `scrollToSpan(index, opts?)`.
- **Events:** `span-select` (`{ index, span }`, cancelable).

## `<laceleaf-gallery>`: thumbnail grid or horizontal filmstrip

Renders thumbnails for document pages, images, or video keyframes in a dense grid (`layout="grid"`, default) or horizontal strip (`layout="strip"`).

```html
<laceleaf-gallery id="gal" layout="strip"></laceleaf-gallery>
<script type="module">
  gal.items = [{ key: "f1", src: "frame1.png", label: "0:12", badge: "p.1" }];
  gal.addEventListener("item-select", (e) => console.log(e.detail.key, e.detail.item));
</script>
```

- **Attributes / properties:** `items` (`[{ key, src, label?, sublabel?, badge?, alt?, boxes? }]`), `layout` (`"grid"` or `"strip"`), `selected` (item key or `null`), `shownCount` (tiles shown: not rejected by a filter and not hidden by the template's `data-show`). Optional `boxes` (`[{ id?, x0, y0, x1, y1, label?, group?, active? }]` in normalized `0..1` image coordinates) draws clickable `.laceleaf-gallery-box` buttons aligned to the rendered image area.
- **Methods:** `scrollToItem(key)`, `setFilter(name, fn | null)` (an item shows only when every named filter `item => bool` accepts it; `null` removes that filter).
- **Events:** `item-select` (`{ key, item, index }`, cancelable), `box-select` (`{ key, item, index, box, boxIndex }`, cancelable; clicking or activating a box emits `box-select` without `item-select`).

Without a template each tile is a `<button class="laceleaf-gallery-item">` with `aria-pressed` (or a focusable `<div class="laceleaf-gallery-item" role="group" data-has-boxes>` when the item has `boxes`, avoiding nested buttons). A `<template>` child
draws each tile instead, filled from the item by the same binding attributes as `<laceleaf-table>` (`data-text`,
`data-attr`, `data-show`, `data-checked`, `data-value`, `data-each`); the template's root element becomes the tile. A templated
tile is not a button, so it can hold a checkbox, button, link or input: it gets `class="laceleaf-gallery-item"`,
`data-index`, `data-key`, `tabindex="0"` and `role="listitem"` (the list gets `role="list"`), and the selected tile
has `data-selected` and `aria-current="true"`. A click or Enter/Space on the tile selects it and the arrow keys move
between tiles. Clicks and keys on an interactive control inside the tile (`a`, `button`, `input`, `select`,
`textarea`, `label`, or an editable `[contenteditable]`) go to that control and do not fire `item-select`.

Filters work as on `<laceleaf-table>`, so `<laceleaf-filter for="gallery-id">` narrows a gallery with no page script.
`setFilter` does not redraw: it sets `hidden` on the tiles, and the filters stay in force when `items` changes.
A tile the template hid with `data-show` on its root stays hidden when filters are set or cleared.
The arrow keys skip hidden tiles, focus on a tile that becomes hidden moves to the nearest shown tile, and when a
filter rejects the selected item, `selected` becomes `null` (no event fires). The element has `data-filtered` while any
filter is set.

```html
<laceleaf-gallery id="pages">
  <template><figure>
    <img data-attr="src alt:label"><figcaption data-text="label"></figcaption>
    <label><input type="checkbox" data-checked="keep"> keep</label>
  </figure></template>
</laceleaf-gallery>
```

## `<laceleaf-table>`: rows drawn through a template you write

Each row is a clone of the `<template>` inside the element, filled from the row object by binding attributes.
To show a new key, add a cell with `data-text="key"`. To add a toggle, add `<input type="checkbox"
data-checked="key" data-action="name">` and handle `row-action` in the page script.

| Attribute | Meaning |
|---|---|
| `key` | row key that identifies a row (default `id`); the `<tr>` gets `data-key` |
| `row-attrs="a b"` | copy these row keys onto the `<tr>` as `data-a`, `data-b`. `true` is written as the bare attribute (`data-warn=""`, match it with `[data-warn]`); `false`, `null`, a missing key and an empty list remove the attribute; a list is space-joined (match one item with `[data-marks~="bad_cut"]`); `two_people` and `twoPeople` both become `data-two-people` |
| `selectable` / `selectable="many"` | click selects one row; with `many`, Ctrl/Cmd+click adds, Shift+click selects a range, Space toggles. With `many`, a Shift+press on a row starts no text selection (it would end the click as a text selection); a plain drag across rows still selects text to copy |
| `keys="m:merge r:rename F:flag-group"` | a key (exact `event.key`, no Ctrl/Alt) pressed on a row fires `row-action` with that action. Mapping `Enter:edit` intercepts Enter on a focused row and fires `row-action` instead of falling back to `row-click` |
| `group-by="group_id"`, `group-key="group_id"`, `group-attrs="name flagged"` | rows sharing `group_id` are listed under a header row built from `table.groups` (objects with `group-key`). Groups are drawn in the order of `table.groups`, each followed by its rows in the order of `table.rows`; a group with no rows is not drawn; rows whose group is not in `table.groups` go with the ungrouped rows at the end, under the `rest` header. `group-attrs` copies group keys onto the header row with the same rules as `row-attrs` |

Templates: `<template>` (row), `<template data-part="head">` (header row), `data-part="group"` (group header,
bound to the group object plus `count`), `data-part="rest"` (header over rows with no group, bound to `{count}`),
`data-part="empty"` (shown when there are no rows).

Binding attributes inside a template: `data-text="k"` (text; lists joined with ", "; numbers as numbers,
`data-digits="2"` fixes decimals), `data-show="k"`, `data-checked="k"`,
`data-attr="title:k href:url"`, `data-value="k"` (sets the `value` property of a `<select>`, `<input>` or
`<textarea>`, after `data-each` has drawn any `<option>`s), `data-each="k"` (repeat the element per list item;
inside, `data-text="."` is the item), `data-select` (on a checkbox: see "Selection checkboxes" below). `data-show` sets the `hidden` attribute; `laceleaf-base.css` and `laceleaf-ui.css` hide `[hidden]` inside `<laceleaf-table>` and `<laceleaf-gallery>` with `!important` so it
wins over a page rule that sets `display`. A page that loads neither stylesheet needs that rule itself.

Properties: `rows`, `groups` (setting either redraws), `draw(rows, groups)` (both, one redraw), `filter`
(function row → bool), `setFilter(name, fn | null)` (more filters under names; a row shows only when every
filter accepts it), `shownCount`, `shownRows` (the rows the filters leave shown, in `rows` order), `selected` (Set of keys), `focusRow(key)`, `focusKey`, `current` (key of the
row marked `aria-current`, scrolled into view without taking focus), `rowByKey(key)`.
`select(keys, {focus = false, emit = false})` replaces the selection with those keys and makes the first one the
anchor for Shift ranges; `focus: true` also moves keyboard focus to the first, and `emit: true` fires `select`
(by default it does not, since the page made the change).
Setting `filter` or calling `setFilter` does not redraw: it sets `hidden` on the rows already drawn (a group
header is hidden when all its rows are), and the filters stay in force for every later redraw. After a redraw,
focus returns to the row with the same key if focus was in the table. When a redraw or a filter leaves that row
hidden or gone, focus moves to the nearest shown row (the next one, else the previous one), and when no row is
shown, to the `<laceleaf-table>` element itself, where `keys` actions still fire (`row-action` with `key: null`
and no keys); when rows show again, focus goes back to a row.

A hidden row is never selected. Whenever a filter changes or a redraw leaves selected rows hidden or gone, those
keys leave `selected` (and the Shift anchor, if it was one of them), the rows are repainted, and `select` fires
if the selection changed. `row-action` and `select` details only ever list shown rows. A keyed action with
nothing selected acts on the focused row, so the outline and the action always agree. A group header acts for
its shown members: clicking it selects them, and it counts as selected when all of them are.

Selection checkboxes: `<input type="checkbox" data-select>` in the row template is that row's selection, with no
page script. Its `checked` always matches `selected`, after clicks, Shift ranges, arrow keys, Space, `select(keys)`,
redraws and filters. Clicking it with `selectable="many"` adds or removes that row (the rest of the selection
stays) and makes it the Shift anchor; Shift+click sets every shown row from the anchor to this one to the box's new
state, added to the selection (Shift+uncheck clears that range). With plain `selectable`, checking selects only that
row and unchecking clears it; without `selectable` it does nothing. Each click that changes the selection fires
`select` once; it fires no `row-click` and no `row-action` (add `data-action` as well to get one on change). The
same attribute on a checkbox in the group template stands for the group's shown members, and outside the rows
(in the `head` template, or any element inside `<laceleaf-table>`) for every shown row: checked when all are selected,
`indeterminate` when some are; clicking it selects or clears every shown row, only with `selectable="many"`.
Don't put `data-checked` on the same checkbox.

Keyboard: the table is one Tab stop. Tab enters on the row that last had focus, else the first selected row,
else the current row, else the first shown row. ↑/↓/Home/End move (and select, when `selectable`), Enter on a
focused row fires the `Enter:<action>` binding from `keys` if one is declared and otherwise triggers a click on
the focused row (`row-click`, then selection), and Space toggles a focused row with `selectable="many"`. When
focus is on an interactive control inside a row (`a`, `button`, `input`, `select`, `textarea`, `label`, or an
editable `[contenteditable]`), the keys that control uses belong to it and cause no table movement, selection or
`keys` action. A text box or `<select>` uses every key (↑/↓ change a select, letters type ahead). A checkbox,
radio, button, link or other control uses only Space, Enter, the arrow keys and Home/End, so a letter shortcut from
`keys` pressed there still fires for that row (or the selection). Clicking such a control suppresses
`row-click` and leaves row selection unchanged; a control inside a `data-action` element does not fire that
element's action. A `<select>` with `data-action` reports on `change`, like a checkbox.

Parts: `.tt` (the element), `.tt-table`, `thead`, `tr.tt-row` (one per row, `data-key`), `tr.tt-group` (group
header: `data-key="group:<id>"`, `data-group`, `data-members` = the member keys space-joined), `tr.tt-rest`,
`tr.tt-empty`. State attributes: selected rows, and group headers whose shown members are all selected, have `aria-selected="true"`
(look: `--laceleaf-bg-selected` background); the current row has `aria-current="true"` (look: a 3px inset bar in
`--laceleaf-playhead` on the left and a pale red background); the focused row has a 2px `--laceleaf-focus` outline.
The element has `data-empty` when it has no rows and `data-filtered` while any filter is set.

| Event | `detail` |
|---|---|
| `row-click` | `{key, row, group}` (row keys retain their original type across table events) (not fired when the click ended a text selection) |
| `select` | `{keys, rows, group}`: the whole selection after a click or arrow key |
| `row-action` | `{action, key, row, group, keys, rows, checked}`: from `data-action` (clicked; `checked` for checkboxes) or from `keys` (acts on the selection) |

```html
<laceleaf-table id="pages" selectable="many">
  <template data-part="head"><tr><th><input type="checkbox" data-select aria-label="Select all shown"></th><th>Page</th></tr></template>
  <template><tr><td><input type="checkbox" data-select></td><td data-text="label"></td></tr></template>
</laceleaf-table>
```

```html
<laceleaf-table id="people" key="voice" row-attrs="warn" selectable>
  <template data-part="head"><tr><th></th><th>Person</th><th class="num">Sections</th></tr></template>
  <template><tr><td><input type="checkbox" data-checked="shown" data-action="show"></td>
    <td data-text="label"></td><td class="num" data-text="sections"></td></tr></template>
</laceleaf-table>
<!-- people.rows = [{voice: "rec1:v1", label: "Mark Townsend", sections: 4, shown: true, warn: false}] -->
```

## `<laceleaf-entry>`: one line of text with a suggestion Tab takes

Wraps an `<input>` (`entry.input`). `suggestions` is a list of strings. While text is typed, the first suggestion
starting with it (case-insensitive), else the first containing it, shows after the box in `.te-hint`, and the
element has `data-has-completion`. Tab then takes that suggestion and keeps focus. With no suggestion showing
(empty box, or nothing matches), Tab moves focus on as usual. Enter clears the box before the event fires (so
text typed right after starts fresh); `entry-submit` is cancelable, and `preventDefault()` puts the text back.

Attributes: `placeholder`, `label` (aria-label), `sticky` (keeps focus through clicks on buttons, checkboxes,
rows and the timeline; gives it up to another text box, a `<select>` or date/time box, or when the mouse selects
text). Properties: `value`,
`suggestions`, `input`, `focus()`. Parts: `.te-input`, `.te-hint` (the completion Tab would give); the element has
`data-empty` and `data-has-completion`.

| Event | `detail` |
|---|---|
| `entry-submit` | `{text, shift}` on Enter / Shift+Enter; cancelable (keeps the text in the box) |
| `entry-escape` | `{text}`: the text it had; the box is now empty |
| `entry-delete` | `{}`: Delete pressed on an empty box |

```html
<laceleaf-entry id="name" sticky placeholder="Who is speaking?"></laceleaf-entry>
<!-- name.suggestions = ["Ana Ruiz", "Mark Townsend"]; name.addEventListener("entry-submit", (e) => ...) -->
```

## `<laceleaf-filter>`: a toggle or choice that narrows a table, with no page script

```html
<laceleaf-filter for="list" key="decision" empty>Unlabelled only</laceleaf-filter>
<laceleaf-filter for="list" key="tags" contains="budget">Budget</laceleaf-filter>
<laceleaf-filter for="list" key="tags" contains choose all="All tags" any="Any tag"></laceleaf-filter>
```

Two modes, both attaching their test with `table.setFilter` (so filters combine with `table.filter` and with
each other, survive redraws, and drop hidden rows from the table's selection). The `for` target can be any element
with a `setFilter(name, fn)` method (`fn` is a row test, or null to remove it); a custom element target is used once
it is defined.

- **Toggle button (default, `.tf-button` with `aria-pressed`):** narrows `<laceleaf-table id="list">` while on using
  one test on `key`: `empty` (null, missing, `""` or empty list), `equals="open"` (exact text match),
  `contains="budget"` (list contains that value, or scalar matches it; bare `contains` with no value matches any
  non-empty list or truthy scalar), or with none, the key is truthy. `pressed` starts it on. Property `on`,
  method `toggle()`.
- **Choice select (`choose` attribute or child `<option>` elements, `.tf-select`):** renders a `<select>` (`label`
  sets `aria-label`). An option with `value=""` turns the filter off; an option with `data-any` matches any truthy
  or non-empty value; any other value matches with `contains` (if set) else exact text equality. Attributes
  `all="All tags"` (default `"All"` if no empty option is provided) and `any="Any tag"` prepend the off and
  any-value options for both static `<option>` children and dynamic `filter.options = ["budget", "quote"]` (or
  `{value, label, any}` objects); updating `options` preserves the current choice across updates. Properties
  `value` (string, `""` when off, `null` when `any` is chosen), `any` (boolean), `on` (`false` clears to off;
  `true` restores the last choice or picks the first non-empty option), `options`, method `toggle()`.

Both modes set class `.tf` and attribute `data-on` while active, and fire `filter-change` `{on, value, any, shown}`
(`shown` is the target's `shownCount`).
`examples/plain/speakers.html` uses it as "Unlabelled only" on the section list.

## `<laceleaf-citation>`: the cited spots behind one value

```html
<laceleaf-citation ref="${row.cite}"></laceleaf-citation>
```

With `ref=` (a citation ref string, or a JSON list of them or of citation objects, as `JSON.stringify(row.cite)`
writes) or `el.ref = row.cite` (a ref string, a citation object, or an array of either, such as a `VARCHAR[]` or
`to_records()` `cite` cell; `null` or `[]` clears) the element fetches
`/laceleaf/citation?ref=...` in parallel and shows the results; set `prefix` if the routes are mounted elsewhere. A
failed fetch shows a `data-status="error"` (or `gone`) spot with the message, and `data-loading` is set while it
loads.

It also takes one `Citation.to_dict()` object or a list of them (`c.to_dict()`, a `to_records()` `cite` cell, or the
`/laceleaf/citation` JSON) as the `citation` property. Each spot is one block: the source line (file or table, then page, time, or `table.field`),
the found status, and the evidence, drawn by the piece that already shows that kind:

| Citation | Evidence |
|---|---|
| on a PDF page or image (`surface` set) | a small `<laceleaf-page-viewer>` with the citation's `highlights` |
| `time_range` | a Play button that emits `citation-play`; the host plays it on its `<laceleaf-player>` |
| any kind with a `time_range` key (a span in a transcript) | the same Play button, for the recording's span, beside its other evidence |
| `text_span` in a row or text | the field text with the quote marked, when the host adds the full text as `text`; else the quote alone |
| `not_located` | the quote the model gave (`attempted_quote`), struck through |

```html
<!-- Citation objects: prefix="/laceleaf" for page images when served with ui.handle_http, or a src on each citation. -->
<laceleaf-citation id="cite" prefix="/laceleaf"></laceleaf-citation>
<script type="module">
  cite.citation = [pageCite, { ...rowCite, text: row.text }, clipCite];
  // Without the route: cite.citation = { ...pageCite, src: "/my/page-image.png" }; (src wins over prefix)
  cite.addEventListener("citation-play", (e) => player.playRange(e.detail.t0, e.detail.t1));
  cite.addEventListener("citation-open", (e) => viewer.show(e.detail.citation));
</script>
```

The page image is the citation's `src` key when the host set one, else `<prefix>/page/...` when the `prefix`
attribute is set. With neither, the element fetches nothing, shows a `.tc-noimage` placeholder in place of the page,
and logs one `console.warn` naming the fix. Text offsets count code points, as Python does, so a quote after an emoji
still lands on the right characters.

With `laceleaf-base.css` the highlight boxes have no look of their own: style `laceleaf-page-viewer .laceleaf-page-box`
(and `.laceleaf-page-box[data-active]` for the current one), for example with a border and a translucent background.

- **Attributes:** `ref` (single citation ref string to fetch and show), `prefix` (route prefix; `/laceleaf` by default
  with `ref`, else unset means no route is used), `dpi` (page image size, default 100).
- **Properties:** `ref` (a ref string or an array of ref strings; `null`, `""` or `[]` clears), `citation` (one object or a list; reads back one object when there is one), `citations` (always the list),
  `labels` (status text; an object merged over the defaults `{located: "found", not_located: "not found",
  gone: "source gone", error: "could not load", ocr_match: "found by OCR match", model_bbox: "found by model box"}`,
  where `ocr_match`/`model_bbox` are used for `located` spots with that grounding, and `ambiguous: "Found in several
  places"`, used for a citation whose `meta.grounding_reason` is `"ambiguous"`; null resets; an error's own
  message still wins over `error`). Example: `cite.labels = {located: "matched", not_located: "no match"}`.
- **Parts:** `.tc-item` (`data-kind`, `data-status` = `located`/`not_located`/`gone`/`error`, `data-approximate`
  for `ocr_match` and `model_bbox` grounding, `data-ambiguous` for an `"ambiguous"` `meta.grounding_reason`), `.tc-open`, `.tc-status`, `.tc-play`, `.tc-quote`, `.tc-text` (`mark`
  around the quote), `laceleaf-page-viewer.tc-page` (width `--tc-page-width`, default 240px; crops around all highlighted boxes with a 0.04 margin, grown to at least half the page width and 0.12 of its height
  around the boxes and kept inside the page so a short value still shows its line and label; shows the full page without boxes),
  `.tc-noimage` (placeholder for a page citation with neither `src` nor `prefix`), `.tc-loading`. `data-empty` with no
  spots.

| Event | `detail` |
|---|---|
| `citation-open` | `{citation, index}`: the source line was clicked; `index` is the spot's place in the list |
| `citation-play` | `{citation, index, t0, t1}`: Play on a `time_range` spot |

## `<laceleaf-inspector>`: one row's fields, values and citations, editable

```html
<laceleaf-inspector id="inspector" prefix="/laceleaf"></laceleaf-inspector>
<script type="module">
  inspector.data = { row_ref: "records:3", fields: [
    { name: "amount", value: "1200", original: "1,200", citations: [c1] },
    { name: "project", value: "Harbor dredge", citations: [c2, c3] },
  ]};
  inspector.addEventListener("field-edit", async (e) => {
    await fetch("/api/fix", { method: "POST", body: JSON.stringify({ row: inspector.data.row_ref, ...e.detail }) });
    inspector.data = await (await fetch(`/api/row?ref=${inspector.data.row_ref}`)).json();
  });
</script>
```

A table lists each field with its value in a box (multi-line values get a `textarea`) and its source count,
with how many were not found. A field can choose its box with `type`: `"text"`, `"textarea"`, `"number"`,
`"date"`, `"checkbox"` or `"select"` (with `options`, strings or `{value, label}`; a value not among them is added
as the first option). `readonly: true` shows the value without letting it change. A checkbox sits inside a
`<label>`. Set `checkbox_label` to give it text beside the box (also the box's accessible name; without it the box
is named by the field's `name` and shows no text); clicking the text toggles the box and emits the same `field-edit`. A `<laceleaf-citation>` under the
table shows the selected field's citations; its `citation-open` and `citation-play` events bubble out. Each field's
`citations` can be `Citation.to_dict()` objects, citation ref strings (a single string or a list, passed to the inner
`<laceleaf-citation>` so it fetches from `/laceleaf` by default), or a mix of both. The first field is selected when `data` is set.

A row's sources can also go in `data.citations` (citation objects or ref strings, such as a row's resolved `cite`
refs). A citation object whose `label` equals a field's `name` is added to that field's sources; one labelled for a
field that is not shown is left out. Unlabelled ones are row sources: a field that leaves out its `citations` key
shows them after its labelled sources, and a field with `citations: []` shows none of them.

```js
// rowCites: the row's Citation.to_dict() objects, for example from GET /laceleaf/citations?ref=...&ref=...
inspector.data = { row_ref: "awards:3", citations: rowCites, fields: [
  { name: "vendor", value: "Clark Dietz" },          // labelled "vendor" sources, plus the unlabelled row sources
  { name: "amount", value: "1200", citations: [] },  // only sources labelled "amount"
  { name: "review_note", value: "", type: "textarea", citations: [] },
]};
```

Enter in a box (Ctrl+Enter in a `textarea`), Tab or leaving a box whose text changed, or changing a checkbox or
select emits `field-edit`. `value` is a string for text, date and select boxes (a select gives back its option's
`value` as given), a number or `null` for a number box, and `true`/`false` for a checkbox. Escape puts the shown
value back. When `data` is set again for the same `row_ref` while a field's box has focus, the same field's new box
gets focus, so the keyboard carries on (Tab to the next field); text typed but not yet saved is kept if the host left
that field as it was. Setting `data` to a different `row_ref` drops unsaved text and emits nothing for the old row. The inspector stores nothing: save the edit (a keyed table with
`mode="append"`, read back with `COALESCE`) and set `data` again. A field whose `original` differs from its `value`
shows "edited" and the original value.

Set `layout="stack"` for a narrow panel: each field's name sits above its box, the source count below it (hidden
when the field has no citations), and the header row and an empty citation panel are hidden. Only the stylesheet
changes (both `laceleaf-base.css` and `laceleaf-ui.css` carry it), so keyboard, focus, selection and events are the same.

```html
<laceleaf-inspector id="inspector" layout="stack"></laceleaf-inspector>
```

To draw a field's box yourself, set `renderInput`. It is called for every field with the field object and a
`commit` function; return a DOM node to use it, or `null` for the built-in box. Call `commit(value)` to save:
it emits the same `field-edit` (once per distinct value, so `commit(false)` on a `true` field emits). Row
selection, the edited mark, source counts and the citation panel work as for built-in boxes, and focusing your
node selects its field.

```js
inspector.renderInput = (field, commit) => {
  if (field.name !== "approved") return null;
  const b = document.createElement("button");
  b.textContent = field.value ? "Yes" : "No";
  b.onclick = () => commit(!field.value);
  return b;
};
```

- **Attributes:** `prefix`, `dpi` (passed to the inner `<laceleaf-citation>`), `layout` (`"stack"`; default table).
- **Properties:** `data` (`{row_ref, citations?, fields: [{name, value, original?, citations?, type?, options?, readonly?,
  checkbox_label?}]}`; `citations` accepts citation objects, ref strings, or a mix of both),
  `selected` (field name; setting it fires no event), `renderInput` (`(field, commit) => node | null`).
- **Parts:** `.ti-table`, `tr.ti-field` (`data-name`, `aria-selected`, `data-edited`, `data-missing`,
  `data-uncited`), `.ti-name`, `.ti-cell`, `.ti-value` (built-in boxes only), `label.ti-check` and `.ti-check-text`
  (around a checkbox), `.ti-edited`, `.ti-original`, `.ti-sources`, `laceleaf-citation.ti-evidence`. `data-empty` with no fields.

| Event | `detail` |
|---|---|
| `field-select` | `{name}`: a field's row was clicked or its box focused |
| `field-edit` | `{name, value}`: the new value (see above), once per change |
