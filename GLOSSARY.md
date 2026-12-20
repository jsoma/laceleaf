# laceleaf Glossary

The words `laceleaf` uses in its API, printed output and docs. One word per thing, and the same word as Frisket where the concept is the same. Usage and behaviour are in the docstrings (`help(laceleaf)`) and `src/laceleaf/AGENTS.md`.

This glossary uses the names approved for the current rename work (#9119, #9121). Until that lands, the docstrings show the names this checkout actually accepts.

## What You Put In

**Bucket**:
One directory holding everything for one investigation: its Tables, Collections, Layers, Views, Projects and Recipes.
_Avoid_: workspace, repo, database, project folder

**Table**:
A dataset you import, with a Key, queryable in SQL.
_Avoid_: native table, source table

**Collection**:
A named group of Files, added by you or made by a Tool. Its kind is `collection`; the default one is named `files`.
_Avoid_: folder, tag

**File**:
One file in a Collection, named by its logical path.
_Avoid_: blob, attachment

**Source**:
Material you added to the Bucket: a PDF, video, image, text file or imported table.
_Avoid_: item, artifact, blob

**Key**:
The `key=` columns that identify a Row in its Table (table key), or the key a Tool gives a Result (result key).
_Avoid_: id

**found_in**:
Where a Citation points: the logical file path for file evidence, or the name for row evidence (`citation.found_in`). In a search across several inputs, the `found_in` column names the input that returned the hit. `b.names()` lists every name you can open with `b[name]`, with its kind.
_Avoid_: relation, source

## Units

**Unit**:
Anything a Tool runs over: a Row, File, Page, Region, Clip, Frame, Chunk or Part.
_Avoid_: item, record

**Row**:
One entry read from a Table or a Layer.
_Avoid_: record, output row

**Page**:
One numbered page of a PDF File.
_Avoid_: page unit, PDF slice

**Region**:
A spatial area attached to a specific source File (and page for PDFs) that Tools can crop, extract, embed and cite back to the original. A `Box` (`bbox`) is the low-level normalized coordinate tuple `[x0, y0, x1, y1]`; a Region binds that geometry to a concrete source Unit.
_Avoid_: crop, bounding box unit, cutout

**Clip**:
A time range attached to a specific audio or video File that Tools can transcribe, sample frames from and cite back to the original. A time range (`t0, t1`) is the low-level pair; a Clip binds it to a File.
_Avoid_: chunk, segment (except a transcript segment)

**Frame**:
One sampled moment of a video File.
_Avoid_: keyframe, still, snapshot

**Chunk**:
One character window of stored text.
_Avoid_: passage, text clip, split

**Part**:
A piece a plugin splits out of a File, such as a map tile, listed by `b.parts(name, kind)`.
_Avoid_: sub-unit, piece

**Made document**:
A File a Tool creates (a page range of a File, or new bytes), kept in a Collection that belongs to its Layer.
_Avoid_: derived artifact, attachment

**Ref**:
The ID string of a Unit or a Citation, such as `minutes:3.0` or `notes:1.0#body:18-30`. A Unit's Ref is its `unit_ref`.
_Avoid_: id, locator, link

**input_unit_ref**:
The column on a Result that points one step back to the Unit it was made from, which may be a Layer Row.
_Avoid_: parent, source

## Versions and History

**Version**:
One state of a Row, File or Result: the `.0`, `.1` at the end of its Ref.
_Avoid_: revision, snapshot, hash

**Revision**:
The Bucket-wide counter that advances with every committed change.
_Avoid_: version

**Snapshot**:
A named local Revision.
_Avoid_: tag, checkpoint, backup, version

**Edition**:
A published copy of a Bucket, opened with `laceleaf.open(url, edition=...)`.
_Avoid_: version, snapshot

## Doing Work

**Tool**:
A Python function decorated with `@laceleaf.tool` that reads Units and returns Results.
_Avoid_: producer, plugin, runner

**Settings**:
The keyword arguments bound to a Tool, such as `find_alerts(word="fire")`.
_Avoid_: params, config

**Tool version**:
The `version=` given to `@laceleaf.tool`, which stands in for the Tool's code when deciding whether Results are reused.
_Avoid_: version (alone)

**Paid tool**:
A Tool declared `paid=True`, whose calls a Plan counts as paid calls.
_Avoid_: billable, costly

**Selection**:
The set of Units that `over=` picks.
_Avoid_: input set, scope

**Group**:
One call's share of a Selection for a Selection tool. `sel.group_key` is the Group's value (a scalar, a tuple or None) and `sel.rows` its members.
_Avoid_: bucket group, grouped table

**Selection tool**:
A Tool called once with a whole Selection, or once per Group.
_Avoid_: global pass, batch run

**Batch**:
A list of Units handed to one Tool call when a Run sets `batch=N`.
_Avoid_: chunk, page (of work)

**Using**:
A `using=` Layer whose Result for the same Unit a Tool reads.
_Avoid_: parent layer, implicit dependency

**Reference**:
The `reference=` input: a Table, Layer, View or Recipe every Tool call can read.
_Avoid_: side input, lookup cache, ref

**InputHandle**:
The small name-and-kind value a Tool receives when a Table or Layer is given as a Setting.
_Avoid_: relation, table reference

**Run**:
One execution of a Tool over a Selection. A saved Run writes its Results to a Layer (`into=`); a Preview returns them without saving.
_Avoid_: job, execution

**Preview**:
A Run that executes the Tool without saving a Layer (no `into=`). A later saved Run can reuse its Results.
_Avoid_: trial, unsaved run, in memory, session, dry run

**Plan**:
A count of what a Run or Refresh would do. It calls no Tool and writes nothing.
_Avoid_: dry run, quote, preview

**Processed**:
The count of Units a Tool was called on.
_Avoid_: attempted, called

**Notice**:
A `notice:` line a Plan or Run prints after its counts.
_Avoid_: warning, log

## Projects and Recipes

**Project**:
A named scope inside a Bucket with its own Recipes and an optional file restriction, named by a dotted path such as `alice.housing`.
_Avoid_: branch, namespace, tenant

**Recipe**:
One `b.define(...)` declaration that runs on Refresh.
_Avoid_: stage, pipeline node, registered job, materialized query

**Refresh**:
Bringing Recipes up to date in dependency order: the ones named, with the Recipes they read, or all of them when none are named.
_Avoid_: rebuild, sync, materialize

## Query and Search

**View**:
A saved, named SELECT that is evaluated each time it is read.
_Avoid_: lens, materialized view

**Search**:
Keyword (BM25) ranking of rows by their text.
_Avoid_: grep, substring filter

**Similar**:
Ranking rows by embedding similarity, optionally combined with keyword ranks.
_Avoid_: fuzzy match, semantic lookup

## Results, Citations, and Decisions

**Layer**:
A named set of Results written by Runs or a Recipe.
_Avoid_: output table, generated column

**Result**:
The key/value pairs a Tool produced for a Unit; a Unit can have zero, one or many. A Result becomes a Row when another Tool runs over its Layer.
_Avoid_: observation, hit, output row

**Citation**:
A pointer from a Result to the place it came from: a text span, File, Page, box or time range. `meta["grounding"] = "ocr_match"`: Laceleaf found the quote in the page's OCR text and highlights each line it spans.
_Avoid_: anchor, locator, proof

**Evidence**:
The links from each Result in a Layer (or Table with declared `Citation` columns) to its Citations, in `<name>_evidence` (`result_ref`, `label`, `cite`).
_Avoid_: proof

**Origin**:
Where laceleaf fetched a cited Ref's bytes, reported by `b.origin(ref)`.
_Avoid_: evidence, provenance

**Decision table**:
A Table of reporter judgments keyed by the story's own key, kept apart from Layers.
_Avoid_: override store, patch table

**Review**:
A person checking Results against their Citations and recording judgments in a Decision table.
_Avoid_: auto-verify, approve

## Sharing

**Publish**:
Uploading a Bucket to a shared location as a new Edition.
_Avoid_: push, export

**Attachment**:
Another Bucket's Edition pinned under an alias and readable as `<alias>.<name>`.
_Avoid_: mount, link, import

## Status Words (Used in Output)

**Status**:
The per-Unit record of a Layer's latest attempt: state, error code, message and time.
_Avoid_: audit log, run history

**Token usage**:
The prompt and completion tokens a Unit's newest attempt reported, per model.
_Avoid_: cost, spend

**Current**:
What a Bucket shows now: the latest Version of each Row and File, and the Results of each Unit's latest successful attempt.
_Avoid_: effective, live

**Done**:
A Unit processed with one or more Results (`done`).
_Avoid_: finished, complete

**Nothing found**:
A Unit processed with zero Results (`nothing_found`).
_Avoid_: empty, skipped

**Failed**:
A Unit whose Tool raised an error or returned invalid output (`failed`).
_Avoid_: errored

**Waiting**:
A Unit held until a Using Layer has a current Result for it (`waiting`).
_Avoid_: blocked, pending

**Pending**:
A Recipe a Plan cannot count yet because a Recipe it reads still has work (`pending <upstream>`).
_Avoid_: queued, blocked

**Needs tool**:
A Recipe whose Tool is not loaded in this process (`needs_tool`).
_Avoid_: missing plugin, unbound

**Out of date**:
A Unit whose inputs changed, or that left its Selection, since its Results were made (`out_of_date`).
_Avoid_: dirty, stale

**Reused**:
A Unit a Run skips because its stored Results, or a Preview's Results, still match (`2 reused (2 from preview)`).
_Avoid_: cached, skipped

**Rerun**:
A Unit whose stored Results a Run replaces, printed with one of these reasons: `tool changed`, `settings changed`, `input changed` (the `over=` Unit changed), `using= input changed` (a `using=` Layer's Result changed), `reference changed`, `group membership changed`, `forced`.
_Avoid_: overwrite, redo

**Gone**:
The error when a Ref names something the Revision being read does not hold, such as a replaced Version or Result, or a Snapshot that was dropped (`gone`). A named Snapshot stays readable after later changes.
_Avoid_: broken link, dangling ref, stale
