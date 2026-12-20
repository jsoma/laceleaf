import { fmtTime } from "/laceleaf/ui/index.js"; // laceleaf.ui's elements (<laceleaf-player>, <laceleaf-table>, <laceleaf-entry>, <laceleaf-filter>); the one place its URL appears

const $ = (id) => document.getElementById(id);
const list = $("list"), player = $("player"), tagBox = $("tag"), noteBox = $("note"), tagsTable = $("tags"),
  notesTable = $("notes"), recordings = $("recordings"), tagFilter = $("tag-filter");
const say = (text) => { $("status").textContent = text; };
const at = (t) => fmtTime(t, true);
const span = (r) => `${at(r.t0)}–${at(r.t1)}`;
// The status bar is one line: newlines and runs of spaces become one space.
const quoted = (text) => `"${text.replace(/\s+/g, " ").trim()}"`;

// ---- the server: GET /api/<query>?file=..., POST /api/<action> ----
async function answer(r) {
  const body = await r.json();
  if (!r.ok) throw new Error(body.error);
  return body;
}
const get = async (query, params = {}) => answer(await fetch(`/api/${query}?${new URLSearchParams(params)}`));

// Saves go one at a time, in order, each followed by a reload. Answers null when the save failed.
let saving = Promise.resolve();
function save(action, body) {
  saving = saving.then(async () => {
    const reply = await answer(await fetch(`/api/${action}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }));
    await load();
    return reply;
  }).catch((e) => { say(`Not saved: ${e.message}`); return null; });
  return saving;
}
const reload = () => load().catch((e) => say(`Not loaded: ${e.message}`));
window.addEventListener("focus", reload);

let file = null;        // the open recording
let passages = [];      // rows of the clips query for that recording, as drawn
let selected = null;    // clip id the tag box acts on; always a passage the list shows
let noteAt = null;      // {file, t}: where the note being typed goes, fixed when it was started

// ---- reading: what the page draws comes only from here, and only the newest answer is drawn ----
let loads = 0;
async function load() {
  if (!file) return;
  const f = file, mine = ++loads;
  const [clips, notes, recs, tags] = await Promise.all([
    get("clips", { file: f }), get("notes", { file: f }), get("recordings"), get("tag_names"),
  ]);
  if (mine === loads && f === file) draw({ clips, notes, recs, tags: tags.map((r) => r.tag) });
}

function draw(d) {
  passages = d.clips.map((c) => ({ ...c, id: c.clip_id, span: span(c), label: c.tags.join(" | "), tagged: c.tags.length > 0, empty: !(c.text || "").trim() }));
  recordings.rows = d.recs;
  recordings.select([file]);
  // The chosen tag stays in the menu while it is chosen, so removing its last use empties the list
  // instead of quietly showing every passage again.
  const chosen = tagFilter.value;
  tagFilter.options = chosen && !d.tags.includes(chosen) ? [...d.tags, chosen] : d.tags;
  tagBox.suggestions = d.tags;
  list.rows = passages;   // a redraw that hides the selected row clears it and fires "select"
  drawTimeline();
  player.markers = d.notes.map((n) => ({ t: n.t, label: n.text, id: n.note_id }));
  notesTable.rows = d.notes.map((n) => ({ ...n, at: at(n.t) }));
  $("note-count").textContent = d.notes.length ? `(${d.notes.length})` : "";
  drawSelected();
  document.body.toggleAttribute("data-ready", true);
}

const shownIds = () => new Set(list.shownRows.map((p) => p.id));

// The timeline shows, steps through and plays only the passages the list shows.
function drawTimeline() {
  const shown = shownIds();
  player.rows = passages.map((p) => ({ ...p, hidden: !shown.has(p.id) }));
  $("shown").textContent = tagFilter.on ? `${shown.size} of ${passages.length} passages` : `${passages.length} passages`;
}

function drawSelected() {
  const p = selected && shownIds().has(selected) ? passages.find((x) => x.id === selected) : null;
  if (!p) selected = null;
  $("now").textContent = p ? span(p) : "none selected";
  tagsTable.rows = p ? p.tags.map((tag) => ({ tag, removeLabel: `Remove tag ${tag}` })) : [];
  $("tags-empty")?.replaceChildren(p ? "No tags yet: type one above, Enter adds it." : "Select a passage to tag it.");
  list.select(p ? [p.id] : []);
  list.current = p ? p.id : null;
}

function choose(id) {
  selected = id;
  drawSelected();
}

// Focus back to the passage list: the selected passage, else the nearest shown row, else the table itself.
function focusList() {
  const shown = shownIds();
  if (selected && shown.has(selected)) return list.focusRow(selected);
  if (list.focusKey && shown.has(list.focusKey)) return list.focusRow(list.focusKey);
  const first = passages.find((p) => shown.has(p.id));
  if (first) return list.focusRow(first.id);
  // No row shown: the table itself takes focus, as laceleaf-table does after a redraw, so its keys still work.
  if (!list.hasAttribute("tabindex")) list.tabIndex = -1;
  list.focus();
}

async function open(f) {
  if (f === file) return;
  file = f;
  selected = null;
  if (!noteBox.value.trim()) noteAt = null;   // a note box focused but not typed in has no position to keep
  player.pause();
  player.rows = [];
  player.markers = [];
  const ref = encodeURIComponent(recordings.rowByKey(f).unit_ref);
  player.setAttribute("peaks-src", `/laceleaf/peaks/${ref}`);
  player.src = `/laceleaf/file/${ref}`;
  drawSelected();
  drawNoteAt();
  await reload();
}

// ---- moving around ----
recordings.addEventListener("select", (e) => { const f = e.detail.keys[0]; if (f) open(f); });
list.addEventListener("select", (e) => {
  const row = e.detail.rows[0];
  if (!row) { selected = null; return drawSelected(); }   // the filter or a redraw hid the selected passage
  choose(row.id);
  if (player.paused && player.current !== row.id) player.seek(row.t0, "list");
});
list.addEventListener("row-click", (e) => { if (e.detail.row) player.playRange(e.detail.row.t0, e.detail.row.t1); });
tagFilter.addEventListener("filter-change", () => { drawTimeline(); drawSelected(); });
player.addEventListener("range-change", (e) => {
  const { id, cause } = e.detail;
  if (id && id !== selected && (cause === "step" || cause === "click" || cause === "map")) choose(id);
});
player.addEventListener("marker-click", (e) => player.seek(e.detail.marker.t, "note"));
notesTable.addEventListener("row-click", (e) => { if (e.detail.row) { player.seek(e.detail.row.t, "note"); player.play(); } });

// ---- tags: the server adds or removes one tag on the stored list ----
tagBox.addEventListener("entry-submit", async (e) => {
  const tag = e.detail.text.trim().replace(/\s+/g, " "), p = passages.find((x) => x.id === selected);
  if (!tag) return;
  if (!p) { tagBox.value = e.detail.text; return say("Select a passage first, then Enter adds the tag."); }
  const reply = await save("tag", { clip_id: p.id, add: tag });
  if (reply) say(reply.changed ? `Tagged ${span(p)} ${quoted(tag)}.` : `Already tagged ${quoted(tag)}.`);
});
tagBox.addEventListener("entry-escape", () => focusList());

async function removeTag(tag) {
  const p = passages.find((x) => x.id === selected);
  if (!p) return;
  if (await save("tag", { clip_id: p.id, remove: tag })) say(`Removed ${quoted(tag)} from ${span(p)}.`);
  // With no tag row left to focus, or the passage filtered out of the list, go back to the list.
  if (!tagsTable.contains(document.activeElement) || !tagsTable.rows.length) focusList();
}
tagsTable.addEventListener("row-action", (e) => { if (e.detail.key != null) removeTag(e.detail.key); });

// ---- notes ----
function drawNoteAt() {
  const other = noteAt && noteAt.file !== file;
  $("note-at").textContent = noteAt ? `at ${at(noteAt.t)}${other ? ` in ${noteAt.file}` : ""}` : "";
}
function startNote() {
  if (!noteBox.value.trim() && file) noteAt = { file, t: player.time };
  drawNoteAt();
}
noteBox.addEventListener("focusin", startNote);
noteBox.addEventListener("input", () => { if (!noteAt && noteBox.value.trim() && file) { noteAt = { file, t: player.time }; drawNoteAt(); } });
noteBox.addEventListener("keydown", async (e) => {
  if (e.key === "Escape") { noteBox.value = ""; noteAt = null; drawNoteAt(); return focusList(); }
  if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
  e.preventDefault();
  const text = noteBox.value.trim();
  if (!text || !noteAt) return;
  const { file: f, t } = noteAt;
  noteBox.value = "";
  noteAt = null;   // the next note takes the playhead when typing starts
  drawNoteAt();
  if (await save("note", { file: f, t, text })) say(`Note added at ${at(t)}${f !== file ? ` in ${f}` : ""}.`);
});

// ---- page keys ----
document.addEventListener("keydown", (e) => {
  if (e.altKey && e.code === "KeyN") { e.preventDefault(); noteBox.focus(); startNote(); }
  else if (e.altKey && e.code === "KeyT") { e.preventDefault(); tagBox.focus(); }
});

// ---- start ----
const recs = await get("recordings");
recordings.rows = recs;
if (recs.length) await open(recs[0].file);
else { say("No recordings with transcripts in this bucket."); document.body.toggleAttribute("data-ready", true); }
focusList();
