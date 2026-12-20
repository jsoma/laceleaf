/**
 * `<laceleaf-inspector>`: one row's fields, each with its value and citations, editable.
 *
 * Property `data`: `{row_ref, fields: [{name, value, original?, citations: [Citation.to_dict() | ref] | ref, type?,
 * options?, readonly?, checkbox_label?}]}`; null clears. A field's `citations` may be citation objects, citation ref
 * strings (single string or list, fetched by the inner `<laceleaf-citation>` with `/laceleaf` by default), or a mix of both.
 * `data.citations` (optional): the row's own sources, as citation objects or ref strings. A citation object whose
 * `label` equals a field's `name` is added to that field's citations; the rest stay row sources, which a field
 * without a `citations` key shows as its own (a field with `citations: []` shows none).
 * A table lists the fields: name, value in a box, and how many sources it has (with how
 * many were not found). A field's `type` picks the box: "text" (default; a textarea for multi-line values),
 * "textarea", "number", "date", "checkbox" or "select" (with `options`: strings or `{value, label}`); `readonly`
 * shows the value without letting it change. A checkbox sits in a clickable label; `checkbox_label` gives it text,
 * which is also the box's accessible name (the field name otherwise). Attribute `layout="stack"` puts each field's name above its box and its sources below, with no
 * header row (done in the stylesheet). Property `renderInput` (`(field, commit) => node`) lets the page draw
 * a field's box itself: return a DOM node and call `commit(value)` to save, or return null for the built-in box.
 * Below it, a `<laceleaf-citation>` shows the selected field's citations; its `citation-open` and `citation-play`
 * events bubble out of the inspector. Attributes `prefix` and `dpi` are passed to that `<laceleaf-citation>`.
 *
 * Clicking a field's row or focusing its box selects it and emits `field-select` `{name}`. Property `selected` (a
 * field name) selects without an event; the first field is selected when `data` is set and the old one is gone.
 * Enter in a box (Ctrl+Enter in a multi-line box), Tab or leaving a box whose text changed, or changing a checkbox
 * or select emits `field-edit` `{name, value}`: a string for text, date and select boxes (a select gives back its
 * option's value), a number or null for number boxes, a boolean for checkboxes, whatever the page passed to `commit`.
 * Escape puts the shown value back. The inspector stores nothing: the host saves the edit and sets `data` again with
 * the new `value` and the extracted `original`. When `data` is set again for the same `row_ref` while a field's box
 * has focus, that field's new box gets focus, and text typed but not yet saved in it is kept if the host did not
 * change that field. A different `row_ref` starts clean: unsaved text is dropped and nothing is saved for the old row.
 * A field with an `original` that differs from its `value` shows an "edited" mark and the original value.
 *
 * Parts: `.ti-table`, `tr.ti-field` (`data-name`, `aria-selected`, `data-edited`, `data-missing` when a citation
 * was not found, `data-uncited` with no citations), `.ti-name`, `.ti-cell`, `.ti-value` (the built-in `input`,
 * `textarea` or `select`), `label.ti-check` and `.ti-check-text` (around a checkbox), `.ti-edited`,
 * `.ti-original`, `.ti-sources`, `laceleaf-citation.ti-evidence`. The element has `data-empty` with no fields.
 */
import "./laceleaf-citation.js";

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;

/** Text shown in a field's box: strings as they are, null as empty, anything else as JSON. */
export function valueText(value) {
  if (value == null) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

/** True when the field has an `original` that is not its `value`. */
export function isEdited(field) {
  if (!field || !("original" in field) || field.original === undefined) return false;
  return JSON.stringify(field.original) !== JSON.stringify(field.value);
}

const TYPES = new Set(["text", "textarea", "number", "date", "checkbox", "select"]);
const FOCUSABLE = "input, select, textarea, button, a[href], [tabindex], [contenteditable]";

function optionsOf(field) {
  const o = field?.options;
  return (Array.isArray(o) ? o : []).map((x) => (x && typeof x === "object"
    ? { value: x.value, label: x.label ?? valueText(x.value) }
    : { value: x, label: valueText(x) }));
}

/** The value a built-in box holds, and its text for telling whether it changed. */
function boxValue(box) {
  if (box.type === "checkbox") return { text: String(box.checked), value: box.checked };
  if (box.type === "number") return { text: box.value, value: box.value === "" ? null : Number(box.value) };
  if (box.tagName === "SELECT") {
    const opt = box._options?.[box.selectedIndex];
    return { text: box.value, value: opt ? opt.value : box.value };
  }
  return { text: box.value, value: box.value };
}

function citationEntry(x) {
  if (typeof x === "string") {
    const s = x.trim();
    return s || null;
  }
  return x && typeof x === "object" ? x : null;
}

function entries(c) {
  return (Array.isArray(c) ? c : [c]).map(citationEntry).filter((x) => x != null);
}

export class LaceleafInspector extends BaseElement {
  static observedAttributes = ["prefix", "dpi"];

  constructor() {
    super();
    this._data = null;
    this._selected = null;
    this._wired = false;
    this._renderInput = null;
    this._shownRow = null;
    this._drawn = 0;
  }

  get renderInput() {
    return this._renderInput;
  }

  set renderInput(fn) {
    this._renderInput = typeof fn === "function" ? fn : null;
    this.render();
  }

  get data() {
    return this._data;
  }

  set data(value) {
    this._data = value && typeof value === "object" ? value : null;
    const names = this._fields().map((f) => String(f.name));
    if (!names.includes(this._selected)) this._selected = names[0] ?? null;
    this.render();
  }

  get selected() {
    return this._selected;
  }

  set selected(name) {
    this._selected = name == null ? null : String(name);
    this._paintSelection();
  }

  _fields() {
    const f = this._data?.fields;
    return Array.isArray(f) ? f.filter((x) => x && typeof x === "object") : [];
  }

  _field(name) {
    return this._fields().find((f) => String(f.name) === name) ?? null;
  }

  /** `data.citations` split into `{byName, rest}`: labelled ones by the field they name, unlabelled ones
   * row-level. A citation labelled for a field that is not shown belongs to no shown field and is left out. */
  _rowCitations() {
    const names = new Set(this._fields().map((f) => String(f.name)));
    const byName = new Map();
    const rest = [];
    for (const c of entries(this._data?.citations)) {
      const label = typeof c === "object" && c.label != null && c.label !== "" ? String(c.label) : null;
      if (label == null) rest.push(c);
      else if (names.has(label)) {
        if (!byName.has(label)) byName.set(label, []);
        byName.get(label).push(c);
      }
    }
    return { byName, rest };
  }

  _citesOf(field, row = this._rowCitations()) {
    if (!field) return [];
    const labelled = row.byName.get(String(field.name)) ?? [];
    return field.citations === undefined ? [...labelled, ...row.rest] : [...entries(field.citations), ...labelled];
  }

  connectedCallback() {
    for (const prop of ["renderInput", "data"]) {
      if (Object.prototype.hasOwnProperty.call(this, prop)) {
        const value = this[prop];
        delete this[prop];
        this[prop] = value;
      }
    }
    if (!this._wired) {
      this._wired = true;
      this.addEventListener("click", (e) => {
        const tr = e.target.closest?.("tr.ti-field");
        if (tr && this.contains(tr)) this._select(tr.dataset.name);
      });
      this.addEventListener("focusin", (e) => {
        const tr = e.target.closest?.("tr.ti-field");
        if (tr && this.contains(tr) && e.target.closest(".ti-cell")) this._select(tr.dataset.name);
      });
      this.addEventListener("keydown", (e) => {
        const box = e.target;
        if (!box.classList?.contains("ti-value")) return;
        if (e.key === "Escape") {
          if (box.type === "checkbox") box.checked = box.dataset.shown === "true";
          else box.value = box.dataset.shown ?? "";
          e.preventDefault();
        } else if (e.key === "Enter" && (box.tagName !== "TEXTAREA" || e.ctrlKey || e.metaKey)) {
          e.preventDefault();
          this._commit(box);
        } else if (e.key === "Tab") {
          // Save before focus moves, so a host that redraws on `field-edit` does not drop the move.
          this._commit(box);
        }
      });
      this.addEventListener("change", (e) => {
        if (e.target.classList?.contains("ti-value")) this._commit(e.target);
      });
    }
    this.render();
  }

  attributeChangedCallback(_name, oldValue, newValue) {
    if (oldValue !== newValue) this.render();
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { bubbles: true, composed: true, detail }));
  }

  _select(name) {
    if (name == null || name === this._selected) return;
    this.selected = name;
    this._emit("field-select", { name });
  }

  _commit(box) {
    // A box from an earlier draw must not save into the row shown now. Chromium fires `change` on a focused box
    // while it is being removed, after `data` already holds the new row.
    if (this._clearing || !this.contains(box)) return;
    const name = box.closest("tr.ti-field")?.dataset.name;
    if (name == null || box.readOnly || box.disabled) return;
    const { text, value } = boxValue(box);
    if (text === box.dataset.shown) return;
    box.dataset.shown = text; // emit once per change; the host's next `data` replaces it
    this._emit("field-edit", { name, value });
  }

  _el(tag, className, text) {
    const el = this.ownerDocument.createElement(tag);
    if (className) el.className = className;
    if (text != null) {
      el.textContent = text;
      el.dir = "auto";
    }
    return el;
  }

  render() {
    if (!this.ownerDocument || !this.isConnected) return;
    const fields = this._fields();
    const row = this._data?.row_ref ?? null;
    // Focus and unsaved typing carry over only while the same row is shown.
    const keep = row != null && row === this._shownRow ? this._focusState() : null;
    this._shownRow = row;
    this._drawn += 1;
    this._clearing = true;
    try {
      const prev = this.querySelector("laceleaf-citation.ti-evidence");
      if (prev) prev.citation = [];
      this.textContent = "";
    } finally {
      this._clearing = false;
    }
    this.toggleAttribute("data-empty", !fields.length);
    if (!fields.length) {
      this.append(this._el("div", "ti-none", "No fields"));
      return;
    }
    const table = this._el("table", "ti-table");
    const head = this._el("thead");
    head.innerHTML = '<tr><th>Field</th><th>Value</th><th class="ti-sources">Sources</th></tr>';
    const body = this._el("tbody");
    const rowCites = this._rowCitations();
    for (const f of fields) body.append(this._row(f, this._citesOf(f, rowCites)));
    table.append(head, body);
    const evidence = this.ownerDocument.createElement("laceleaf-citation");
    evidence.className = "ti-evidence";
    for (const attr of ["prefix", "dpi"]) {
      if (this.hasAttribute(attr)) evidence.setAttribute(attr, this.getAttribute(attr));
    }
    this.append(table, evidence);
    this._paintSelection();
    if (keep) this._restoreFocus(keep);
  }

  _focusState() {
    const active = this.ownerDocument.activeElement;
    if (!active || active === this || !this.contains(active)) return null;
    const name = active.closest("tr.ti-field")?.dataset.name;
    if (name == null || !active.closest(".ti-cell")) return null;
    const own = active.classList.contains("ti-value") && active.type !== "checkbox" && active.tagName !== "SELECT";
    const draft = own && active.value !== active.dataset.shown ? active.value : null;
    let caret = null;
    try {
      if (own && active.selectionStart != null) caret = [active.selectionStart, active.selectionEnd];
    } catch {
      caret = null;
    }
    return { name, draft, shown: active.dataset.shown, caret };
  }

  _restoreFocus({ name, draft, shown, caret }) {
    const tr = [...this.querySelectorAll("tr.ti-field")].find((r) => r.dataset.name === name);
    const cell = tr?.querySelector(".ti-cell");
    if (!cell) return;
    const box = cell.querySelector(".ti-value") ?? cell.querySelector(FOCUSABLE);
    if (!box) return;
    box.focus({ preventScroll: true });
    if (!box.classList.contains("ti-value")) return;
    if (draft != null && box.dataset.shown === shown) box.value = draft;
    try {
      const end = box.value?.length ?? 0;
      if (box.setSelectionRange) box.setSelectionRange(...(draft != null && caret ? caret : [end, end]));
    } catch {
      // number and date boxes have no text selection
    }
  }

  _row(f, cites) {
    const name = String(f.name);
    const tr = this._el("tr", "ti-field");
    tr.dataset.name = name;
    const edited = isEdited(f);
    tr.toggleAttribute("data-edited", edited);
    const missing = cites.filter((c) => c.status && c.status !== "located").length;
    tr.toggleAttribute("data-missing", missing > 0);

    tr.append(this._el("td", "ti-name", name));

    const cell = this._el("td", "ti-cell");
    cell.append(this._input(f, name));
    if (edited) {
      const was = this._el("div", "ti-original", "");
      was.append(this._el("span", "ti-edited", "edited"), " was ", this._el("span", "", valueText(f.original) || "(empty)"));
      cell.append(was);
    }
    tr.append(cell);

    const n = cites.length;
    const src = this._el("td", "ti-sources", n ? `${n}${missing ? `, ${missing} not found` : ""}` : "none");
    tr.append(src);
    tr.toggleAttribute("data-uncited", n === 0);
    return tr;
  }

  _input(f, name) {
    if (this._renderInput) {
      let last = JSON.stringify(f.value);
      const drawn = this._drawn;
      const commit = (value) => {
        if (drawn !== this._drawn) return;
        const text = JSON.stringify(value === undefined ? null : value);
        if (text === last) return;
        last = text;
        this._emit("field-edit", { name, value });
      };
      const node = this._renderInput(f, commit);
      if (node) return node;
    }
    const shown = valueText(f.value);
    const type = TYPES.has(f.type) ? f.type : "text";
    let box;
    if (type === "checkbox") {
      box = this._el("input", "ti-value");
      box.type = "checkbox";
      box.checked = f.value === true || f.value === "true";
      box.dataset.shown = String(box.checked);
      box.disabled = Boolean(f.readonly);
      box.dir = "auto";
      // The box sits inside its label so clicking the text toggles it through the same `change` event. With
      // label text the label names the box; without it, the field name does.
      const label = this._el("label", "ti-check");
      label.append(box);
      const text = f.checkbox_label != null ? valueText(f.checkbox_label) : "";
      if (text) label.append(this._el("span", "ti-check-text", text));
      else box.setAttribute("aria-label", name);
      return label;
    } else if (type === "select") {
      box = this._el("select", "ti-value");
      const options = optionsOf(f);
      if (!options.some((o) => valueText(o.value) === shown)) options.unshift({ value: f.value, label: shown });
      box._options = options;
      for (const o of options) {
        const opt = this._el("option", "", o.label);
        opt.value = valueText(o.value);
        box.append(opt);
      }
      box.value = shown;
      box.dataset.shown = shown;
      box.disabled = Boolean(f.readonly);
    } else {
      const multi = type === "textarea" || (type === "text" && (shown.includes("\n") || shown.length > 80));
      box = this._el(multi ? "textarea" : "input", "ti-value");
      if (!multi) box.type = type;
      else box.rows = Math.min(6, Math.max(2, shown.split("\n").length));
      box.value = shown;
      box.dataset.shown = box.value;
      box.readOnly = Boolean(f.readonly);
    }
    box.setAttribute("aria-label", name);
    box.dir = "auto";
    return box;
  }

  _paintSelection() {
    for (const tr of this.querySelectorAll("tr.ti-field")) {
      tr.setAttribute("aria-selected", String(tr.dataset.name === this._selected));
    }
    const evidence = this.querySelector("laceleaf-citation.ti-evidence");
    if (!evidence) return;
    const field = this._field(this._selected);
    const cites = this._citesOf(field);
    if (!cites.length) {
      evidence.citation = [];
    } else if (cites.every((c) => typeof c === "string")) {
      evidence.ref = cites.length === 1 && typeof field?.citations === "string" ? cites[0] : cites;
    } else if (cites.every((c) => typeof c !== "string")) {
      evidence.citation = cites;
    } else {
      evidence._setMixed(cites);
    }
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-inspector")) {
  customElements.define("laceleaf-inspector", LaceleafInspector);
}
