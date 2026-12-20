/**
 * `<laceleaf-entry>`: one line of text entry; Tab takes the suggestion shown after the typed text.
 *
 * It never stores anything; it reports keys as events and the page decides what they mean.
 * Attributes: `placeholder`, `label`, `sticky`. Properties: `value`, `suggestions`, `input`, `focus()`.
 * Events: `entry-submit` `{text, shift}` (cancelable: `preventDefault()` keeps the text in the box),
 * `entry-escape` `{text}`, `entry-delete` `{}`. See `ELEMENTS.md`.
 */

import { isTextEntry } from "./laceleaf-bind.js";

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;

/** True when focus moving to `el` should stay there: a text entry, a select, or a date or time box. */
function takesFocus(el) {
  return isTextEntry(el) || Boolean(el && el.nodeType === 1 && el.matches(
    "select, input[type=date], input[type=time], input[type=datetime-local], input[type=month], input[type=week]",
  ));
}

/** First suggestion starting with `text` (case-insensitive), else the first containing it, else null. */
export function completeFrom(suggestions, text) {
  const t = String(text || "").trim().toLowerCase();
  if (!t) return null;
  const list = (suggestions || []).map(String);
  return list.find((s) => s.toLowerCase().startsWith(t)) || list.find((s) => s.toLowerCase().includes(t)) || null;
}

export class LaceleafEntry extends BaseElement {
  constructor() {
    super();
    this._suggestions = [];
  }

  connectedCallback() {
    if (!this.input) {
      this.classList.add("te");
      this.input = document.createElement("input");
      this.input.type = "text";
      this.input.autocomplete = "off";
      this.input.spellcheck = false;
      if (this.hasAttribute("placeholder")) this.input.placeholder = this.getAttribute("placeholder");
      if (this.hasAttribute("label")) this.input.setAttribute("aria-label", this.getAttribute("label"));
      this.input.classList.add("te-input");
      this.append(this.input);
      this.hint = document.createElement("span");
      this.hint.className = "te-hint";
      this.hint.setAttribute("aria-live", "polite");
      this.append(this.hint);
      this.input.addEventListener("keydown", (e) => this._key(e));
      this.input.addEventListener("input", () => this._showHint());
    }
    if (this.hasAttribute("sticky") && !this._unstick) this._makeSticky();
  }

  disconnectedCallback() {
    if (this._unstick) { this._unstick(); this._unstick = null; }
  }

  get value() { return this.input ? this.input.value : ""; }
  set value(v) {
    this.input.value = v == null ? "" : String(v);
    this._showHint();
  }

  /** Strings offered by Tab, in order of preference. */
  get suggestions() { return this._suggestions; }
  set suggestions(list) {
    this._suggestions = Array.isArray(list) ? list.filter((s) => s != null && s !== "") : [];
    if (this.input) this._showHint();
  }

  focus(options) { this.input.focus(options); }

  _emit(name, detail, cancelable = false) {
    return this.dispatchEvent(new CustomEvent(name, { bubbles: true, cancelable, detail }));
  }

  _showHint() {
    const c = completeFrom(this._suggestions, this.value);
    const show = c && c !== this.value;
    this.hint.textContent = show ? c : "";
    this.toggleAttribute("data-has-completion", Boolean(show));
    this.toggleAttribute("data-empty", this.value === "");
  }

  _key(e) {
    if (e.isComposing) return;
    if (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey && this.hasAttribute("data-has-completion")) {
      // Tab takes the suggestion shown after the text. With no suggestion showing, Tab moves focus on as usual.
      e.preventDefault();
      const c = completeFrom(this._suggestions, this.value);
      this.value = c;
      this.input.setSelectionRange(c.length, c.length);
      this.input.dispatchEvent(new Event("input", { bubbles: true, composed: true }));
    } else if (e.key === "Enter" && !e.altKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      const text = this.value;
      // Clear before anyone else runs, so text typed right after Enter starts a new name.
      this.value = "";
      if (!this._emit("entry-submit", { text, shift: e.shiftKey }, true) && this.value === "") {
        this.value = text;
        this.input.setSelectionRange(text.length, text.length);
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      const text = this.value;
      this.value = "";
      this._emit("entry-escape", { text });
    } else if (e.key === "Delete" && this.value === "") {
      e.preventDefault();
      this._emit("entry-delete", {});
    }
  }

  // A sticky entry keeps focus through clicks on the page: buttons, checkboxes, rows, the timeline.
  // It gives focus up to another text entry, a select or date box, to keyboard navigation, and when the mouse
  // selected text.
  _makeSticky() {
    let pointerDown = false;
    let wantBack = false;
    const onDown = () => { pointerDown = true; };
    const onBlur = (e) => {
      if (pointerDown && !takesFocus(e.relatedTarget)) wantBack = true;
    };
    const release = () => {
      pointerDown = false;
      if (!wantBack) return;
      wantBack = false;
      const sel = window.getSelection();
      if (sel && !sel.isCollapsed && sel.toString().trim()) return; // the person is selecting row text
      if (takesFocus(document.activeElement) && document.activeElement !== this.input) return;
      const end = this.input.value.length;
      this.input.focus({ preventScroll: true });
      this.input.setSelectionRange(end, end);
    };
    document.addEventListener("pointerdown", onDown, true);
    this.input.addEventListener("blur", onBlur);
    document.addEventListener("pointerup", release, true);
    document.addEventListener("pointercancel", release, true);
    this._unstick = () => {
      document.removeEventListener("pointerdown", onDown, true);
      this.input.removeEventListener("blur", onBlur);
      document.removeEventListener("pointerup", release, true);
      document.removeEventListener("pointercancel", release, true);
    };
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-entry")) customElements.define("laceleaf-entry", LaceleafEntry);
