/**
 * `<laceleaf-filter>`: a toggle or choice that narrows a `<laceleaf-table>` (`for="list"`), with no page script.
 * Any `for` target with a `setFilter(name, fn)` method works the same way (`fn` is null to remove the filter).
 *
 * Toggle-button mode (default), one test on `key` per element:
 *   empty             the key is null, undefined, "" or an empty list
 *   equals="open"     the key, as text, is exactly this value
 *   contains="budget" the key is a list containing this value (or a scalar matching it)
 *   (none)            the key is truthy (a non-empty list counts as true)
 * `pressed` starts it on.
 * Choice mode (when `choose` is set or <option> children are present): renders a <select class="tf-select">.
 *   An empty option value ("") turns the filter off; an option with `data-any` matches any truthy/non-empty
 *   value; any other value matches `contains` (if set) else exact text equality. Dynamic choices can be set
 *   via `filter.options = [...]` (strings or `{value, label, any}`), with optional `all="..."` and `any="..."`.
 * Events: `filter-change` `{on, value, any, shown}` where `shown` is how many rows are left (the target's
 * `shownCount`).
 */

import { truthy } from "./laceleaf-bind.js";

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;

const ANY_SENTINEL = "\u0000laceleaf-any";

export class LaceleafFilter extends BaseElement {
  connectedCallback() {
    if (this.button || this.select) return;
    this.classList.add("tf");
    this._name = Symbol("laceleaf-filter");
    const hasOptions = Boolean(this.querySelector(":scope > option"));
    if (this.hasAttribute("choose") || hasOptions) {
      this.select = document.createElement("select");
      this.select.className = "tf-select";
      const label = this.getAttribute("label");
      if (label) this.select.setAttribute("aria-label", label);
      if (hasOptions) {
        const staticOpts = [...this.querySelectorAll(":scope > option")];
        for (const o of staticOpts) {
          if (o.hasAttribute("data-any") && !o.value) o.value = ANY_SENTINEL;
        }
        const hadSelected = staticOpts.some((o) => o.hasAttribute("selected"));
        const hasEmpty = staticOpts.some((o) => !o.hasAttribute("data-any") && o.value === "");
        const items = [];
        if (!hasEmpty) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = this.getAttribute("all") ?? "All";
          items.push(opt);
        }
        const anyLabel = this.getAttribute("any");
        if (anyLabel != null && !staticOpts.some((o) => o.hasAttribute("data-any"))) {
          const opt = document.createElement("option");
          opt.value = ANY_SENTINEL;
          opt.setAttribute("data-any", "");
          opt.textContent = anyLabel || "Any";
          items.push(opt);
        }
        items.push(...staticOpts);
        this.select.append(...items);
        if (!hadSelected && !hasEmpty) this.select.value = "";
      } else {
        this._buildSelectOptions(this._pendingOptions || []);
      }
      this.replaceChildren(this.select);
      this.select.addEventListener("change", () => this._apply(Boolean(this.select.value)));
      this._apply(Boolean(this.select.value));
      return;
    }
    this.button = document.createElement("button");
    this.button.type = "button";
    this.button.className = "tf-button";
    this.button.append(...this.childNodes);
    this.append(this.button);
    this.button.addEventListener("click", () => this.toggle());
    this._apply(this.hasAttribute("pressed"));
  }

  disconnectedCallback() {
    const target = this._table();
    if ((this.button || this.select) && typeof target?.setFilter === "function") target.setFilter(this._name, null);
  }

  get on() {
    if (this.select) return Boolean(this.select.value);
    return this.button?.getAttribute("aria-pressed") === "true";
  }
  set on(v) {
    if (this.select) {
      if (!v) {
        this.value = "";
      } else if (!this.on) {
        if (this._lastChoice?.any && this.select.querySelector("option[data-any]")) {
          this.any = true;
        } else if (this._lastChoice && !this._lastChoice.any
            && [...this.select.options].some((o) => !o.hasAttribute("data-any") && o.value === this._lastChoice.value)) {
          this.value = this._lastChoice.value;
        } else {
          const first = [...this.select.options].find((o) => o.value !== "");
          if (first) {
            this.select.value = first.value;
            this._apply(true);
          }
        }
      }
      return;
    }
    this._apply(Boolean(v));
  }
  get value() {
    if (!this.select) return null;
    const opt = this.select.selectedOptions[0];
    if (opt?.hasAttribute("data-any")) return null;
    return this.select.value;
  }
  set value(v) {
    if (!this.select) return;
    const want = v == null ? "" : String(v);
    const match = [...this.select.options].find((o) => !o.hasAttribute("data-any") && o.value === want);
    this.select.value = match ? match.value : "";
    this._apply(Boolean(this.select.value));
  }
  get any() {
    return Boolean(this.select?.selectedOptions[0]?.hasAttribute("data-any"));
  }
  set any(v) {
    if (!this.select) return;
    if (v) {
      const anyOpt = this.select.querySelector("option[data-any]");
      if (anyOpt) this.select.value = anyOpt.value;
    } else if (this.any) {
      this.select.value = "";
    }
    this._apply(Boolean(this.select.value));
  }
  get options() {
    return this._options || [];
  }
  set options(list) {
    this._options = Array.isArray(list) ? list : [];
    if (!this.select) {
      this._pendingOptions = this._options;
      return;
    }
    const prevWasAny = this.any;
    const prevVal = prevWasAny ? "" : this.select.value;
    this._buildSelectOptions(this._options);
    if (prevWasAny) {
      const anyOpt = this.select.querySelector("option[data-any]");
      this.select.value = anyOpt ? anyOpt.value : "";
    } else if (prevVal && [...this.select.options].some((o) => !o.hasAttribute("data-any") && o.value === prevVal)) {
      this.select.value = prevVal;
    } else {
      this.select.value = "";
    }
    const nowAny = this.any;
    const nowVal = nowAny ? "" : this.select.value;
    if (nowAny !== prevWasAny || nowVal !== prevVal) this._apply(Boolean(this.select.value));
  }

  _buildSelectOptions(list) {
    const items = [];
    const allLabel = this.getAttribute("all");
    const hasEmpty = list.some((x) => typeof x === "object" && x && !x.any && x.value === "");
    if (!hasEmpty) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = allLabel ?? "All";
      items.push(opt);
    }
    const anyLabel = this.getAttribute("any");
    if (anyLabel != null && !list.some((x) => typeof x === "object" && x && x.any)) {
      const opt = document.createElement("option");
      opt.value = ANY_SENTINEL;
      opt.setAttribute("data-any", "");
      opt.textContent = anyLabel || "Any";
      items.push(opt);
    }
    for (const item of list) {
      if (item == null || item === "") continue;
      const opt = document.createElement("option");
      if (typeof item === "object") {
        if (item.any) {
          opt.value = ANY_SENTINEL;
          opt.setAttribute("data-any", "");
          opt.textContent = item.label ?? "Any";
        } else {
          opt.value = item.value == null ? "" : String(item.value);
          opt.textContent = item.label ?? opt.value;
        }
      } else {
        opt.value = String(item);
        opt.textContent = String(item);
      }
      items.push(opt);
    }
    this.select.replaceChildren(...items);
  }

  toggle() {
    this.on = !this.on;
  }

  _table() { return document.getElementById(this.getAttribute("for") || ""); }

  _matchesContains(v, want) {
    if (Array.isArray(v)) return v.some((x) => x != null && String(x) === want);
    return v != null && String(v) === want;
  }

  test(row) {
    const v = row == null ? undefined : row[this.getAttribute("key")];
    if (this.select) {
      const opt = this.select.selectedOptions[0];
      if (!opt || !opt.value) return true;
      if (opt.hasAttribute("data-any")) return truthy(v);
      if (this.hasAttribute("contains")) return this._matchesContains(v, opt.value);
      return v != null && String(v) === opt.value;
    }
    if (this.hasAttribute("empty")) return v == null || v === "" || (Array.isArray(v) && v.length === 0);
    if (this.getAttribute("contains")) return this._matchesContains(v, this.getAttribute("contains"));
    if (this.hasAttribute("equals")) return v != null && String(v) === this.getAttribute("equals");
    return truthy(v);
  }

  async _apply(on) {
    if (this.select && on) {
      this._lastChoice = this.any ? { any: true } : { any: false, value: this.select.value };
    }
    if (this.button) this.button.setAttribute("aria-pressed", String(on));
    this.toggleAttribute("data-on", on);
    const el = this._table();
    if (el?.localName.includes("-")) await customElements.whenDefined(el.localName);
    else await null;
    const table = this._table();
    if (typeof table?.setFilter !== "function") return;
    table.setFilter(this._name, on ? (row) => this.test(row) : null);
    this.dispatchEvent(new CustomEvent("filter-change", {
      bubbles: true,
      detail: { on, value: this.value, any: this.any, shown: table.shownCount },
    }));
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-filter")) customElements.define("laceleaf-filter", LaceleafFilter);
