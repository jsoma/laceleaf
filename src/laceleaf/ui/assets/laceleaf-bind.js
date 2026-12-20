/**
 * Pure ESM cell formatters and DOM `<template>` binding helpers shared by Laceleaf UI components.
 * Zero DOM globals are touched at import time so Node.js unit checks can import this module directly.
 */

const isPlain = (v) => Boolean(v && typeof v === "object" && !Array.isArray(v) && (Object.getPrototypeOf(v) === Object.prototype || Object.getPrototypeOf(v) === null));
const finiteNum = (v) => (v == null || typeof v === "boolean" || (typeof v === "string" && !v.trim()) ? null : Number.isFinite(Number(v)) ? Number(v) : null);

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0)), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${r}` : `${m}:${r}`;
}

export function isPoint(v) {
  if (!isPlain(v) || Object.keys(v).length !== 2 || !Object.hasOwn(v, "lat") || !Object.hasOwn(v, "lon")) return false;
  const lat = finiteNum(v.lat), lon = finiteNum(v.lon);
  return lat !== null && lon !== null && lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180;
}

function formatCitation(c) {
  if (!isPlain(c)) return "";
  if (!(typeof c.file === "string" || typeof c.ref === "string" || (c.surface && typeof c.surface === "object") || (typeof c.unit_ref === "string" && (c.page != null || c.t0 != null || c.label != null)))) return "";
  const file = (typeof c.file === "string" && c.file) || (typeof c.surface?.file === "string" && c.surface.file) || "";
  const page = c.page ?? c.surface?.page ?? null;
  const t0 = finiteNum(c.t0 ?? c.location?.t0 ?? c.time_range?.t0), t1 = finiteNum(c.t1 ?? c.location?.t1 ?? c.time_range?.t1);
  if (file) {
    if (page != null && page !== "") return `${file} p.${page}`;
    if (t0 !== null) return `${file} ${!Number.isFinite(t1) || t1 - t0 < 1 ? fmtTime(t0) : `${fmtTime(t0)}\u2013${fmtTime(t1)}`}`;
    return file;
  }
  if (typeof c.label === "string" && c.label.trim()) return c.label.trim();
  if (typeof c.ref === "string" && c.ref.trim()) { const r = c.ref.trim(), h = r.indexOf("#"); return h > 0 ? r.slice(0, h) : r; }
  return c.unit_ref != null ? String(c.unit_ref) : "";
}

export function formatCellValue(value, digits) {
  if (value == null) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number") return digits != null && digits !== "" ? value.toFixed(Number(digits)) : String(value);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (isPoint(value)) { const d = digits != null && digits !== "" ? Number(digits) : 4; return `${Number(value.lat).toFixed(d)}, ${Number(value.lon).toFixed(d)}`; }
  const cite = formatCitation(value);
  if (cite) return cite;
  if (Array.isArray(value)) {
    if (!value.length) return "";
    return value.map((v) => formatCellValue(v, digits)).filter((s) => s !== "").join(value.some(isPoint) ? "; " : ", ");
  }
  if (isPlain(value)) { try { return JSON.stringify(value); } catch { return String(value); } }
  return String(value);
}

const TEXT_ENTRY = [
  "input:not([type])", "input[type=text]", "input[type=search]", "input[type=email]", "input[type=url]",
  "input[type=tel]", "input[type=password]", "input[type=number]", "textarea",
  "[contenteditable='']", "[contenteditable=true]", "[contenteditable=plaintext-only]",
].join(",");

/** True when `el` takes typed text (a checkbox, radio, button or range slider does not). */
export function isTextEntry(el) {
  return Boolean(el && el.nodeType === 1 && el.matches(TEXT_ENTRY));
}

export const show = (value, digits) => formatCellValue(value, digits);
export const truthy = (v) => (Array.isArray(v) ? v.length > 0 : Boolean(v));
const get = (obj, key) => (key === "." ? (obj && typeof obj === "object" && "." in obj ? obj["."] : obj) : obj?.[key]);

export function bind(root, obj) {
  const values = [];
  for (const el of [root, ...root.querySelectorAll("*")]) {
    const d = el.dataset;
    if (!d || el.closest("[data-each]")) continue;
    if (d.text !== undefined) el.textContent = show(get(obj, d.text), d.digits);
    if (d.show !== undefined) el.hidden = !truthy(get(obj, d.show));
    if (d.checked !== undefined) el.checked = truthy(get(obj, d.checked));
    if (d.value !== undefined) values.push(el);
    if (d.attr !== undefined) {
      for (const pair of d.attr.trim().split(/\s+/)) {
        const [name, key] = pair.split(":"), v = get(obj, key ?? name);
        if (v == null || v === false) el.removeAttribute(name);
        else el.setAttribute(name, v === true ? "" : show(v, d.digits));
      }
    }
  }
  for (const el of [...root.querySelectorAll("[data-each]")]) {
    if (el.parentElement?.closest("[data-each]")) continue;
    const items = get(obj, el.dataset.each), list = Array.isArray(items) ? items : items == null ? [] : [items];
    const frag = document.createDocumentFragment();
    for (const item of list) {
      const copy = el.cloneNode(true);
      copy.removeAttribute("data-each");
      bind(copy, item && typeof item === "object" ? { ...item, ".": item } : { ".": item });
      frag.append(copy);
    }
    el.replaceWith(frag);
  }
  for (const el of values) { const v = get(obj, el.dataset.value); el.value = v == null ? "" : show(v, el.dataset.digits); }
  return root;
}

export function setDataAttrs(el, obj, keys) {
  for (const k of keys) {
    const name = "data-" + k.replace(/[A-Z_]/g, (c) => "-" + (c === "_" ? "" : c.toLowerCase())).replace(/-+/g, "-");
    const v = obj[k];
    if (v == null || v === false || (Array.isArray(v) && !v.length)) el.removeAttribute(name);
    else el.setAttribute(name, v === true ? "" : Array.isArray(v) ? v.join(" ") : String(v));
  }
}
