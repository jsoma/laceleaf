/**
 * `<laceleaf-map>`: MapLibre GL web component for MVT point tiles from any Laceleaf geo table and `GeoBox`/GeoJSON shapes.
 *
 * Point-tile mode (server-backed via `laceleaf.ui` `/tables/<table>/tiles/...` routes):
 * - `table` (attribute `table`): bucket table or layer containing a `Point` column or `lat`/`lon` columns.
 * - `point` (attribute `point`): optional `Point` column name (overrides bindings or disambiguates multiple `Point` columns).
 * - `prefix` (attribute `prefix`, default `"/laceleaf"`): mount prefix of `laceleaf.ui`.
 * - `basemap` (attribute `basemap`, `"plain"` | `"osm"`, default `"plain"`): background style when `tile-url` is omitted.
 * - `tileUrl` (attribute `tile-url`): optional XYZ raster tile URL template `{z}`, `{x}`, `{y}` (default `null`, no network calls).
 * - `label` (attribute `label`): optional column name for point labels (defaults to server-selected label column).
 * - `attribution` (attribute `attribution`): optional basemap attribution string.
 * - `query` (attribute `query`): optional filter query string forwarded to `tiles/meta` and `tiles/{z}/{x}/{y}.mvt`.
 *
 * Shape mode (standalone, zero server calls):
 * - `shapes`: array of `GeoBox` dicts (`{west, south, east, north, epsg?, key?, label?}`), `Citation.to_dict()` objects
 *   with a `GeoBox` location, or GeoJSON `Polygon` / `MultiPolygon` / `Feature` objects.
 * - `selected` (attribute `selected`): key of the selected shape, or `null`.
 *
 * Methods:
 * - `fitBounds()`: fit all points or shapes in the viewport.
 * - `zoomBy(factor)`: zoom in (`> 1`) or out (`< 1`) around the center.
 * - `zoomTo(lon, lat, zoom)`: jump MapLibre directly to `(lon, lat, zoom)`.
 * - `queryRenderedFeatures()`: inspect rendered vector-tile point features on the active MapLibre layer.
 * - `reload()`: re-fetch table metadata and refresh tiles.
 *
 * Events (bubbling, composed):
 * - `map-meta` `{table, point_col, label_col, key_col, total_rows, mapped_rows, unique_locations, bounds, top_locations, tile_version}`:
 *   emitted after table metadata loads.
 * - `point-select` `{lat, lon, point_count, label}` (cancelable): emitted when an exact point is clicked.
 * - `shape-select` `{key, shape, index}` (cancelable): emitted when a shape is clicked or keyboard-activated.
 */

import { relationRef } from "./laceleaf-client.js";

const BaseElement = typeof HTMLElement === "undefined" ? class {} : HTMLElement;
const SVG_NS = "http://www.w3.org/2000/svg";
const DEFAULT_OSM_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";

function isObj(v) {
  return v != null && typeof v === "object" && !Array.isArray(v);
}

function finiteNum(v) {
  if (v == null || typeof v === "boolean" || (typeof v === "string" && !v.trim())) return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function cleanPrefix(prefix = "/laceleaf") {
  const stripped = String(prefix ?? "/laceleaf").trim().replace(/^\/+|\/+$/g, "");
  return stripped ? `/${stripped}` : "";
}

function cleanRing(ring) {
  if (!Array.isArray(ring) || ring.length < 3) return null;
  const pts = [];
  for (const pt of ring) {
    if (!Array.isArray(pt) || pt.length < 2) return null;
    const x = finiteNum(pt[0]);
    const y = finiteNum(pt[1]);
    if (x == null || y == null) return null;
    pts.push([x, y]);
  }
  return pts;
}

function ringsFromGeometry(geom) {
  if (!isObj(geom) || !Array.isArray(geom.coordinates)) return null;
  if (geom.type === "Polygon") {
    const rings = geom.coordinates.map(cleanRing).filter(Boolean);
    return rings.length ? [rings] : null;
  }
  if (geom.type === "MultiPolygon") {
    const polys = [];
    for (const poly of geom.coordinates) {
      if (!Array.isArray(poly)) continue;
      const rings = poly.map(cleanRing).filter(Boolean);
      if (rings.length) polys.push(rings);
    }
    return polys.length ? polys : null;
  }
  return null;
}

function boxRings(obj) {
  const west = finiteNum(obj.west);
  const south = finiteNum(obj.south);
  const east = finiteNum(obj.east);
  const north = finiteNum(obj.north);
  if (west == null || south == null || east == null || north == null || !(west < east) || !(south < north)) {
    return null;
  }
  return [[[[west, south], [east, south], [east, north], [west, north], [west, south]]]];
}

/** Normalize a GeoBox, Citation dict, GeoJSON Polygon/MultiPolygon/Feature, or `{polygon}` entry. */
export function normalizeShape(raw, index) {
  if (!isObj(raw)) return null;
  let source = raw;
  let epsg = finiteNum(raw.epsg);
  let label = raw.label != null ? String(raw.label) : null;
  let key =
    raw.key != null && raw.key !== ""
      ? String(raw.key)
      : raw.id != null && raw.id !== ""
        ? String(raw.id)
        : null;

  if (raw.type === "Feature" && isObj(raw.geometry)) {
    const props = isObj(raw.properties) ? raw.properties : {};
    if (key == null) {
      key = props.key != null && props.key !== "" ? String(props.key) : props.id != null && props.id !== "" ? String(props.id) : null;
    }
    if (label == null) {
      const rawLabel = props.label ?? props.name ?? props.title;
      if (rawLabel != null && rawLabel !== "") label = String(rawLabel);
    }
    if (epsg == null && props.epsg != null) epsg = finiteNum(props.epsg);
    source = raw.geometry;
  } else if (isObj(raw.location) && raw.west == null && raw.geometry == null && raw.polygon == null) {
    if (key == null) {
      key = raw.ref != null && raw.ref !== "" ? String(raw.ref) : raw.unit_ref != null && raw.unit_ref !== "" ? String(raw.unit_ref) : null;
    }
    if (label == null) {
      const rawLabel = raw.quote ?? raw.file;
      if (rawLabel != null && rawLabel !== "") label = String(rawLabel);
    }
    source = raw.location;
    if (epsg == null && source.epsg != null) epsg = finiteNum(source.epsg);
  }

  let polygons = null;
  let isGeoJson = raw.type === "Feature" && isObj(raw.geometry);
  if (source.type === "Polygon" || source.type === "MultiPolygon") {
    polygons = ringsFromGeometry(source);
    isGeoJson = true;
  } else if (isObj(source.geometry)) {
    polygons = ringsFromGeometry(source.geometry);
    isGeoJson = true;
  } else if (Array.isArray(source.polygon)) {
    const r = cleanRing(source.polygon);
    polygons = r ? [[r]] : null;
  } else if (Array.isArray(source.rings)) {
    const rings = source.rings.map(cleanRing).filter(Boolean);
    polygons = rings.length ? [rings] : null;
  } else {
    polygons = boxRings(source);
  }
  if (!polygons) return null;

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const poly of polygons) {
    for (const ring of poly) {
      for (const [x, y] of ring) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  const inLonLat = minX >= -180 && maxX <= 180 && minY >= -90 && maxY <= 90;
  if (epsg == null && isGeoJson && inLonLat) epsg = 4326;
  return {
    key: key ?? String(index),
    index,
    label,
    epsg,
    polygons,
    bounds: { minX, minY, maxX, maxY },
    raw,
  };
}

/** Validate that all shapes share a compatible CRS; returns `null` or a human-readable error message. */
export function checkCrsCompatibility(normalized) {
  if (normalized.length <= 1) return null;
  const explicit = new Set();
  let hasUnspecifiedGeo = false;
  let hasUnspecifiedPlanar = false;
  for (const item of normalized) {
    if (item.epsg != null) {
      explicit.add(item.epsg);
    } else {
      const { minX, minY, maxX, maxY } = item.bounds;
      if (minX >= -180 && maxX <= 180 && minY >= -90 && maxY <= 90) hasUnspecifiedGeo = true;
      else hasUnspecifiedPlanar = true;
    }
  }
  const labels = [...explicit].sort((a, b) => a - b).map((c) => `EPSG:${c}`);
  if (explicit.size > 1) {
    return `Mixed CRS (${labels.join(", ")}): all shapes must share a common coordinate system.`;
  }
  if (explicit.size === 1) {
    const [only] = explicit;
    if (only === 4326 && hasUnspecifiedPlanar) {
      return "Mixed CRS (EPSG:4326, planar): all shapes must share a common coordinate system.";
    }
    if (only !== 4326 && (hasUnspecifiedGeo || hasUnspecifiedPlanar)) {
      return `Mixed CRS (EPSG:${only}, unspecified): all shapes must share a common coordinate system.`;
    }
  }
  if (explicit.size === 0 && hasUnspecifiedGeo && hasUnspecifiedPlanar) {
    return "Mixed CRS (geographic, planar): all shapes must share a common coordinate system.";
  }
  return null;
}

/** Choose `"mercator"` for EPSG:4326 / geographic lat-lon coordinates, `"mixed"` on CRS mismatch, else `"planar"`. */
export function chooseProjection(normalized) {
  if (!normalized.length) return "mercator";
  if (checkCrsCompatibility(normalized)) return "mixed";
  const epsgs = new Set(normalized.map((s) => s.epsg).filter((e) => e != null));
  if (epsgs.size === 1) return epsgs.has(4326) ? "mercator" : "planar";
  const allLonLat = normalized.every(({ bounds }) =>
    bounds.minX >= -180 && bounds.maxX <= 180 && bounds.minY >= -90 && bounds.maxY <= 90
  );
  return allLonLat ? "mercator" : "planar";
}

function closeRing(ring) {
  if (!ring.length) return ring;
  const first = ring[0];
  const last = ring[ring.length - 1];
  return first[0] === last[0] && first[1] === last[1] ? ring : [...ring, first];
}

function shapesToGeoJson(shapes, selectedKey) {
  return {
    type: "FeatureCollection",
    features: shapes.map((s) => ({
      type: "Feature",
      id: s.index,
      geometry:
        s.polygons.length === 1
          ? { type: "Polygon", coordinates: s.polygons[0].map(closeRing) }
          : { type: "MultiPolygon", coordinates: s.polygons.map((p) => p.map(closeRing)) },
      properties: {
        key: s.key,
        index: s.index,
        label: s.label || s.key,
        selected: selectedKey != null && s.key === selectedKey,
      },
    })),
  };
}

let maplibrePromise = null;
function loadMapLibre() {
  if (typeof window === "undefined" || typeof document === "undefined") return Promise.resolve(null);
  if (window.maplibregl) return Promise.resolve(window.maplibregl);
  if (maplibrePromise) return maplibrePromise;
  maplibrePromise = new Promise((resolve) => {
    const cssUrl = new URL("./maplibre-gl.css", import.meta.url).href;
    const jsUrl = new URL("./maplibre-gl.js", import.meta.url).href;
    if (!document.querySelector('link[data-laceleaf-vendor="maplibre-gl"]')) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = cssUrl;
      link.dataset.laceleafVendor = "maplibre-gl";
      document.head.appendChild(link);
    }
    const script = document.createElement("script");
    script.src = jsUrl;
    script.async = true;
    script.onload = () => resolve(window.maplibregl || null);
    script.onerror = () => resolve(null);
    document.head.appendChild(script);
  });
  return maplibrePromise;
}

function buildMapStyle(tileUrl, attribution) {
  if (!tileUrl) {
    return {
      version: 8,
      sources: {},
      layers: [{ id: "bg", type: "background", paint: { "background-color": "#f4f1ea" } }],
    };
  }
  const absTileUrl =
    typeof window !== "undefined" && !/^https?:\/\//i.test(tileUrl)
      ? new URL(tileUrl, window.location.href).href
      : tileUrl;
  return {
    version: 8,
    sources: {
      basemap: {
        type: "raster",
        tiles: [absTileUrl],
        tileSize: 256,
        attribution: attribution || "",
      },
    },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": "#f4f1ea" } },
      { id: "basemap-tiles", type: "raster", source: "basemap", minzoom: 0, maxzoom: 19 },
    ],
  };
}

export class LaceleafMap extends BaseElement {
  static observedAttributes = ["table", "point", "prefix", "basemap", "tile-url", "label", "selected", "attribution", "query"];

  constructor() {
    super();
    this._shapes = [];
    this._normalized = [];
    this._projection = "mercator";
    this._error = null;
    this._selected = null;
    this._meta = null;
    this._fallback = false;
    this._map = null;
    this._mapKey = "";
    this._loadSeq = 0;
    this._planarZoom = 1;
    this._built = false;
  }

  get table() { return this.getAttribute("table") || ""; }
  set table(v) {
    if (v) this.setAttribute("table", String(v));
    else this.removeAttribute("table");
  }

  get point() { return this.getAttribute("point") || ""; }
  set point(v) {
    if (v) this.setAttribute("point", String(v));
    else this.removeAttribute("point");
  }

  get prefix() { return this.getAttribute("prefix") || "/laceleaf"; }
  set prefix(v) {
    if (v != null) this.setAttribute("prefix", String(v));
    else this.removeAttribute("prefix");
  }

  get basemap() { return this.getAttribute("basemap") || "plain"; }
  set basemap(v) {
    if (v) this.setAttribute("basemap", String(v));
    else this.removeAttribute("basemap");
  }

  get tileUrl() { return this.getAttribute("tile-url") || null; }
  set tileUrl(v) {
    if (v) this.setAttribute("tile-url", String(v));
    else this.removeAttribute("tile-url");
  }

  get label() { return this.getAttribute("label") || ""; }
  set label(v) {
    if (v) this.setAttribute("label", String(v));
    else this.removeAttribute("label");
  }

  get attribution() { return this.getAttribute("attribution") || ""; }
  set attribution(v) {
    if (v) this.setAttribute("attribution", String(v));
    else this.removeAttribute("attribution");
  }

  get query() { return (this.getAttribute("query") || "").trim().replace(/^\?+/, ""); }
  set query(v) {
    const cleaned = v != null ? String(v).trim().replace(/^\?+/, "") : "";
    if (cleaned) this.setAttribute("query", cleaned);
    else this.removeAttribute("query");
  }

  get selected() { return this._selected; }
  set selected(v) {
    const next = v != null && v !== "" ? String(v) : null;
    if (next === this._selected) return;
    this._selected = next;
    if (next != null) this.setAttribute("selected", next);
    else this.removeAttribute("selected");
    this._syncSelectedVisual();
  }

  get shapes() { return this._shapes; }
  set shapes(list) {
    this._shapes = Array.isArray(list) ? list : [];
    this._normalized = this._shapes.map((s, i) => normalizeShape(s, i)).filter(Boolean);
    this._error = checkCrsCompatibility(this._normalized);
    this._projection = chooseProjection(this._normalized);
    this._planarZoom = 1;
    if (this.isConnected) this._render();
  }

  get projection() { return this._projection; }
  get error() { return this._error; }
  get meta() { return this._meta; }
  get fallback() { return this._fallback; }
  get tileVersion() { return this._meta?.tile_version || ""; }

  connectedCallback() {
    this._ensureDom();
    this._render();
  }

  disconnectedCallback() {
    this._destroyMap();
  }

  attributeChangedCallback(name, oldVal, newVal) {
    if (oldVal === newVal) return;
    if (name === "selected") {
      this._selected = newVal != null && newVal !== "" ? String(newVal) : null;
      this._syncSelectedVisual();
      return;
    }
    if (this.isConnected) this._render();
  }

  _ensureDom() {
    if (this._built) return;
    this._built = true;
    this.textContent = "";

    const stage = document.createElement("div");
    stage.className = "tm-stage";

    const canvasHost = document.createElement("div");
    canvasHost.className = "tm-canvas";

    const controls = document.createElement("div");
    controls.className = "tm-controls";
    const mkBtn = (text, label, onClick) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tm-btn";
      b.textContent = text;
      b.setAttribute("aria-label", label);
      b.addEventListener("click", onClick);
      return b;
    };
    controls.append(
      mkBtn("+", "Zoom in", () => this.zoomBy(1.5)),
      mkBtn("-", "Zoom out", () => this.zoomBy(1 / 1.5)),
      mkBtn("Fit", "Fit shapes", () => this.fitBounds()),
    );

    const banner = document.createElement("div");
    banner.className = "tm-fallback-banner";
    banner.hidden = true;

    const msg = document.createElement("div");
    msg.className = "tm-message";
    msg.hidden = true;

    stage.append(canvasHost, controls, banner, msg);

    const metaEl = document.createElement("div");
    metaEl.className = "tm-meta";

    this.append(stage, metaEl);
    this._stage = stage;
    this._canvasHost = canvasHost;
    this._banner = banner;
    this._msg = msg;
    this._metaEl = metaEl;
  }

  _destroyMap() {
    this._loadSeq += 1;
    if (this._map) {
      try { this._map.remove(); } catch {}
      this._map = null;
    }
    this._mapKey = "";
    this._fallback = false;
  }

  _resolvedTileUrl() {
    if (this.tileUrl) return this.tileUrl;
    if (this.basemap === "osm") return DEFAULT_OSM_URL;
    return null;
  }

  _resolvedAttribution() {
    if (this.attribution) return this.attribution;
    if (!this.tileUrl && this.basemap === "osm") return "© OpenStreetMap contributors";
    return "";
  }

  _extraQueryParams() {
    const params = new URLSearchParams(this.query);
    params.delete("label");
    params.delete("point");
    params.delete("v");
    return params;
  }

  reload() {
    this._destroyMap();
    if (this.isConnected) this._render();
  }

  fitBounds() {
    if (this._map) {
      const b = this._activeGeoBounds();
      if (b) {
        if (b.maxLon > b.minLon || b.maxLat > b.minLat) {
          this._map.fitBounds([[b.minLon, b.minLat], [b.maxLon, b.maxLat]], { padding: 40, maxZoom: 14, duration: 0 });
        } else {
          this._map.jumpTo({ center: [b.minLon, b.minLat], zoom: 11 });
        }
      }
      return;
    }
    if (this._projection === "planar" && this._normalized.length) {
      this._planarZoom = 1;
      this._drawPlanarSvg();
    }
  }

  zoomBy(factor) {
    if (!Number.isFinite(factor) || factor <= 0) return;
    if (this._map) {
      const delta = Math.log2(factor);
      this._map.jumpTo({ zoom: Math.max(0, Math.min(20, this._map.getZoom() + delta)) });
      return;
    }
    if (this._projection === "planar" && this._normalized.length) {
      this._planarZoom = Math.max(0.25, Math.min(32, this._planarZoom * factor));
      this._drawPlanarSvg();
    }
  }

  zoomTo(lon, lat, zoom) {
    if (this._map) this._map.jumpTo({ center: [lon, lat], zoom });
  }

  queryRenderedFeatures() {
    if (!this._map) return [];
    const layers = ["points-circles", "shapes-fill"].filter((id) => Boolean(this._map.getLayer(id)));
    if (!layers.length) return [];
    return this._map.queryRenderedFeatures({ layers }).map((f) => f.properties || {});
  }

  _activeGeoBounds() {
    if (this.table && this._meta?.bounds) {
      const b = this._meta.bounds;
      const minLon = finiteNum(b.min_lon);
      const maxLon = finiteNum(b.max_lon);
      const minLat = finiteNum(b.min_lat);
      const maxLat = finiteNum(b.max_lat);
      if (minLon != null && maxLon != null && minLat != null && maxLat != null) {
        return { minLon, maxLon, minLat, maxLat };
      }
    }
    if (this._normalized.length && this._projection === "mercator") {
      let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity;
      for (const s of this._normalized) {
        if (s.bounds.minX < minLon) minLon = s.bounds.minX;
        if (s.bounds.maxX > maxLon) maxLon = s.bounds.maxX;
        if (s.bounds.minY < minLat) minLat = s.bounds.minY;
        if (s.bounds.maxY > maxLat) maxLat = s.bounds.maxY;
      }
      if (Number.isFinite(minLon)) return { minLon, maxLon, minLat, maxLat };
    }
    return null;
  }

  _emitShapeSelect(shape) {
    const ev = new CustomEvent("shape-select", {
      detail: { key: shape.key, shape: shape.raw, index: shape.index },
      bubbles: true,
      composed: true,
      cancelable: true,
    });
    if (this.dispatchEvent(ev)) {
      this.selected = shape.key;
    }
  }

  _syncSelectedVisual() {
    if (this._map && this._map.getSource("shapes")) {
      this._map.getSource("shapes").setData(shapesToGeoJson(this._normalized, this._selected));
    }
    if (this._canvasHost) {
      for (const el of this._canvasHost.querySelectorAll(".tm-shape")) {
        const isSel = this._selected != null && el.dataset.key === this._selected;
        if (isSel) el.setAttribute("data-selected", "");
        else el.removeAttribute("data-selected");
        el.setAttribute("aria-pressed", isSel ? "true" : "false");
      }
    }
  }

  _showMessage(text, errorCode = null) {
    this._msg.textContent = text || "";
    this._msg.hidden = !text;
    if (errorCode) {
      this.dataset.state = "error";
      this.dataset.error = errorCode;
    } else {
      delete this.dataset.state;
      delete this.dataset.error;
    }
  }

  _updateMetaBar() {
    const parts = [];
    if (this.table && this._meta) {
      const mapped = Number(this._meta.mapped_rows || 0);
      const unique = Number(this._meta.unique_locations || 0);
      const rawUnfiltered = this._meta.unfiltered_mapped_rows;
      const unfiltered = rawUnfiltered != null ? Number(rawUnfiltered) : NaN;
      if (
        rawUnfiltered != null &&
        Number.isFinite(unfiltered) &&
        (this._meta.filtered || unfiltered !== mapped)
      ) {
        parts.push(
          `${mapped.toLocaleString()} of ${unfiltered.toLocaleString()} mapped · ${unique.toLocaleString()} unique`,
        );
      } else {
        parts.push(
          `${mapped.toLocaleString()} mapped · ${unique.toLocaleString()} unique`,
        );
      }
    } else if (this._normalized.length) {
      const epsgs = [...new Set(this._normalized.map((s) => s.epsg).filter((e) => e != null))];
      if (epsgs.length === 1) parts.push(`EPSG:${epsgs[0]}`);
      else if (this._projection === "mercator") parts.push("EPSG:4326");
      parts.push(`${this._normalized.length} shape${this._normalized.length === 1 ? "" : "s"}`);
    }
    const attr = this._resolvedAttribution();
    if (this._resolvedTileUrl() && attr && this._projection !== "planar") parts.push(attr);
    this._metaEl.textContent = parts.join(" · ");
  }

  async _render() {
    this._ensureDom();
    this._banner.hidden = true;
    this._banner.textContent = "";

    if (this.table) {
      this._showMessage(null);
      await this._renderTableMode();
      return;
    }

    // Shape mode
    if (this._error || this._projection === "mixed") {
      this._destroyMap();
      this._canvasHost.textContent = "";
      this.removeAttribute("data-has-tiles");
      this._showMessage(this._error || "Mixed CRS", "mixed-crs");
      this._updateMetaBar();
      return;
    }

    this._showMessage(null);
    if (!this._normalized.length) {
      this._destroyMap();
      this._canvasHost.textContent = "";
      this.removeAttribute("data-has-tiles");
      this._updateMetaBar();
      return;
    }

    if (this._projection === "planar") {
      this._destroyMap();
      this.removeAttribute("data-has-tiles");
      this._drawPlanarSvg();
      this._updateMetaBar();
      return;
    }

    await this._renderGeoShapes();
    this._updateMetaBar();
  }

  async _renderTableMode() {
    const seq = ++this._loadSeq;
    const prefix = cleanPrefix(this.prefix);
    const extraQs = this._extraQueryParams();
    const filterQueryStr = extraQs.toString();
    const qs = new URLSearchParams();
    for (const [k, v] of extraQs.entries()) qs.append(k, v);
    if (this.label) qs.set("label", this.label);
    if (this.point) qs.set("point", this.point);
    const metaUrl = `${prefix}/tables/${encodeURIComponent(this.table)}/tiles/meta${qs.toString() ? `?${qs}` : ""}`;

    let data;
    let points = null;
    try {
      if (this.client) {
        ({ meta: data, points } = await this._clientPoints());
        if (seq !== this._loadSeq) return;
      } else {
        const res = await fetch(metaUrl);
        data = await res.json().catch(() => ({}));
        if (seq !== this._loadSeq) return;
        if (!res.ok) throw new Error(data?.error?.message || (typeof data?.error === "string" ? data.error : "") || `Failed to load map metadata (${res.status})`);
      }
    } catch (err) {
      if (seq !== this._loadSeq) return;
      this._destroyMap();
      this._showMessage(err instanceof Error ? err.message : String(err), "load-error");
      return;
    }

    this._meta = data;
    this.dispatchEvent(new CustomEvent("map-meta", { detail: data, bubbles: true, composed: true }));

    const tileUrl = this._resolvedTileUrl();
    const attr = this._resolvedAttribution();
    if (tileUrl) this.setAttribute("data-has-tiles", "");
    else this.removeAttribute("data-has-tiles");

    const resolvedPoint = data.point_col || this.point || "";
    const mapKey = `table|${prefix}|${this.table}|${resolvedPoint}|${data.tile_version}|${data.label_col}|${filterQueryStr}|${tileUrl || "plain"}`;
    if (this._map && this._mapKey === mapKey) {
      this._updateMetaBar();
      return;
    }

    const ml = await loadMapLibre();
    if (seq !== this._loadSeq) return;

    this._destroyMap();
    if (!ml) {
      this._drawFallbackPoints(data);
      this._updateMetaBar();
      return;
    }

    const b = this._activeGeoBounds();
    const singlePoint = b && b.minLat === b.maxLat && b.minLon === b.maxLon;
    const initCenter = b ? [(b.minLon + b.maxLon) / 2, (b.minLat + b.maxLat) / 2] : [-98.5, 39.8];

    let map;
    try {
      this._canvasHost.textContent = "";
      map = new ml.Map({
        container: this._canvasHost,
        style: buildMapStyle(tileUrl, attr),
        center: initCenter,
        zoom: singlePoint ? 11 : 3,
        attributionControl: Boolean(tileUrl),
      });
    } catch {
      this._drawFallbackPoints(data);
      this._updateMetaBar();
      return;
    }

    this._map = map;
    this._mapKey = mapKey;
    this._fallback = false;
    map.on("error", () => {});

    const origin = typeof window !== "undefined" ? window.location.origin : "";
    const tileQs = new URLSearchParams({ label: data.label_col || "", v: data.tile_version || "" });
    if (resolvedPoint) tileQs.set("point", resolvedPoint);
    for (const [k, v] of extraQs.entries()) tileQs.append(k, v);
    const mvtUrl = `${origin}${prefix}/tables/${encodeURIComponent(this.table)}/tiles/{z}/{x}/{y}.mvt?${tileQs}`;

    map.on("load", () => {
      if (this._map !== map) return;
      if (points) map.addSource("points", { type: "geojson", data: points });
      else map.addSource("points", { type: "vector", tiles: [mvtUrl], minzoom: 0, maxzoom: 18 });
      map.addLayer({
        id: "points-circles",
        type: "circle",
        source: "points",
        ...(points ? {} : { "source-layer": "points" }),
        paint: {
          "circle-color": [
            "case",
            ["==", ["get", "is_bin"], true], "#b45309",
            [">", ["get", "point_count"], 1], "#b45309",
            "#9a3412",
          ],
          "circle-radius": [
            "interpolate", ["linear"], ["get", "point_count"],
            1, 6,
            10, 9,
            100, 13,
            1000, 18,
            10000, 23,
          ],
          "circle-stroke-width": 1.5,
          "circle-stroke-color": "#ffffff",
        },
      });
      map.on("click", "points-circles", (e) => {
        const feat = e.features?.[0];
        if (!feat || !feat.properties) return;
        const p = feat.properties;
        if (p.is_bin === true || p.is_bin === "true") {
          const minLon = Number(p.min_lon), maxLon = Number(p.max_lon);
          const minLat = Number(p.min_lat), maxLat = Number(p.max_lat);
          if (Number.isFinite(minLon) && Number.isFinite(maxLon) && (maxLon > minLon || maxLat > minLat)) {
            map.fitBounds([[minLon, minLat], [maxLon, maxLat]], { padding: 48, maxZoom: 16, duration: 200 });
          } else {
            map.easeTo({ center: [Number(p.lon), Number(p.lat)], zoom: Math.min(16, map.getZoom() + 3), duration: 200 });
          }
          return;
        }
        this.dispatchEvent(
          new CustomEvent("point-select", {
            detail: {
              lat: Number(p.lat),
              lon: Number(p.lon),
              point_count: Number(p.point_count || 1),
              label: String(p.label ?? ""),
            },
            bubbles: true,
            composed: true,
            cancelable: true,
          }),
        );
      });
      map.on("mouseenter", "points-circles", () => { map.getCanvas().style.cursor = "pointer"; });
      map.on("mouseleave", "points-circles", () => { map.getCanvas().style.cursor = ""; });
      if (b && !singlePoint) {
        map.fitBounds([[b.minLon, b.minLat], [b.maxLon, b.maxLat]], { padding: 48, maxZoom: 14, duration: 0 });
      }
    });
    this._updateMetaBar();
  }

  /** With `client` set: exact locations from `client.query` (a `point` struct column, else `lat`/`lon` columns). */
  async _clientPoints() {
    const table = relationRef(this.table);
    const { columns } = await this.client.query(`SELECT * FROM ${table} LIMIT 0`);
    const col = (c) => `"${String(c).replace(/"/g, '""')}"`;
    let lat = 'TRY_CAST("lat" AS DOUBLE)', lon = 'TRY_CAST("lon" AS DOUBLE)';
    if (this.point) {
      lat = `TRY_CAST(struct_extract(${col(this.point)}, 'lat') AS DOUBLE)`;
      lon = `TRY_CAST(struct_extract(${col(this.point)}, 'lon') AS DOUBLE)`;
    } else if (!columns.includes("lat") || !columns.includes("lon")) {
      throw new Error(`table ${this.table} has no lat/lon columns; set point to a Point column`);
    }
    const label = this.label && columns.includes(this.label) ? `min(CAST(${col(this.label)} AS VARCHAR))` : "NULL";
    const { rows } = await this.client.query(
      `SELECT round(${lat}, 6) AS lat, round(${lon}, 6) AS lon, count(*) AS n, ${label} AS label FROM ${table} ` +
        `WHERE ${lat} BETWEEN -90 AND 90 AND ${lon} BETWEEN -180 AND 180 GROUP BY 1, 2 ORDER BY n DESC`,
      null, { limit: 5000 },
    );
    const locs = rows.map(([la, lo, n, lb]) => ({ lat: la, lon: lo, point_count: n, label: lb ?? "" }));
    const lats = locs.map((l) => l.lat), lons = locs.map((l) => l.lon);
    const mapped = locs.reduce((sum, l) => sum + l.point_count, 0);
    const meta = {
      table: this.table, point_col: this.point || null, label_col: this.label || null, key_col: null,
      total_rows: mapped, mapped_rows: mapped, unique_locations: locs.length, top_locations: locs.slice(0, 20),
      bounds: locs.length ? { min_lat: Math.min(...lats), max_lat: Math.max(...lats), min_lon: Math.min(...lons), max_lon: Math.max(...lons) } : null,
      tile_version: `client-${mapped}-${locs.length}`,
    };
    const points = {
      type: "FeatureCollection",
      features: locs.map((l) => ({ type: "Feature", geometry: { type: "Point", coordinates: [l.lon, l.lat] }, properties: { ...l, is_bin: false } })),
    };
    return { meta, points };
  }

  async _renderGeoShapes() {
    const seq = ++this._loadSeq;
    const tileUrl = this._resolvedTileUrl();
    const attr = this._resolvedAttribution();
    if (tileUrl) this.setAttribute("data-has-tiles", "");
    else this.removeAttribute("data-has-tiles");

    const geojson = shapesToGeoJson(this._normalized, this._selected);
    const mapKey = `shapes|${tileUrl || "plain"}`;
    if (this._map && this._mapKey === mapKey) {
      const src = this._map.getSource("shapes");
      if (src && typeof src.setData === "function") src.setData(geojson);
      this.fitBounds();
      return;
    }

    const ml = await loadMapLibre();
    if (seq !== this._loadSeq) return;

    this._destroyMap();
    if (!ml) {
      this._fallback = true;
      this._drawPlanarSvg();
      return;
    }

    const b = this._activeGeoBounds();
    const initCenter = b ? [(b.minLon + b.maxLon) / 2, (b.minLat + b.maxLat) / 2] : [0, 0];

    let map;
    try {
      this._canvasHost.textContent = "";
      map = new ml.Map({
        container: this._canvasHost,
        style: buildMapStyle(tileUrl, attr),
        center: initCenter,
        zoom: 10,
        attributionControl: Boolean(tileUrl),
      });
    } catch {
      this._fallback = true;
      this._drawPlanarSvg();
      return;
    }

    this._map = map;
    this._mapKey = mapKey;
    this._fallback = false;
    map.on("error", () => {});

    map.on("load", () => {
      if (this._map !== map) return;
      map.addSource("shapes", { type: "geojson", data: shapesToGeoJson(this._normalized, this._selected) });
      map.addLayer({
        id: "shapes-fill",
        type: "fill",
        source: "shapes",
        paint: {
          "fill-color": ["case", ["==", ["get", "selected"], true], "#2563eb", "#f59e0b"],
          "fill-opacity": 0.28,
        },
      });
      map.addLayer({
        id: "shapes-outline",
        type: "line",
        source: "shapes",
        paint: {
          "line-color": ["case", ["==", ["get", "selected"], true], "#2563eb", "#f59e0b"],
          "line-width": ["case", ["==", ["get", "selected"], true], 2.5, 2],
        },
      });
      map.on("click", "shapes-fill", (e) => {
        const feat = e.features?.[0];
        if (!feat || !feat.properties) return;
        const found = this._normalized.find((s) => s.key === String(feat.properties.key));
        if (found) this._emitShapeSelect(found);
      });
      map.on("mouseenter", "shapes-fill", () => { map.getCanvas().style.cursor = "pointer"; });
      map.on("mouseleave", "shapes-fill", () => { map.getCanvas().style.cursor = ""; });
      if (b && (b.maxLon > b.minLon || b.maxLat > b.minLat)) {
        map.fitBounds([[b.minLon, b.minLat], [b.maxLon, b.maxLat]], { padding: 40, maxZoom: 14, duration: 0 });
      }
    });
  }

  _drawFallbackPoints(meta) {
    this._fallback = true;
    const locs = Array.isArray(meta?.top_locations) ? meta.top_locations : [];
    const totalUnique = Number(meta?.unique_locations || locs.length);
    this._banner.textContent =
      totalUnique > locs.length
        ? `WebGL unavailable - preview showing ${locs.length.toLocaleString()} of ${totalUnique.toLocaleString()} locations`
        : `WebGL unavailable - preview showing ${locs.length.toLocaleString()} location${locs.length === 1 ? "" : "s"}`;
    this._banner.hidden = false;

    this._canvasHost.textContent = "";
    const canvas = document.createElement("canvas");
    canvas.className = "tm-fallback-canvas";
    const w = Math.max(320, this._canvasHost.clientWidth || 640);
    const h = Math.max(240, this._canvasHost.clientHeight || 420);
    canvas.width = w;
    canvas.height = h;
    this._canvasHost.appendChild(canvas);

    const g = canvas.getContext("2d");
    if (!g) return;
    g.fillStyle = "#f4f1ea";
    g.fillRect(0, 0, w, h);
    g.strokeStyle = "#e4dfd5";
    g.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      g.beginPath(); g.moveTo((w * i) / 6, 0); g.lineTo((w * i) / 6, h); g.stroke();
      g.beginPath(); g.moveTo(0, (h * i) / 6); g.lineTo(w, (h * i) / 6); g.stroke();
    }
    if (!locs.length) return;

    let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity;
    for (const l of locs) {
      if (l.lon < minLon) minLon = l.lon;
      if (l.lon > maxLon) maxLon = l.lon;
      if (l.lat < minLat) minLat = l.lat;
      if (l.lat > maxLat) maxLat = l.lat;
    }
    const pad = 44;
    const spanLon = Math.max(0.01, maxLon - minLon);
    const spanLat = Math.max(0.01, maxLat - minLat);
    const pts = [];
    for (const loc of locs) {
      const x = locs.length === 1 ? w / 2 : pad + ((loc.lon - minLon) / spanLon) * (w - pad * 2);
      const y = locs.length === 1 ? h / 2 : h - pad - ((loc.lat - minLat) / spanLat) * (h - pad * 2);
      const r = Math.min(18, Math.max(5, 5 + Math.log10(Math.max(1, loc.point_count || 1)) * 4));
      g.beginPath();
      g.arc(x, y, r, 0, Math.PI * 2);
      g.fillStyle = (loc.point_count || 1) > 1 ? "rgba(180, 83, 9, 0.85)" : "rgba(154, 52, 18, 0.85)";
      g.fill();
      g.strokeStyle = "#ffffff";
      g.lineWidth = 1.5;
      g.stroke();
      pts.push({ x, y, r, loc });
    }
    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      let best = null, bestDist = 28;
      for (const pt of pts) {
        const d = Math.hypot(pt.x - cx, pt.y - cy);
        if (d <= Math.max(pt.r + 6, bestDist) && d < bestDist) {
          bestDist = d;
          best = pt.loc;
        }
      }
      if (best) {
        this.dispatchEvent(
          new CustomEvent("point-select", {
            detail: { lat: Number(best.lat), lon: Number(best.lon), point_count: Number(best.point_count || 1), label: String(best.label ?? "") },
            bubbles: true,
            composed: true,
            cancelable: true,
          }),
        );
      }
    });
  }

  _drawPlanarSvg() {
    this._canvasHost.textContent = "";
    const w = Math.max(240, this._canvasHost.clientWidth || 420);
    const h = Math.max(180, this._canvasHost.clientHeight || 280);
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", "tm-svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

    const grid = document.createElementNS(SVG_NS, "g");
    grid.setAttribute("class", "tm-grid");
    for (let i = 1; i < 6; i++) {
      const vl = document.createElementNS(SVG_NS, "line");
      vl.setAttribute("x1", String((w * i) / 6)); vl.setAttribute("y1", "0");
      vl.setAttribute("x2", String((w * i) / 6)); vl.setAttribute("y2", String(h));
      grid.appendChild(vl);
      const hl = document.createElementNS(SVG_NS, "line");
      hl.setAttribute("x1", "0"); hl.setAttribute("y1", String((h * i) / 6));
      hl.setAttribute("x2", String(w)); hl.setAttribute("y2", String((h * i) / 6));
      grid.appendChild(hl);
    }
    svg.appendChild(grid);

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const s of this._normalized) {
      if (s.bounds.minX < minX) minX = s.bounds.minX;
      if (s.bounds.maxX > maxX) maxX = s.bounds.maxX;
      if (s.bounds.minY < minY) minY = s.bounds.minY;
      if (s.bounds.maxY > maxY) maxY = s.bounds.maxY;
    }
    const pad = 28;
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const spanX = Math.max(1e-9, maxX - minX);
    const spanY = Math.max(1e-9, maxY - minY);
    const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY) * this._planarZoom;
    const px = (x) => w / 2 + (x - cx) * scale;
    const py = (y) => h / 2 - (y - cy) * scale;

    const paths = [];
    for (const shape of this._normalized) {
      const segs = [];
      for (const poly of shape.polygons) {
        for (const ring of poly) {
          segs.push(ring.map(([x, y], i) => `${i === 0 ? "M" : "L"}${px(x).toFixed(2)},${py(y).toFixed(2)}`).join(" ") + " Z");
        }
      }
      const el = document.createElementNS(SVG_NS, "path");
      el.setAttribute("class", "tm-shape");
      el.setAttribute("d", segs.join(" "));
      el.setAttribute("tabindex", "0");
      el.setAttribute("role", "button");
      el.setAttribute("aria-label", shape.label || shape.key);
      el.dataset.key = shape.key;
      const isSel = this._selected != null && shape.key === this._selected;
      if (isSel) el.setAttribute("data-selected", "");
      el.setAttribute("aria-pressed", isSel ? "true" : "false");
      el.addEventListener("click", () => this._emitShapeSelect(shape));
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          this._emitShapeSelect(shape);
        } else if (e.key === "ArrowRight" || e.key === "ArrowDown") {
          e.preventDefault();
          paths[(shape.index + 1) % paths.length]?.focus();
        } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
          e.preventDefault();
          paths[(shape.index - 1 + paths.length) % paths.length]?.focus();
        }
      });
      svg.appendChild(el);
      paths.push(el);
    }
    this._canvasHost.appendChild(svg);
  }
}

if (typeof customElements !== "undefined" && !customElements.get("laceleaf-map")) {
  customElements.define("laceleaf-map", LaceleafMap);
}
