import { LaceleafPageViewer, boxStyle, showTarget } from "./laceleaf-page-viewer.js";
import { LaceleafPlayer, fmtSpan, fmtTime } from "./laceleaf-player.js";

function cleanPrefix(prefix = "/laceleaf") {
  const stripped = String(prefix ?? "/laceleaf").trim().replace(/^\/+|\/+$/g, "");
  return stripped ? `/${stripped}` : "";
}

export function pageImageUrl(surface, { prefix = "/laceleaf", dpi = 150 } = {}) {
  if (!surface || typeof surface !== "object" || !surface.unit_ref) {
    return null;
  }
  const params = new URLSearchParams();
  if (surface.page !== null && surface.page !== undefined) {
    params.set("page", String(surface.page));
  }
  params.set("dpi", String(dpi));
  return `${cleanPrefix(prefix)}/page/${encodeURIComponent(String(surface.unit_ref))}?${params.toString()}`;
}

export function fileUrl(unitRef, { prefix = "/laceleaf" } = {}) {
  if (!unitRef) {
    return null;
  }
  return `${cleanPrefix(prefix)}/file/${encodeURIComponent(String(unitRef))}`;
}

export function peaksUrl(unitRef, { prefix = "/laceleaf" } = {}) {
  if (!unitRef) {
    return null;
  }
  return `${cleanPrefix(prefix)}/peaks/${encodeURIComponent(String(unitRef))}`;
}

export function citationUrl(ref, { prefix = "/laceleaf", chain = false, highlights = true } = {}) {
  if (!ref) {
    return null;
  }
  const parts = [`ref=${encodeURIComponent(String(ref))}`];
  if (chain) {
    parts.push("chain=1");
  }
  if (!highlights) {
    parts.push("highlights=0");
  }
  return `${cleanPrefix(prefix)}/citation?${parts.join("&")}`;
}

export function cropUrl(ref, { prefix = "/laceleaf", pad = 0.35, dpi = 150 } = {}) {
  if (!ref) {
    return null;
  }
  const parts = [`ref=${encodeURIComponent(String(ref))}`];
  if (pad !== 0.35) {
    parts.push(`pad=${encodeURIComponent(String(pad))}`);
  }
  if (dpi !== 150) {
    parts.push(`dpi=${encodeURIComponent(String(dpi))}`);
  }
  return `${cleanPrefix(prefix)}/crop?${parts.join("&")}`;
}

export {
  LaceleafPageViewer,
  LaceleafPlayer,
  boxStyle,
  fmtSpan,
  fmtTime,
  showTarget,
};

export { LaceleafTranscript, formatTime, segmentAt } from "./laceleaf-transcript.js";
export { LaceleafTextView, chunkBounds, segmentRanges } from "./laceleaf-text-view.js";
export { codePointLength, jsToPy, pyToJs, spanToJs } from "./laceleaf-offsets.js";
export { LaceleafGallery } from "./laceleaf-gallery.js";
export { bind, formatCellValue, isPoint, isTextEntry, setDataAttrs, show, truthy } from "./laceleaf-bind.js";
export { LaceleafTable } from "./laceleaf-table.js";
export { LaceleafFilter } from "./laceleaf-filter.js";
export { LaceleafEntry, completeFrom } from "./laceleaf-entry.js";
export { LaceleafCitation, citationWhere, quoteInText } from "./laceleaf-citation.js";
export { LaceleafInspector, isEdited, valueText } from "./laceleaf-inspector.js";
export { LaceleafMap, normalizeShape, checkCrsCompatibility, chooseProjection } from "./laceleaf-map.js";
export { connect, relationRef } from "./laceleaf-client.js";
export {
  PATCH_FORMAT,
  REVIEW_VERDICTS,
  collapseLatestReviews,
  comparePatches,
  createDraftStore,
  decodePatchUrl,
  encodePatchUrl,
  normalizePatch,
  readPatchFromFile,
} from "./laceleaf-patch.js";
