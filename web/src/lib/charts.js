/**
 * Shared SVG helpers, formatting utilities, school labels, and viewport-safe tooltip.
 */

export const SVG_NS = "http://www.w3.org/2000/svg";

export const COLORS = {
  bg: "#f6f3ec",
  bgInset: "#ede8de",
  surface: "#fcfaf6",
  ink: "#181a1f",
  inkSecondary: "#3b3f47",
  inkMuted: "#565a63",
  rule: "#cfc7b8",
  ruleSoft: "#e2dccf",
  accent: "#1d4e78",
  rust: "#9a3726",
  ochre: "#82530a",
  pine: "#215740",
};

export const SHORT_NAMES = {
  mit: "MIT",
  dartmouth: "Dartmouth",
  brown: "Brown",
  georgetown: "Georgetown",
  stanford: "Stanford",
  columbia: "Columbia",
  cornell: "Cornell",
  nyu: "NYU",
  "uc-berkeley": "UC Berkeley",
  ucla: "UCLA",
  "uc-san-diego": "UC San Diego",
  umich: "Michigan",
  uva: "Virginia (UVA)",
  "georgia-tech": "Georgia Tech",
  williams: "Williams",
};

export const US_STATES = [
  "AL","AK","AZ","AR","CA","CO","CT","DE","DC","FL","GA","HI","ID","IL","IN","IA",
  "KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM",
  "NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT","VA","WA",
  "WV","WI","WY",
];

export function shortName(slug, fallback) {
  return SHORT_NAMES[slug] || fallback || slug;
}

export function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) {
      el.setAttribute(k, String(v));
    }
  }
  if (text !== null && text !== undefined) {
    el.textContent = String(text);
  }
  return el;
}

export function addSvgA11y(svg, title, desc) {
  svg.setAttribute("role", "img");
  svg.appendChild(svgEl("title", {}, title));
  if (desc) svg.appendChild(svgEl("desc", {}, desc));
}

export function fmtPct(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "n/a";
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtSignedPct(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "n/a";
  const pct = value * 100;
  const sign = pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(digits)} pp`;
}

export function fmtSignedNum(value, digits = 3) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "n/a";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(digits)}`;
}

export function fmtPolicy(policy) {
  const p = String(policy || "").toLowerCase();
  if (p === "required") return "Test-required";
  if (p === "optional") return "Test-optional";
  if (p === "flexible") return "Test-flexible";
  if (p === "blind") return "Test-blind";
  return policy || "Unknown";
}

export function fmtPolicyShort(policy) {
  const p = String(policy || "").toLowerCase();
  if (p === "required") return "Req";
  if (p === "optional") return "Opt";
  if (p === "flexible") return "Flex";
  if (p === "blind") return "Blind";
  return "?";
}

export function fmtResidency(res) {
  if (res === "in_state") return "In-state";
  if (res === "out_of_state") return "Out-of-state";
  if (res === "international") return "Intl";
  return "Private";
}

export function fmtSourceType(src) {
  const map = {
    official_cds_pdf: "Official CDS PDF",
    official_cds_xlsx: "Official CDS XLSX",
    official_cds_html: "Official CDS HTML",
    official_cds_portal_summary: "CDS Tableau summary",
    official_admissions_profile_html: "Admissions profile HTML",
    official_cds_search_excerpt: "Search excerpt (HTTP 403/202)",
  };
  return map[src] || src || "Unknown";
}

export function fmtGpaBasis(basis) {
  const map = {
    "unweighted_4.0": "Unweighted 4.0",
    "truncated_4.0": "Truncated 4.0",
    weighted_recalculated: "Weighted / recalc.",
    unknown: "Unknown (masked)",
  };
  return map[basis] || basis || "Unknown";
}

export function categoryColor(row) {
  if (row.p_safety >= row.p_reach && row.p_safety >= row.p_target) return COLORS.pine;
  if (row.p_target >= row.p_reach) return COLORS.ochre;
  return COLORS.rust;
}

export function modalCategoryLabel(row) {
  if (row.p_safety >= row.p_reach && row.p_safety >= row.p_target) return "Safety";
  if (row.p_target >= row.p_reach) return "Target";
  return "Reach";
}

export function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

let tooltipEl = null;

function ensureTooltip() {
  if (!tooltipEl) {
    tooltipEl = document.getElementById("chart-tooltip");
  }
  return tooltipEl;
}

export function showTooltip(event, title, lines = []) {
  const el = ensureTooltip();
  if (!el) return;
  el.innerHTML = "";
  const strong = document.createElement("strong");
  strong.textContent = title;
  el.appendChild(strong);
  for (const line of lines) {
    const div = document.createElement("div");
    if (line.mono) div.className = "tip-mono";
    div.textContent = typeof line === "string" ? line : line.text;
    el.appendChild(div);
  }
  el.hidden = false;

  const pad = 12;
  const x = event.clientX !== undefined ? event.clientX : (event.target.getBoundingClientRect().left + 12);
  const y = event.clientY !== undefined ? event.clientY : (event.target.getBoundingClientRect().top);
  const rect = el.getBoundingClientRect();
  let left = x + pad;
  let top = y + pad;
  if (left + rect.width > window.innerWidth - 8) {
    left = Math.max(8, x - rect.width - pad);
  }
  if (top + rect.height > window.innerHeight - 8) {
    top = Math.max(8, y - rect.height - pad);
  }
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
}

export function hideTooltip() {
  const el = ensureTooltip();
  if (el) el.hidden = true;
}

export function bindHoverTip(node, title, lines) {
  node.setAttribute("tabindex", node.getAttribute("tabindex") || "0");
  node.addEventListener("pointerenter", (e) => showTooltip(e, title, lines));
  node.addEventListener("pointermove", (e) => showTooltip(e, title, lines));
  node.addEventListener("pointerleave", hideTooltip);
  node.addEventListener("focus", (e) => showTooltip(e, title, lines));
  node.addEventListener("blur", hideTooltip);
}
