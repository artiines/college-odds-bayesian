/**
 * Section 05: Auditable Provenance Table & Roadmap from 15 to 50 schools.
 */

import {
  escapeHtml,
  fmtGpaBasis,
  fmtPct,
  fmtPolicy,
  fmtSourceType,
} from "../lib/charts.js";

function sourceTagClass(src) {
  if (src === "official_cds_search_excerpt") return "tag-alert";
  if (src === "official_cds_portal_summary" || src === "official_admissions_profile_html") return "tag-warn";
  return "tag-ok";
}

function eaStatusLabel(status) {
  if (status === "reported") return "Reported";
  if (status === "pooled_unreported") return "Pooled / unreported";
  return "Not offered";
}

export function mountSources({ root, data }) {
  const { schools } = data;

  root.innerHTML = `
    <div class="prose">
      <p>
        Every institution row links directly to the verified source URL recorded for its latest
        audited cycle. Five institutional portals returned HTTP <code>403</code> or <code>202</code>
        during automated retrieval, so their records are explicitly tagged as
        <code>Search excerpt (HTTP 403/202)</code> rather than disguised as direct PDF parses.
      </p>
    </div>

    <div class="table-wrap" style="margin-top:1.1rem;">
      <table class="data-table">
        <thead>
          <tr>
            <th>Institution</th>
            <th>Control / State</th>
            <th>Latest cycle</th>
            <th>Policy &rarr; 2026-27</th>
            <th>GPA basis</th>
            <th>EA reporting</th>
            <th class="num">CDS admit rate</th>
            <th>Source tier &amp; link</th>
          </tr>
        </thead>
        <tbody id="sources-tbody"></tbody>
      </table>
    </div>

    <div class="roadmap-row" aria-label="Roadmap from 15 pilot schools to 50">
      <div class="roadmap-item">
        <p class="roadmap-step-num">Step 01 · YAML registry</p>
        <h3>Append 35 institutions</h3>
        <p>Add 35 rows to <code>data/raw/cds/schools_registry.csv</code> and matching CDS YAML files under <code>data/raw/cds/schools/</code>, leaving unknown <code>gpa_basis</code> masked and tagging every <code>source_type</code> honestly.</p>
      </div>
      <div class="roadmap-item">
        <p class="roadmap-step-num">Step 02 · Rebuild context</p>
        <h3>Refresh Scorecard match</h3>
        <p>Run <code>scripts/fetch_scorecard.py --from-local-all</code> and <code>scripts/build_dataset.py</code> to regenerate processed Parquet tables and <code>data_audit.json</code>.</p>
      </div>
      <div class="roadmap-item">
        <p class="roadmap-step-num">Step 03 · Refit &amp; verify</p>
        <h3>Tighter test-blind pooling</h3>
        <p>Refit with <code>scripts/fit_model.py</code> (scaling to 4 chains and <code>tune &ge; 1500</code> with a tighter test-blind <code>mu_gpa</code>/<code>beta_gpa</code> reparameterization), then re-run <code>scripts/run_validation.py</code> and web parity tests.</p>
      </div>
    </div>
  `;

  const tbody = root.querySelector("#sources-tbody");
  for (const s of schools) {
    const cy = s.latest_verified_cycle;
    const c = s.cycles[cy];
    const polNow = fmtPolicy(c.test_policy).replace("Test-", "");
    const polNext = fmtPolicy(s.announced_2026_27_test_policy || c.test_policy).replace("Test-", "");
    const urlSafe = c.source_url && /^https?:\/\//i.test(c.source_url) ? c.source_url : null;

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${escapeHtml(s.name)}</strong></td>
      <td>${escapeHtml(s.control)} · ${escapeHtml(s.state)}</td>
      <td class="num">${escapeHtml(cy)}</td>
      <td>${escapeHtml(polNow)}${polNow !== polNext ? ` &rarr; <strong>${escapeHtml(polNext)}</strong>` : " (same)"}</td>
      <td>${escapeHtml(fmtGpaBasis(c.gpa_basis))}</td>
      <td>${escapeHtml(eaStatusLabel(c.ea_reporting_status))}</td>
      <td class="num">${fmtPct(c.admit_rate)}</td>
      <td>
        <span class="tag-inline ${sourceTagClass(c.source_type)}">${escapeHtml(fmtSourceType(c.source_type))}</span>
        ${urlSafe ? `<br /><a href="${escapeHtml(urlSafe)}" target="_blank" rel="noopener noreferrer">Open source</a>` : ""}
      </td>
    `;
    tbody.appendChild(tr);
  }
}
