/**
 * Section 04: 4-part Validation & Honest MCMC Diagnostics.
 */

import {
  COLORS,
  addSvgA11y,
  bindHoverTip,
  escapeHtml,
  fmtPct,
  fmtSignedNum,
  shortName,
  svgEl,
} from "../lib/charts.js";

function buildSyntheticCoverageSvg(perParam) {
  const entries = Object.entries(perParam);
  const rowH = 30;
  const topPad = 26;
  const leftPad = 104;
  const plotW = 280;
  const rightPad = 48;
  const W = leftPad + plotW + rightPad;
  const H = topPad + entries.length * rowH + 26;
  const x = (v) => leftPad + Math.min(1, Math.max(0, v)) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(
    svg,
    "Synthetic ground-truth 90% and 50% credible interval coverage by parameter",
    "Compares empirical coverage against nominal 50% and 90% reference lines.",
  );

  for (const [val, lbl, col] of [
    [0.5, "50% nom.", COLORS.ochre],
    [0.9, "90% nom.", COLORS.pine],
  ]) {
    svg.appendChild(
      svgEl("line", {
        x1: x(val),
        y1: topPad - 8,
        x2: x(val),
        y2: H - 22,
        stroke: col,
        "stroke-width": 1.25,
        "stroke-dasharray": "3,3",
      }),
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: x(val),
          y: H - 6,
          "text-anchor": "middle",
          "font-size": 10,
          class: "mono-svg",
          fill: col,
        },
        lbl,
      ),
    );
  }

  entries.forEach(([param, stats], idx) => {
    const y = topPad + idx * rowH;
    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad - 10,
          y: y + 15,
          "text-anchor": "end",
          "font-size": 11.5,
          class: "mono-svg",
          fill: COLORS.ink,
        },
        param,
      ),
    );

    svg.appendChild(
      svgEl("rect", {
        x: x(0),
        y: y + 5,
        width: x(stats.coverage_90) - x(0),
        height: 14,
        fill: stats.coverage_90 >= 0.8 ? COLORS.accent : COLORS.rust,
        opacity: 0.85,
        rx: 1,
      }),
    );
    svg.appendChild(
      svgEl("line", {
        x1: x(stats.coverage_50),
        y1: y + 3,
        x2: x(stats.coverage_50),
        y2: y + 21,
        stroke: COLORS.ink,
        "stroke-width": 2.2,
      }),
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: x(1) + 6,
          y: y + 15,
          "font-size": 10.5,
          class: "mono-svg",
          fill: COLORS.inkSecondary,
        },
        `${(stats.coverage_90 * 100).toFixed(0)}%`,
      ),
    );
  });

  return svg;
}

function buildPpcObsSvg(rows, unit) {
  const isSat = unit === "sat_points";
  const maxErr = isSat
    ? Math.max(40, ...rows.map((r) => Math.max(Math.abs(r.q05 - r.observed), Math.abs(r.q95 - r.observed))))
    : Math.max(0.02, ...rows.map((r) => Math.max(Math.abs(r.q05 - r.observed), Math.abs(r.q95 - r.observed))));
  const bound = isSat ? Math.ceil(maxErr / 10) * 10 : Math.ceil(maxErr * 100) / 100;

  const sorted = [...rows].sort((a, b) => a.residual - b.residual);
  const rowH = 14;
  const topPad = 24;
  const leftPad = 140;
  const plotW = 470;
  const rightPad = 28;
  const W = leftPad + plotW + rightPad;
  const H = topPad + sorted.length * rowH + 26;
  const x = (r) => leftPad + ((r + bound) / (2 * bound)) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(svg, `Posterior predictive residuals for ${unit}`, "Sorted predicted minus observed 90% intervals centered on zero.");

  svg.appendChild(
    svgEl("line", {
      x1: x(0),
      y1: topPad - 6,
      x2: x(0),
      y2: H - 22,
      stroke: COLORS.ink,
      "stroke-width": 1.25,
      "stroke-dasharray": "3,3",
    }),
  );

  for (const t of [-bound, -bound / 2, 0, bound / 2, bound]) {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: x(t),
          y: H - 6,
          "text-anchor": "middle",
          "font-size": 10.2,
          class: "mono-svg",
          fill: COLORS.inkMuted,
        },
        isSat ? `${t > 0 ? "+" : ""}${Math.round(t)} pts` : `${t > 0 ? "+" : ""}${(t * 100).toFixed(1)} pp`,
      ),
    );
  }

  sorted.forEach((row, idx) => {
    const cy = topPad + idx * rowH + rowH / 2;
    const color = row.covered_90 ? COLORS.pine : COLORS.rust;
    const g = svgEl("g", { style: "cursor:pointer;" });

    if (idx % 2 === 0 || !row.covered_90) {
      g.appendChild(
        svgEl("text", {
          x: leftPad - 8,
          y: cy + 3.2,
          "text-anchor": "end",
          "font-size": 9.8,
          fill: row.covered_90 ? COLORS.inkMuted : COLORS.rust,
          "font-weight": row.covered_90 ? 400 : 600,
        }, `${shortName(row.school)} ${row.cycle.slice(2, 4)}-${row.cycle.slice(5)}`),
      );
    }

    g.appendChild(
      svgEl("line", {
        x1: x(row.q05 - row.observed),
        y1: cy,
        x2: x(row.q95 - row.observed),
        y2: cy,
        stroke: color,
        "stroke-width": 1.5,
        opacity: 0.78,
      }),
    );
    g.appendChild(
      svgEl("circle", {
        cx: x(row.q50 - row.observed),
        cy,
        r: 2.9,
        fill: color,
      }),
    );

    const obsFmt = isSat ? `${Math.round(row.observed)} pts` : fmtPct(row.observed);
    const predFmt = isSat ? `${Math.round(row.q50)} [${Math.round(row.q05)}, ${Math.round(row.q95)}]` : `${fmtPct(row.q50)} [${fmtPct(row.q05)}, ${fmtPct(row.q95)}]`;
    bindHoverTip(g, `${shortName(row.school)} (${row.cycle})`, [
      { text: `Observed: ${obsFmt}`, mono: true },
      { text: `Predicted: ${predFmt}`, mono: true },
      { text: row.covered_90 ? "Inside 90% PPC interval" : "Missed 90% PPC interval" },
    ]);

    svg.appendChild(g);
  });

  return svg;
}

function buildBacktestSvg(rows) {
  const sorted = [...rows].sort((a, b) => a.observed - b.observed);
  const maxVal = Math.max(0.32, ...sorted.map((r) => Math.max(r.q95, r.observed))) * 1.08;
  const rowH = 23;
  const topPad = 24;
  const leftPad = 140;
  const plotW = 470;
  const rightPad = 28;
  const W = leftPad + plotW + rightPad;
  const H = topPad + sorted.length * rowH + 26;
  const x = (p) => leftPad + (p / maxVal) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(svg, "Leave-one-year-out 2025-26 admit-rate forecast vs observed", "Hollow ring marks observed 2025-26 CDS admit rate; blue whisker is 2025-26 prediction trained only on 2023-24 and 2024-25.");

  const step = 0.05;
  for (let t = 0; t <= maxVal + 0.001; t += step) {
    svg.appendChild(
      svgEl("line", { x1: x(t), y1: topPad - 6, x2: x(t), y2: H - 22, stroke: COLORS.ruleSoft, "stroke-width": 0.9 }),
    );
    svg.appendChild(
      svgEl("text", { x: x(t), y: H - 6, "text-anchor": "middle", "font-size": 10.2, class: "mono-svg", fill: COLORS.inkMuted }, `${Math.round(t * 100)}%`),
    );
  }

  sorted.forEach((r, idx) => {
    const cy = topPad + idx * rowH + rowH / 2;
    const isSwitch = Boolean(r.policy_switched);
    const barCol = isSwitch ? COLORS.ochre : COLORS.accent;
    const g = svgEl("g", { style: "cursor:pointer;" });

    g.appendChild(
      svgEl("text", {
        x: leftPad - 10,
        y: cy + 4,
        "text-anchor": "end",
        "font-size": 11.2,
        "font-weight": isSwitch ? 600 : 400,
        fill: isSwitch ? COLORS.ochre : COLORS.ink,
      }, isSwitch ? `${shortName(r.school)} (switch)` : shortName(r.school)),
    );

    g.appendChild(svgEl("line", { x1: x(r.q05), y1: cy, x2: x(r.q95), y2: cy, stroke: barCol, "stroke-width": 1.6 }));
    g.appendChild(svgEl("line", { x1: x(r.q25), y1: cy, x2: Math.max(x(r.q25) + 1.5, x(r.q75)), y2: cy, stroke: barCol, "stroke-width": 5, "stroke-linecap": "round" }));
    g.appendChild(svgEl("circle", { cx: x(r.q50), cy, r: 3.1, fill: barCol }));
    g.appendChild(svgEl("circle", { cx: x(r.observed), cy, r: 4.5, fill: "none", stroke: COLORS.ink, "stroke-width": 1.9 }));

    bindHoverTip(g, `${shortName(r.school)} · 2025-26 holdout`, [
      { text: `Observed CDS: ${fmtPct(r.observed)}`, mono: true },
      { text: `Forecast: ${fmtPct(r.q50)} [${fmtPct(r.q05)}, ${fmtPct(r.q95)}]`, mono: true },
      { text: isSwitch ? `Policy switched: ${r.train_last_policy} -> ${r.holdout_policy}` : `Stable policy: ${r.holdout_policy}` },
    ]);
    svg.appendChild(g);
  });

  return svg;
}

function buildUcCalibrationSvg(rows, rigorBoost) {
  const campuses = ["uc-berkeley", "ucla", "uc-san-diego"];
  const bands = ["0.00-2.99", "3.00-3.29", "3.30-3.69", "3.70-3.99", "4.00-4.40"];
  const filtered = rows.filter((r) => Math.abs(r.rigor_boost - rigorBoost) < 1e-6);

  const panelW = 212;
  const gap = 22;
  const leftPad = 46;
  const topPad = 30;
  const plotH = 190;
  const bottomPad = 42;
  const W = leftPad + campuses.length * panelW + (campuses.length - 1) * gap + 14;
  const H = topPad + plotH + bottomPad;
  const maxY = 0.55;
  const y = (p) => topPad + plotH - (Math.min(maxY, p) / maxY) * plotH;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(
    svg,
    `Official UCOP marginal residency='all' weighted-capped GPA band calibration at +${rigorBoost.toFixed(2)} rigor boost`,
    "Three-campus comparison of official UCOP marginal admit rates vs predicted residency-weighted marginal intervals across GPA bands.",
  );

  for (let t = 0; t <= 0.5 + 0.001; t += 0.1) {
    svg.appendChild(svgEl("line", { x1: leftPad, y1: y(t), x2: W - 14, y2: y(t), stroke: COLORS.ruleSoft, "stroke-width": 0.9 }));
    svg.appendChild(svgEl("text", { x: leftPad - 6, y: y(t) + 3.5, "text-anchor": "end", "font-size": 10, class: "mono-svg", fill: COLORS.inkMuted }, `${Math.round(t * 100)}%`));
  }

  campuses.forEach((slug, cIdx) => {
    const px = leftPad + cIdx * (panelW + gap);
    svg.appendChild(
      svgEl("text", { x: px + panelW / 2, y: 18, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: COLORS.ink }, shortName(slug)),
    );
    svg.appendChild(svgEl("rect", { x: px, y: topPad, width: panelW, height: plotH, fill: "none", stroke: COLORS.rule, "stroke-width": 1 }));

    const bw = panelW / bands.length;
    bands.forEach((band, bIdx) => {
      const bx = px + bIdx * bw + bw / 2;
      svg.appendChild(
        svgEl("text", {
          x: bx,
          y: topPad + plotH + 16,
          "text-anchor": "middle",
          "font-size": 9.2,
          class: "mono-svg",
          fill: COLORS.inkMuted,
        }, band.replace("0.00-", "<").replace("-4.40", "+")),
      );

      const CYCLE_ORDER = ["2023-24", "2024-25", "2025-26"];
      const bandRows = filtered.filter((r) => r.campus_slug === slug && r.gpa_band === band);
      bandRows.forEach((r, cyIdx) => {
        const slot = CYCLE_ORDER.indexOf(r.cycle_year);
        const ox = bx + ((slot >= 0 ? slot : cyIdx) - 1) * 9.5;
        const missed = !r.covered_90;
        const col = missed ? COLORS.rust : COLORS.accent;
        const g = svgEl("g", { style: "cursor:pointer;" });
        g.appendChild(svgEl("line", { x1: ox, y1: y(r.q05), x2: ox, y2: y(r.q95), stroke: col, "stroke-width": 1.6, opacity: 0.8 }));
        g.appendChild(svgEl("circle", { cx: ox, cy: y(r.q50), r: 2.5, fill: col }));
        g.appendChild(svgEl("circle", { cx: ox, cy: y(r.observed), r: 3.3, fill: "none", stroke: COLORS.ink, "stroke-width": 1.6 }));

        bindHoverTip(g, `${shortName(slug)} · ${r.cycle_year} · ${band}`, [
          { text: `UCOP observed: ${fmtPct(r.observed)} (${r.applicants.toLocaleString()} apps)`, mono: true },
          { text: `Pred (+${rigorBoost.toFixed(2)}): ${fmtPct(r.q50)} [${fmtPct(r.q05)}, ${fmtPct(r.q95)}]`, mono: true },
          { text: `Residual: ${fmtSignedNum(r.residual, 3)} ${missed ? "(missed 90% CI)" : "(covered)"}` },
        ]);
        svg.appendChild(g);
      });
    });
  });

  return svg;
}

export function mountValidation({ root, data }) {
  const { validation } = data;
  const syn = validation.synthetic;
  const ppc = validation.ppc;
  const bt = validation.backtest;
  const uc = validation.uc_validation;
  const diag = validation.baseline_diagnostics;

  let activePpcMetric = "overall_admit_rate";
  let activeRigor = "0.40";

  const ppcMetricMeta = [
    { key: "overall_admit_rate", label: "Overall admit rate (n=45)" },
    { key: "sat_p50", label: "SAT median (n=23)" },
    { key: "pct_submitting", label: "% submitting (n=22)" },
  ];

  root.innerHTML = `
    <div class="val-block">
      <p class="val-kicker">Validation 01 · Synthetic recovery</p>
      <h3>Ground-truth parameter recovery (Bayes-rule check)</h3>
      <p class="prose">
        Before trusting real-data intervals, we fit the model to a synthetic 15-school dataset
        where true parameters are known (<span class="num">${syn.metadata.n_applicants_per_school.toLocaleString()}</span>
        applicants per school, <code>n_quad = ${syn.metadata.config.n_quad}</code>). Fixing the
        <code>pct_submitting_obs</code> Bayes-rule bug cut <code>delta_miss</code> bias from
        <span class="num">-0.339</span> to <span class="num">-0.112</span> and divergences from
        <span class="num">43</span> to <span class="num">2</span>. Overall recovery covers
        <span class="num">${(syn.metrics.overall.coverage_90 * 100).toFixed(1)}%</span> at 90% CI
        (<span class="num">${syn.metrics.overall.n_params}</span> core tracked params;
        <span class="num">${(syn.all_canonical_metrics_active_only.overall.coverage_90 * 100).toFixed(1)}%</span> across
        <span class="num">${syn.all_canonical_metrics_active_only.overall.n_params}</span> active canonical slices;
        <span class="num">${syn.diagnostics.n_divergences}</span> divergences,
        <code>max_rhat = ${syn.diagnostics.max_rhat.toFixed(3)}</code>), while revealing an unmasked
        compensating slope tilt (<code>beta_gpa +0.229</code>, <code>beta_test -0.238</code>).
      </p>
      <div class="val-split">
        <div class="figure-stage" style="margin-top:0;">
          <div class="figure-header">
            <h4 class="figure-title" style="margin:0;font-family:var(--font-serif);">90% coverage bar vs. 50% mark</h4>
          </div>
          <div class="svg-scroll" id="val-syn-chart"></div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Param</th><th class="num">n</th><th class="num">Bias</th><th class="num">MAE</th><th class="num">Cov90</th></tr>
            </thead>
            <tbody id="val-syn-body"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="val-block">
      <p class="val-kicker">Validation 02 · CDS posterior predictive checks</p>
      <h3>Observed vs. predicted residuals (worst misses disclosed)</h3>
      <div class="btn-pill-group" id="val-ppc-tabs" role="group" aria-label="PPC observation metric"></div>
      <div class="figure-stage">
        <div class="figure-header">
          <div>
            <h4 class="figure-title" id="val-ppc-title" style="margin:0;font-family:var(--font-serif);"></h4>
            <p class="figure-subtitle">Green = observed inside 90% posterior predictive interval; rust = missed.</p>
          </div>
        </div>
        <div class="svg-scroll" id="val-ppc-chart"></div>
        <p class="figure-note">
          <strong>Disclosed PPC gaps:</strong> Aggregate admit rates match closely
          (<code>MAE = ${ppc.metrics.overall_admit_rate.mae.toFixed(4)}</code>, <code>cov90 = ${(ppc.metrics.overall_admit_rate.coverage_90 * 100).toFixed(1)}%</code>),
          but upper-tail <code>sat_p75</code> exhibits a ceiling bias of
          <span class="num">+${ppc.metrics.sat_p75.bias.toFixed(1)}</span> pts (<code>cov90 = ${(ppc.metrics.sat_p75.coverage_90 * 100).toFixed(1)}%</code>),
          and <code>c11_gpa_bands</code> achieves only <code>cov90 = ${(ppc.metrics.c11_gpa_bands.coverage_90 * 100).toFixed(1)}%</code>
          (because auxiliary nuisance variables are fixed at prior means in exported <code>.npz</code> draws and
          <code>h_gpa = ${ppc.metadata.h_gpa}</code> smooths the 4.0 pile-up).
        </p>
      </div>
      <div class="table-wrap" style="margin-top:0.9rem;">
        <table class="data-table">
          <thead>
            <tr><th>Worst residual metric</th><th>School (cycle)</th><th class="num">Observed</th><th class="num">Pred q50</th><th class="num">Residual</th><th>Cov90</th></tr>
          </thead>
          <tbody id="val-ppc-worst"></tbody>
        </table>
      </div>
    </div>

    <div class="val-block">
      <p class="val-kicker">Validation 03 · Temporal backtest</p>
      <h3>Leave-one-year-out 2025-26 forecast (trained on 2023-24 &amp; 2024-25)</h3>
      <dl class="val-metrics-strip">
        <div><dt>All 15 schools MAE</dt><dd>${bt.metrics.admit_rate.all_schools.mae.toFixed(4)}</dd></div>
        <div><dt>Stable policy (n=12) MAE</dt><dd>${bt.metrics.admit_rate.stable_policy_schools.mae.toFixed(4)}</dd></div>
        <div><dt>Policy switchers (n=3) MAE</dt><dd>${bt.metrics.admit_rate.policy_switching_schools.mae.toFixed(4)}</dd></div>
        <div><dt>Admit-rate cov90</dt><dd>${(bt.metrics.admit_rate.all_schools.coverage_90 * 100).toFixed(1)}%</dd></div>
      </dl>
      <div class="figure-stage">
        <div class="figure-header">
          <div>
            <h4 class="figure-title" style="margin:0;font-family:var(--font-serif);">2025-26 holdout forecast intervals vs. observed CDS admit rate</h4>
            <p class="figure-subtitle">Ochre marks policy switchers (${bt.policy_switching_school_slugs.map((s) => shortName(s)).join(", ")}). Hollow ink ring is observed 2025-26 admit rate.</p>
          </div>
        </div>
        <div class="svg-scroll" id="val-bt-chart"></div>
        <p class="figure-note">
          Training diagnostics (<code>T = 2</code>): <code>max_rhat = ${bt.train_diagnostics.max_rhat.toFixed(3)}</code>,
          <code>min_ess_bulk = ${bt.train_diagnostics.min_ess_bulk.toFixed(1)}</code>,
          <code>${bt.train_diagnostics.n_divergences}</code> divergences. Holdout <code>sat_p75</code> repeats
          the upper-tail ceiling bias (<span class="num">+${bt.metrics.sat_quartiles.sat_p75.bias.toFixed(1)}</span> pts,
          <code>cov90 = ${(bt.metrics.sat_quartiles.sat_p75.coverage_90 * 100).toFixed(1)}%</code>).
        </p>
      </div>
    </div>

    <div class="val-block">
      <p class="val-kicker">Validation 04 · External UCOP calibration</p>
      <h3>Official UCOP marginal GPA-band check (<code>residency="all"</code>, not 2D)</h3>
      <p class="prose">
        Public University of California Froshdashboard exports publish <strong>marginal
        <code>residency="all"</code> weighted-capped UC GPA-band counts</strong> (excluding
        <code>Unknown - Missing</code> GPA rows), <strong>not 2D residency &times; GPA cross-tabs</strong>.
        Predictions below compute residency-weighted marginal probabilities using each campus's CDS
        applicant residency shares and a <code>4.30</code> UC GPA cap bridge.
      </p>
      <div class="btn-pill-group" id="val-uc-rigor-btns" role="group" aria-label="UC rigor boost"></div>
      <dl class="val-metrics-strip" id="val-uc-metrics"></dl>
      <div class="figure-stage">
        <div class="figure-header">
          <div>
            <h4 class="figure-title" style="margin:0;font-family:var(--font-serif);">UCOP marginal admit rates vs. model intervals (2023-24 to 2025-26)</h4>
            <p class="figure-subtitle">Three points per GPA band correspond to 2023-24, 2024-25, and 2025-26. Hollow ring = UCOP observed; rust = missed 90% CI.</p>
          </div>
        </div>
        <div class="svg-scroll" id="val-uc-chart"></div>
        <p class="figure-note">
          <strong>Key miss:</strong> <code>uc-san-diego</code> in the <code>4.00-4.40</code> band is
          underpredicted by <span class="num">-0.169</span> to <span class="num">-0.191</span> across
          all three cycles at <code>+0.40</code> rigor boost. In addition, UCOP totals sit below CDS
          by <span class="num">4.7%–6.3%</span> on applicants and <span class="num">3.0%–8.4%</span> on admits
          across the 8 complete campus-cycles (and <span class="num">-12.0%</span> applicants /
          <span class="num">-5.8%</span> admits on <code>uc-san-diego 2023-24</code>) due to excluded
          missing-GPA rows and reporting cuts.
        </p>
      </div>
    </div>

    <div class="val-block">
      <p class="val-kicker">MCMC diagnostics disclosure</p>
      <h3>Baseline convergence warning &amp; chain coupling</h3>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Metric</th><th class="num">Value</th><th>Honest context</th></tr>
          </thead>
          <tbody>
            <tr><td><code>max_rhat</code></td><td class="num">${diag.max_rhat.toFixed(3)}</td><td>Worst variable: <code>${escapeHtml(diag.worst_rhat_var)}</code>. Baseline shows <code>beta_gpa</code> <code>R-hat &gt; 1.05</code> on <strong>12/15</strong> schools (<code>1.055–1.227</code>, ESS <code>7.7–44.5</code>, incl. <code>beta_gpa[uc-berkeley]=1.227</code>, <code>beta_gpa[uva]=1.096</code>, <code>beta_gpa[uc-san-diego]=1.085</code>), plus <code>mu_gpa[uc-berkeley]=1.233</code>, <code>rho_intl[uc-berkeley]=1.098</code>, and <code>mu_gpa[uc-san-diego]=1.067</code>.</td></tr>
            <tr><td><code>min_ess_bulk</code></td><td class="num">${diag.min_ess_bulk.toFixed(1)}</td><td>Worst variable: <code>${escapeHtml(diag.worst_ess_var)}</code> (2 chains, 700 draws, 800 tune, <code>target_accept=0.95</code>).</td></tr>
            <tr><td><code>n_divergences</code></td><td class="num">${diag.n_divergences}</td><td>Baseline logs ${diag.n_divergences} divergences across 1,400 post-warmup draws.</td></tr>
            <tr><td><code>OAT suite (9 configs)</code></td><td class="num">1.299</td><td>Worst sensitivity-sweep diagnostics: <code>kappa1_low</code> (<code>max_rhat=1.299</code>, ESS <code>5.4</code>), <code>tau_miss_high</code> (<code>max_rhat=1.283</code>, ESS <code>5.7</code>), <code>yield_disp_low</code> (<code>max_rhat=1.185</code>, ESS <code>10.3</code>), and <code>kappa1_high</code> (<code>63</code> divergences).</td></tr>
            <tr><td><code>min_bfmi</code></td><td class="num">${diag.min_bfmi.toFixed(3)}</td><td>Above 0.30 energy threshold; runtime ${(diag.elapsed_seconds / 60).toFixed(1)} min.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  `;

  // Populate synthetic table + chart
  root.querySelector("#val-syn-chart").appendChild(buildSyntheticCoverageSvg(syn.metrics.per_parameter));
  const synBody = root.querySelector("#val-syn-body");
  for (const [param, st] of Object.entries(syn.metrics.per_parameter)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><code>${escapeHtml(param)}</code></td>
      <td class="num">${st.n_params}</td>
      <td class="num">${fmtSignedNum(st.bias, 3)}</td>
      <td class="num">${st.mae.toFixed(3)}</td>
      <td class="num" style="color:${st.coverage_90 >= 0.8 ? "var(--pine)" : "var(--rust)"};font-weight:600;">${(st.coverage_90 * 100).toFixed(1)}%</td>
    `;
    synBody.appendChild(tr);
  }

  // Populate worst residuals ledger (mix of worst c11/rates + top 3 sat_p75)
  const worstBody = root.querySelector("#val-ppc-worst");
  const worstRows = [...ppc.worst_residuals.slice(0, 5), ...ppc.worst_sat_residuals.slice(0, 3)];
  for (const r of worstRows) {
    const isSat = r.metric.startsWith("sat_");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><code>${escapeHtml(r.metric)}</code></td>
      <td>${escapeHtml(shortName(r.school))} (${escapeHtml(r.cycle)})</td>
      <td class="num">${isSat ? Math.round(r.observed) : fmtPct(r.observed)}</td>
      <td class="num">${isSat ? Math.round(r.q50) : fmtPct(r.q50)}</td>
      <td class="num" style="color:var(--rust);">${isSat ? `${r.residual > 0 ? "+" : ""}${r.residual.toFixed(1)} pts` : fmtSignedNum(r.residual, 3)}</td>
      <td><span class="tag-inline ${r.covered_90 ? "tag-ok" : "tag-alert"}">${r.covered_90 ? "Yes" : "Miss"}</span></td>
    `;
    worstBody.appendChild(tr);
  }

  // PPC tabs
  const ppcTabs = root.querySelector("#val-ppc-tabs");
  const ppcTitle = root.querySelector("#val-ppc-title");
  const ppcMount = root.querySelector("#val-ppc-chart");

  function renderPpc() {
    ppcTabs.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-key") === activePpcMetric));
    });
    const m = ppc.metrics[activePpcMetric];
    const rows = ppc.observations[activePpcMetric];
    const unit = m.units;
    ppcTitle.textContent = `${activePpcMetric} · MAE ${unit === "sat_points" ? `${m.mae.toFixed(1)} pts` : m.mae.toFixed(4)} · Cov90 ${(m.coverage_90 * 100).toFixed(1)}%`;
    ppcMount.innerHTML = "";
    ppcMount.appendChild(buildPpcObsSvg(rows, unit));
  }

  for (const item of ppcMetricMeta) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.setAttribute("data-key", item.key);
    btn.textContent = item.label;
    btn.addEventListener("click", () => {
      activePpcMetric = item.key;
      renderPpc();
    });
    ppcTabs.appendChild(btn);
  }
  renderPpc();

  // Backtest chart
  root.querySelector("#val-bt-chart").appendChild(buildBacktestSvg(bt.per_school_admit_rate));

  // UC validation rigor switcher
  const ucBtns = root.querySelector("#val-uc-rigor-btns");
  const ucMetrics = root.querySelector("#val-uc-metrics");
  const ucMount = root.querySelector("#val-uc-chart");

  function renderUc() {
    ucBtns.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-rigor") === activeRigor));
    });
    const s = uc.summary_by_rigor_boost[activeRigor];
    ucMetrics.innerHTML = `
      <div><dt>Unweighted MAE</dt><dd>${s.mae.toFixed(4)}</dd></div>
      <div><dt>Cov90 (n=${s.n_obs})</dt><dd>${(s.coverage_90 * 100).toFixed(1)}%</dd></div>
      <div><dt>App-weighted MAE</dt><dd>${s.applicant_weighted_mae.toFixed(4)}</dd></div>
      <div><dt>App-weighted Cov90</dt><dd>${(s.applicant_weighted_coverage_90 * 100).toFixed(1)}%</dd></div>
    `;
    ucMount.innerHTML = "";
    ucMount.appendChild(buildUcCalibrationSvg(uc.rows, Number(activeRigor)));
  }

  for (const key of ["0.20", "0.30", "0.40"]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.setAttribute("data-rigor", key);
    btn.textContent = `+${key} rigor boost${key === "0.40" ? " (lowest MAE)" : ""}`;
    btn.addEventListener("click", () => {
      activeRigor = key;
      renderUc();
    });
    ucBtns.appendChild(btn);
  }
  renderUc();
}
