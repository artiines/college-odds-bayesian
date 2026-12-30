/**
 * Section 02: Inside the Model & Observational Counterfactuals.
 */

import {
  COLORS,
  addSvgA11y,
  escapeHtml,
  fmtPolicy,
  fmtSignedPct,
  shortName,
  svgEl,
} from "../lib/charts.js";
import { evaluateCounterfactuals } from "../lib/posterior.js";

function buildDiffSvg(cf, title) {
  const W = 440;
  const H = 96;
  const padL = 24;
  const padR = 24;
  const maxAbs = Math.max(
    0.05,
    Math.ceil((Math.max(Math.abs(cf.diff_q05), Math.abs(cf.diff_q95)) * 1.15) / 0.05) * 0.05,
  );
  const x = (v) => padL + ((v + maxAbs) / (2 * maxAbs)) * (W - padL - padR);
  const cy = 44;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(
    svg,
    `${title} posterior probability difference`,
    `Median difference ${fmtSignedPct(cf.diff_q50)}, 90% interval ${fmtSignedPct(cf.diff_q05)} to ${fmtSignedPct(cf.diff_q95)}.`,
  );

  // Subtle shaded positive / negative halves
  svg.appendChild(
    svgEl("rect", {
      x: x(-maxAbs),
      y: 16,
      width: x(0) - x(-maxAbs),
      height: 50,
      fill: "rgba(154,55,38,0.055)",
    }),
  );
  svg.appendChild(
    svgEl("rect", {
      x: x(0),
      y: 16,
      width: x(maxAbs) - x(0),
      height: 50,
      fill: "rgba(29,78,120,0.06)",
    }),
  );

  // Zero reference line
  svg.appendChild(
    svgEl("line", {
      x1: x(0),
      y1: 12,
      x2: x(0),
      y2: 72,
      stroke: COLORS.ink,
      "stroke-width": 1.35,
      "stroke-dasharray": "3,3",
    }),
  );

  const ticks = [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs];
  for (const t of ticks) {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: x(t),
          y: 86,
          "text-anchor": "middle",
          "font-size": 10.5,
          class: "mono-svg",
          fill: COLORS.inkMuted,
        },
        t === 0 ? "0 pp" : fmtSignedPct(t, Math.abs(t) < 0.04 ? 1 : 0),
      ),
    );
  }

  const barColor = cf.diff_q50 >= 0 ? COLORS.accent : COLORS.rust;

  // 90% whisker
  svg.appendChild(
    svgEl("line", {
      x1: x(cf.diff_q05),
      y1: cy,
      x2: x(cf.diff_q95),
      y2: cy,
      stroke: barColor,
      "stroke-width": 2,
      opacity: 0.78,
    }),
  );
  for (const q of [cf.diff_q05, cf.diff_q95]) {
    svg.appendChild(
      svgEl("line", {
        x1: x(q),
        y1: cy - 6,
        x2: x(q),
        y2: cy + 6,
        stroke: barColor,
        "stroke-width": 1.4,
      }),
    );
  }

  // 50% bar
  svg.appendChild(
    svgEl("line", {
      x1: x(cf.diff_q25),
      y1: cy,
      x2: x(cf.diff_q75),
      y2: cy,
      stroke: barColor,
      "stroke-width": 8,
      "stroke-linecap": "round",
    }),
  );

  // Median dot
  svg.appendChild(
    svgEl("circle", {
      cx: x(cf.diff_q50),
      cy,
      r: 5.5,
      fill: COLORS.ink,
      stroke: COLORS.surface,
      "stroke-width": 1.6,
    }),
  );

  return svg;
}

export function mountModelCounterfactuals({ root, data, getState, updateState }) {
  const { constants, schools, baselineDraws } = data;
  const quickSlugs = ["columbia", "cornell", "stanford", "mit", "uc-berkeley", "umich", "uva", "williams"];

  root.innerHTML = `
    <div class="prose">
      <p>
        We model each applicant's admission probability with a hierarchical probit latent-index
        equation estimated via bivariate Gauss-Hermite quadrature (<code>n_quad = 11</code>) and a
        smooth Gaussian-kernel CDF for reported SAT quartiles. Because test-optional scores are
        missing not at random, the likelihood couples latent SAT scores to a logistic submission
        curve centered at each school's benchmark.
      </p>
    </div>

    <div class="equation-band" aria-label="Model equations">
      <div class="eq-row">
        <span class="eq-label">Submitted score (M = 1)</span>
        <div class="eq-math">
          &eta;<sub>m=1</sub> = &alpha;<sub>s,t</sub> + &beta;<sub>gpa,s</sub>&middot;z<sub>gpa</sub> + offset<sub>r,res</sub> + test_used&middot;&beta;<sub>test,s</sub>&middot;z<sub>test</sub>
          <span class="eq-note">where <code>test_used = 0</code> for test-blind campuses (UC Berkeley, UCLA, UC San Diego), else <code>1</code>.</span>
        </div>
      </div>
      <div class="eq-row">
        <span class="eq-label">Omitted score (M = 0)</span>
        <div class="eq-math">
          &eta;<sub>m=0</sub> = &alpha;<sub>s,t</sub> + &beta;<sub>gpa,s</sub>&middot;z<sub>gpa</sub> + offset<sub>r,res</sub> + test_used&middot;&beta;<sub>test,s</sub>&middot;&mu;<sub>test,s</sub> + miss_active&middot;&delta;<sub>miss,s,t</sub>
          <span class="eq-note">where <code>miss_active = 1</code> for test-optional/flexible policies, else <code>0</code>; <code>&delta;<sub>miss</sub></code> absorbs non-submitter pool differences.</span>
        </div>
      </div>
      <div class="eq-row">
        <span class="eq-label">Admission probability</span>
        <div class="eq-math">
          P(A = 1 | &eta;) = &Phi;(&eta; / &radic;(1 + (&sigma;<sub>h,s</sub>&middot;mult)<sup>2</sup>))
          <span class="eq-note">Holistic review variance <code>&sigma;<sub>h,s</sub></code> captures unmeasured essays, recommendations, talent, and institutional priorities.</span>
        </div>
      </div>
    </div>

    <p class="bayes-fix-note">
      <strong>Verification catch (Bayes-rule fix, commit <code>5e0b27a</code>):</strong>
      Synthetic ground-truth recovery exposed a subtle conditioning bug in how the likelihood
      computed <code>pct_submitting_obs</code>. Replacing it with exact Bayes rule
      <code>P(M=1|A=1)</code> cut <code>&delta;<sub>miss</sub></code> bias from
      <span class="num">-0.339</span> to <span class="num">-0.112</span> (90% coverage
      <span class="num">0.733 &rarr; 1.000</span>) and reduced NUTS divergences from
      <span class="num">43</span> to <span class="num">2</span>.
    </p>

    <div class="cf-controls">
      <div class="ctrl-row">
        <label class="ctrl-label" for="cf-school-select" style="white-space:nowrap;">Inspect school:</label>
        <select id="cf-school-select" class="ctrl-select" style="min-width:210px;"></select>
      </div>
      <div class="btn-pill-group" id="cf-quick-chips" aria-label="Quick school picks"></div>
    </div>

    <div class="cf-grid" id="cf-grid"></div>
  `;

  const selectEl = root.querySelector("#cf-school-select");
  const chipsEl = root.querySelector("#cf-quick-chips");
  const gridEl = root.querySelector("#cf-grid");

  for (const s of schools) {
    const opt = document.createElement("option");
    opt.value = s.slug;
    opt.textContent = s.name;
    selectEl.appendChild(opt);
  }

  for (const slug of quickSlugs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.setAttribute("data-slug", slug);
    btn.textContent = shortName(slug);
    btn.addEventListener("click", () => updateState({ selectedSlug: slug }));
    chipsEl.appendChild(btn);
  }

  selectEl.addEventListener("change", () => {
    updateState({ selectedSlug: selectEl.value });
  });

  function renderPanel(title, subtitle, cf) {
    const panel = document.createElement("article");
    panel.className = "cf-panel";

    const head = document.createElement("div");
    head.innerHTML = `
      <h3 class="figure-title">${escapeHtml(title)}</h3>
      <p class="figure-subtitle">${escapeHtml(subtitle)}</p>
    `;
    panel.appendChild(head);

    if (!cf.enabled) {
      const box = document.createElement("div");
      box.className = "disabled-box";
      box.textContent = `Disabled for this selection: ${cf.reason}`;
      panel.appendChild(box);
    } else {
      const stat = document.createElement("div");
      stat.innerHTML = `
        <div class="cf-stat">${fmtSignedPct(cf.diff_q50)}</div>
        <div class="cf-substat">
          90% interval: <span class="num">${fmtSignedPct(cf.diff_q05)}</span> to <span class="num">${fmtSignedPct(cf.diff_q95)}</span>
          · P(difference &gt; 0): <span class="num">${(cf.p_positive * 100).toFixed(1)}%</span>
        </div>
      `;
      panel.appendChild(stat);
      panel.appendChild(buildDiffSvg(cf, title));
    }

    const cav = document.createElement("p");
    cav.className = "caveat-box";
    cav.innerHTML = `<strong>Non-causal warning:</strong> ${escapeHtml(cf.caveat)}`;
    panel.appendChild(cav);

    return panel;
  }

  function render(state) {
    const idx = Math.max(0, schools.findIndex((s) => s.slug === state.selectedSlug));
    const school = schools[idx];
    selectEl.value = school.slug;

    chipsEl.querySelectorAll("[data-slug]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-slug") === school.slug));
    });

    const baseProfile = { ...state.profile, sigma_h_multiplier: 1.0 };
    const cf = evaluateCounterfactuals(baselineDraws, idx, school, baseProfile, constants);
    const cycleLabel =
      state.profile.cycle === "2026-27_forecast"
        ? `2026-27 projected (${fmtPolicy(school.announced_2026_27_test_policy || school.cycles[school.latest_verified_cycle]?.test_policy)})`
        : `${school.latest_verified_cycle} (${fmtPolicy(school.cycles[school.latest_verified_cycle]?.test_policy)})`;

    gridEl.innerHTML = "";
    gridEl.appendChild(
      renderPanel(
        "ED vs. RD difference",
        `${shortName(school.slug)} · ${cycleLabel}`,
        cf.ed_vs_rd,
      ),
    );
    gridEl.appendChild(
      renderPanel(
        "Submit score vs. test-optional",
        `${shortName(school.slug)} · ${cycleLabel}`,
        cf.submit_vs_omit,
      ),
    );
  }

  render(getState());
  return { render };
}
