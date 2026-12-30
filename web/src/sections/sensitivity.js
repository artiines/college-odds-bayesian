/**
 * Section 03: Sensitivity Explorer - analytical sigma_h multiplier + lazy-loaded OAT sweeps.
 */

import {
  COLORS,
  addSvgA11y,
  escapeHtml,
  fmtPct,
  fmtSignedPct,
  shortName,
  svgEl,
} from "../lib/charts.js";
import { loadOatDraws } from "../lib/data.js";
import { evaluateSchool } from "../lib/posterior.js";

const PORTFOLIO_SLUGS = ["mit", "columbia", "cornell", "uc-berkeley", "umich"];

function buildPairedWhiskerSvg(rows) {
  const rowH = 52;
  const topPad = 30;
  const leftPad = 128;
  const rightPad = 28;
  const plotW = 460;
  const W = leftPad + plotW + rightPad;
  const H = topPad + rows.length * rowH + 22;
  const x = (p) => leftPad + Math.min(1, Math.max(0, p)) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(
    svg,
    "Baseline versus alternate sensitivity interval comparison",
    "Top dark-blue whisker is baseline (1.0x holistic variance). Lower rust whisker reflects the active prior sweep and holistic variance multiplier.",
  );

  for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
    svg.appendChild(
      svgEl("line", {
        x1: x(t),
        y1: topPad - 6,
        x2: x(t),
        y2: H - 20,
        stroke: t === 0.2 ? "#b5ab98" : COLORS.ruleSoft,
        "stroke-width": t === 0.2 ? 1.1 : 0.85,
        "stroke-dasharray": t === 0.2 ? "3,3" : null,
      }),
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: x(t),
          y: H - 5,
          "text-anchor": "middle",
          "font-size": 10.5,
          class: "mono-svg",
          fill: COLORS.inkMuted,
        },
        `${Math.round(t * 100)}%`,
      ),
    );
  }

  rows.forEach((item, idx) => {
    const yBase = topPad + idx * rowH + 15;
    const yAlt = yBase + 18;

    if (idx > 0) {
      svg.appendChild(
        svgEl("line", {
          x1: 0,
          y1: topPad + idx * rowH,
          x2: W,
          y2: topPad + idx * rowH,
          stroke: COLORS.ruleSoft,
          "stroke-width": 1,
        }),
      );
    }

    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad - 12,
          y: yBase + 12,
          "text-anchor": "end",
          "font-size": 12,
          "font-weight": idx === 0 ? 600 : 500,
          fill: COLORS.ink,
        },
        item.label,
      ),
    );

    const drawLine = (d, y, color) => {
      svg.appendChild(
        svgEl("line", {
          x1: x(d.p_q05),
          y1: y,
          x2: x(d.p_q95),
          y2: y,
          stroke: color,
          "stroke-width": 1.6,
          opacity: 0.78,
        }),
      );
      svg.appendChild(
        svgEl("line", {
          x1: x(d.p_q25),
          y1: y,
          x2: Math.max(x(d.p_q25) + 1.5, x(d.p_q75)),
          y2: y,
          stroke: color,
          "stroke-width": 5.8,
          "stroke-linecap": "round",
        }),
      );
      svg.appendChild(
        svgEl("circle", {
          cx: x(d.p_q50),
          cy: y,
          r: 3.8,
          fill: COLORS.ink,
          stroke: COLORS.surface,
          "stroke-width": 1.2,
        }),
      );
    };

    drawLine(item.baseline, yBase, COLORS.accent);
    drawLine(item.alternate, yAlt, COLORS.rust);
  });

  return svg;
}

export function mountSensitivity({ root, data, getState, updateState }) {
  const { constants, schools, baselineDraws } = data;
  let loadedOat = "baseline";
  let requestedOat = "baseline";
  let failedOat = null;
  let activeOatDraws = baselineDraws;
  let sigmaMult = 1.0;
  let loadStatus = "Using cached baseline posterior draws.";
  let reqSeq = 0;

  root.innerHTML = `
    <div class="prose">
      <p>
        Aggregate CDS disclosures leave key assumptions partially unidentifiable: how tightly GPA
        and SAT correlate inside an applicant pool (<code>rho_pool</code>), how aggressively
        students withhold lower scores (<code>kappa_1</code>), how much unobserved essays matter
        (<code>sigma_h</code>), how strongly non-submitters differ (<code>tau_miss</code>), and how
        widely yield distorts enrolled SAT quartiles (<code>yield_disp</code>). Move the controls
        below to see which schools stay stable and which widen sharply.
      </p>
    </div>

    <div class="sens-controls">
      <div class="ctrl-group">
        <label class="ctrl-label" for="sens-school-select">Focused school</label>
        <select id="sens-school-select" class="ctrl-select"></select>
      </div>

      <div class="ctrl-group">
        <label class="ctrl-label" for="sens-sigma-slider">
          <span>Holistic variance multiplier (&sigma;<sub>h</sub>)</span>
          <span class="num" id="sens-sigma-readout">1.00&times;</span>
        </label>
        <input
          type="range"
          id="sens-sigma-slider"
          min="${constants.sigma_h_min}"
          max="${constants.sigma_h_max}"
          step="0.05"
          value="1.0"
        />
        <span class="ctrl-hint">Applied analytically in real time: &sigma;<sub>h,eff</sub> = &sigma;<sub>h</sub> &times; multiplier (0.25&times; to 3.00&times;).</span>
      </div>

      <div class="sens-oat-row">
        <span class="ctrl-label">Offline one-at-a-time (OAT) prior sweeps (lazy-loaded on click)</span>
        <div class="btn-pill-group" id="sens-oat-buttons" role="group" aria-label="OAT sensitivity configurations"></div>
        <div class="sens-status-line">
          <span id="sens-load-status"></span>
          <button type="button" class="btn-subtle" id="sens-retry-btn" hidden>Retry sweep load</button>
        </div>
      </div>
    </div>

    <div class="figure-stage">
      <div class="figure-header">
        <div>
          <h3 class="figure-title" id="sens-chart-title">Baseline vs. alternate interval comparison</h3>
          <p class="figure-subtitle" id="sens-chart-desc"></p>
        </div>
        <div class="legend-inline">
          <span class="legend-item"><span class="swatch swatch-cobalt"></span> Baseline (1.0&times;)</span>
          <span class="legend-item"><span class="swatch swatch-rust"></span> Alternate sweep + &sigma;<sub>h</sub></span>
        </div>
      </div>

      <dl class="sens-delta-row" id="sens-deltas"></dl>
      <div class="svg-scroll" id="sens-chart-mount"></div>
      <p class="figure-note">
        Top row highlights your focused school; bottom five rows track a mini archetype portfolio
        (test-required private, test-optional private, test-flexible private, test-blind public,
        and test-optional public). OAT sweep diagnostics vary across refits: for example,
        <code>kappa1_high</code> logged <span class="num">63</span> divergences and
        <code>kappa1_low</code> logged <code>max_rhat = 1.299</code>, reflecting weaker
        identifiability under extreme submission-slope priors.
      </p>
    </div>
  `;

  const schoolSelect = root.querySelector("#sens-school-select");
  const sigmaSlider = root.querySelector("#sens-sigma-slider");
  const sigmaReadout = root.querySelector("#sens-sigma-readout");
  const oatBtnsEl = root.querySelector("#sens-oat-buttons");
  const statusEl = root.querySelector("#sens-load-status");
  const retryBtn = root.querySelector("#sens-retry-btn");
  const chartTitle = root.querySelector("#sens-chart-title");
  const chartDesc = root.querySelector("#sens-chart-desc");
  const deltasEl = root.querySelector("#sens-deltas");
  const chartMount = root.querySelector("#sens-chart-mount");

  for (const s of schools) {
    const opt = document.createElement("option");
    opt.value = s.slug;
    opt.textContent = s.name;
    schoolSelect.appendChild(opt);
  }

  for (const cfg of constants.oat_configs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.setAttribute("data-oat", cfg.name);
    btn.setAttribute("aria-pressed", String(cfg.name === "baseline"));
    btn.textContent = cfg.label;
    btn.addEventListener("click", () => selectOat(cfg.name));
    oatBtnsEl.appendChild(btn);
  }

  schoolSelect.addEventListener("change", () => {
    updateState({ selectedSlug: schoolSelect.value });
  });

  sigmaSlider.addEventListener("input", () => {
    sigmaMult = Number(sigmaSlider.value);
    sigmaReadout.textContent = `${sigmaMult.toFixed(2)}\u00d7`;
    render(getState());
  });

  retryBtn.addEventListener("click", () => {
    selectOat(failedOat || loadedOat);
  });

  function syncOatButtons() {
    oatBtnsEl.querySelectorAll("[data-oat]").forEach((b) => {
      const btnName = b.getAttribute("data-oat");
      b.setAttribute("aria-pressed", String(btnName === loadedOat));
      if (requestedOat !== loadedOat && btnName === requestedOat) {
        b.setAttribute("aria-busy", "true");
      } else {
        b.removeAttribute("aria-busy");
      }
    });
  }

  async function selectOat(name) {
    const cfg = constants.oat_configs.find((c) => c.name === name);
    if (!cfg) return;
    const loadedCfg = constants.oat_configs.find((c) => c.name === loadedOat) || constants.oat_configs[0];
    const thisReq = ++reqSeq;
    requestedOat = name;
    failedOat = null;
    retryBtn.hidden = true;
    statusEl.style.color = "";

    if (name === "baseline") {
      loadedOat = "baseline";
      activeOatDraws = baselineDraws;
      loadStatus = "Using cached baseline posterior draws.";
      chartMount.removeAttribute("aria-busy");
      syncOatButtons();
      render(getState());
      return;
    }

    // Keep displayed draws, title, description, and deltas bound strictly to loadedOat until new draws arrive.
    loadStatus = `Loading ${cfg.label} (${cfg.file})... chart still shows ${loadedCfg.label}.`;
    statusEl.textContent = loadStatus;
    chartMount.setAttribute("aria-busy", "true");
    syncOatButtons();

    try {
      const draws = await loadOatDraws(name, constants, "./data");
      if (thisReq !== reqSeq || requestedOat !== name) return;
      loadedOat = name;
      activeOatDraws = draws;
      failedOat = null;
      loadStatus = `Loaded ${cfg.label} (${cfg.file}, cached in memory).`;
    } catch (err) {
      if (thisReq !== reqSeq || requestedOat !== name) return;
      const errMsg = err.message || "Unable to load sensitivity sweep.";
      failedOat = name;
      requestedOat = loadedOat;
      const currentCfg = constants.oat_configs.find((c) => c.name === loadedOat) || constants.oat_configs[0];
      loadStatus = `Error loading ${cfg.label} (${cfg.file}): ${errMsg}. Showing ${currentCfg.label}.`;
      statusEl.style.color = "var(--rust)";
      retryBtn.hidden = false;
    } finally {
      if (thisReq === reqSeq) {
        chartMount.removeAttribute("aria-busy");
        syncOatButtons();
        render(getState());
      }
    }
  }

  function render(state) {
    const idx = Math.max(0, schools.findIndex((s) => s.slug === state.selectedSlug));
    const focused = schools[idx];
    schoolSelect.value = focused.slug;
    sigmaReadout.textContent = `${sigmaMult.toFixed(2)}\u00d7`;
    statusEl.textContent = loadStatus;
    syncOatButtons();

    const cfg = constants.oat_configs.find((c) => c.name === loadedOat) || constants.oat_configs[0];
    chartTitle.textContent = `Baseline vs. ${cfg.label} (${sigmaMult.toFixed(2)}\u00d7 \u03c3_h)`;
    chartDesc.textContent = cfg.description;

    const baseProfile = { ...state.profile, sigma_h_multiplier: 1.0 };
    const altProfile = { ...state.profile, sigma_h_multiplier: sigmaMult };

    const focusBase = evaluateSchool(baselineDraws, idx, focused, baseProfile, constants);
    const focusAlt = evaluateSchool(activeOatDraws, idx, focused, altProfile, constants);

    const baseWidth = focusBase.p_q95 - focusBase.p_q05;
    const altWidth = focusAlt.p_q95 - focusAlt.p_q05;

    deltasEl.innerHTML = `
      <div>
        <dt>${escapeHtml(shortName(focused.slug))} baseline median</dt>
        <dd>${fmtPct(focusBase.p_q50)}</dd>
      </div>
      <div>
        <dt>Alternate median (&Delta;)</dt>
        <dd>${fmtPct(focusAlt.p_q50)} <span style="font-size:0.8em;color:var(--ink-muted);">(${fmtSignedPct(focusAlt.p_q50 - focusBase.p_q50)})</span></dd>
      </div>
      <div>
        <dt>90% interval width</dt>
        <dd>${(baseWidth * 100).toFixed(1)} &rarr; ${(altWidth * 100).toFixed(1)} pp</dd>
      </div>
      <div>
        <dt>Reach / Target / Safety (alt)</dt>
        <dd>${Math.round(focusAlt.p_reach * 100)} / ${Math.round(focusAlt.p_target * 100)} / ${Math.round(focusAlt.p_safety * 100)}%</dd>
      </div>
    `;

    const slugs = [focused.slug, ...PORTFOLIO_SLUGS.filter((sl) => sl !== focused.slug)];
    const pairedRows = slugs.map((sl) => {
      const sIdx = schools.findIndex((s) => s.slug === sl);
      const meta = schools[sIdx];
      return {
        label: sl === focused.slug ? `${shortName(sl)} (focus)` : shortName(sl),
        baseline: evaluateSchool(baselineDraws, sIdx, meta, baseProfile, constants),
        alternate: evaluateSchool(activeOatDraws, sIdx, meta, altProfile, constants),
      };
    });

    chartMount.innerHTML = "";
    chartMount.appendChild(buildPairedWhiskerSvg(pairedRows));
  }

  render(getState());
  return { render };
}
