/**
 * Section 0 (Hero & Live Estimator): interactive controls + 15-school whisker plot.
 */

import {
  US_STATES,
  categoryColor,
  escapeHtml,
  fmtGpaBasis,
  fmtPct,
  fmtPolicy,
  fmtPolicyShort,
  fmtResidency,
  modalCategoryLabel,
  shortName,
} from "../lib/charts.js";
import { actToSat, evaluateAll } from "../lib/posterior.js";

function buildWhiskerSvg(row, reachCut, targetCut) {
  const color = categoryColor(row);
  const pct = (p) => `${(Math.min(1, Math.max(0, p)) * 100).toFixed(3)}%`;
  const widthPct = (a, b) => `${(Math.max(0, Math.min(1, b) - Math.max(0, a)) * 100).toFixed(3)}%`;

  const track = document.createElement("span");
  track.className = "whisker-track";
  track.setAttribute("aria-hidden", "true");
  track.style.setProperty("--w-color", color);
  track.innerHTML = `
    <span class="w-zone w-zone-reach" style="left:0%;width:${pct(reachCut)};"></span>
    <span class="w-zone w-zone-target" style="left:${pct(reachCut)};width:${widthPct(reachCut, targetCut)};"></span>
    <span class="w-zone w-zone-safety" style="left:${pct(targetCut)};width:${widthPct(targetCut, 1)};"></span>
    <span class="w-grid w-grid-cut" style="left:${pct(reachCut)};"></span>
    <span class="w-grid" style="left:50%;"></span>
    <span class="w-grid w-grid-cut" style="left:${pct(targetCut)};"></span>
    <span class="w-line90" style="left:${pct(row.p_q05)};width:${widthPct(row.p_q05, row.p_q95)};"></span>
    <span class="w-cap" style="left:${pct(row.p_q05)};"></span>
    <span class="w-cap" style="left:${pct(row.p_q95)};"></span>
    <span class="w-bar50" style="left:${pct(row.p_q25)};width:max(3px, ${widthPct(row.p_q25, row.p_q75)});"></span>
    <span class="w-dot" style="left:${pct(row.p_q50)};"></span>
  `;
  return track;
}

function rowBadges(row, school) {
  const tags = [];
  const cyMeta = school.cycles[school.latest_verified_cycle] || {};
  const cyShort = row.is_forecast
    ? "26-27 proj"
    : String(row.cycle_used).replace(/^20(\d\d)-(\d\d)$/, "$1-$2");

  tags.push({ text: fmtPolicyShort(row.test_policy), cls: row.test_policy === "blind" ? "tag-ok" : "tag-inline" });
  tags.push({ text: cyShort, cls: row.is_forecast ? "tag-cobalt" : "tag-inline" });

  if (school.control === "public" || row.residency_used === "international") {
    tags.push({ text: fmtResidency(row.residency_used), cls: "tag-inline" });
  }
  if (row.ea_pooled_unreported) {
    tags.push({ text: "Pooled EA", cls: "tag-warn" });
  }
  if (!row.round_supported) {
    tags.push({
      text: row.badges.includes("ed_not_offered") ? "No ED" : "No EA",
      cls: "tag-alert",
    });
  }
  if (row.badges.includes("test_required_missing_score")) {
    tags.push({ text: "Score required", cls: "tag-alert" });
  }
  if (row.badges.includes("score_ignored_test_blind")) {
    tags.push({ text: "Score ignored", cls: "tag-ok" });
  }
  if (cyMeta.gpa_basis && cyMeta.gpa_basis !== "unknown") {
    tags.push({ text: fmtGpaBasis(cyMeta.gpa_basis), cls: "tag-inline" });
  }
  return tags;
}

export function mountHeroEstimator({ root, data, getState, updateState, onInspectSchool }) {
  const { constants, schools, baselineDraws } = data;
  let sortMode = "median";

  root.removeAttribute("aria-busy");
  root.innerHTML = `
    <form class="control-bar" id="profile-form" aria-label="Applicant profile controls">
      <div class="ctrl-group">
        <label class="ctrl-label" for="ctrl-gpa">
          <span>Unweighted GPA</span>
          <span class="ctrl-hint num">2.0 to 4.0</span>
        </label>
        <div class="ctrl-row">
          <input type="range" id="ctrl-gpa-range" min="2.0" max="4.0" step="0.01" aria-label="GPA slider" />
          <input type="number" class="ctrl-input ctrl-input-narrow" id="ctrl-gpa" min="0" max="5" step="0.01" inputmode="decimal" />
        </div>
      </div>

      <div class="ctrl-group">
        <span class="ctrl-label">
          <span>Standardized score</span>
          <span class="ctrl-hint num" id="score-concordance-hint"></span>
        </span>
        <div class="ctrl-row">
          <div class="segmented" role="group" aria-label="Score mode">
            <button type="button" data-score-mode="sat">SAT</button>
            <button type="button" data-score-mode="act">ACT</button>
            <button type="button" data-score-mode="omit">Omit</button>
          </div>
        </div>
        <div class="ctrl-row" id="score-input-row">
          <label class="ctrl-hint" for="ctrl-score-value" id="score-input-label">SAT total (400 to 1600)</label>
          <input type="number" class="ctrl-input ctrl-input-narrow" id="ctrl-score-value" step="10" inputmode="numeric" />
        </div>
      </div>

      <div class="ctrl-group">
        <span class="ctrl-label">Admission round</span>
        <div class="segmented" role="group" aria-label="Admission round">
          <button type="button" data-round="RD">RD</button>
          <button type="button" data-round="EA_or_REA">EA / REA</button>
          <button type="button" data-round="ED">ED</button>
        </div>
      </div>

      <div class="ctrl-group">
        <label class="ctrl-label" for="ctrl-state">Home state</label>
        <select class="ctrl-select" id="ctrl-state"></select>
        <label class="check-label">
          <input type="checkbox" id="ctrl-intl" />
          <span>International applicant</span>
        </label>
      </div>

      <div class="ctrl-group">
        <span class="ctrl-label">Admissions cycle</span>
        <div class="segmented" role="group" aria-label="Admissions cycle">
          <button type="button" data-cycle="latest">Latest</button>
          <button type="button" data-cycle="2026-27_forecast">2026-27</button>
        </div>
        <span class="ctrl-hint" id="cycle-hint">Verified 2025-26 CDS</span>
      </div>
    </form>

    <div id="hero-warnings" class="hero-warnings" role="note" hidden></div>

    <div class="control-meta-strip">
      <div class="legend-inline" aria-label="Interval chart legend">
        <span class="legend-item"><span class="swatch swatch-bar" style="background: var(--accent); opacity: 0.65;"></span> 90% interval (q05 to q95)</span>
        <span class="legend-item"><span class="swatch swatch-bar" style="height:7px; background: var(--accent);"></span> 50% interval (q25 to q75)</span>
        <span class="legend-item"><span class="swatch swatch-dot swatch-ink"></span> Median (q50)</span>
        <span class="legend-item"><span class="swatch swatch-rust"></span> Reach (&lt;20%)</span>
        <span class="legend-item"><span class="swatch swatch-ochre"></span> Target (20 to 65%)</span>
        <span class="legend-item"><span class="swatch swatch-pine"></span> Safety (&gt;65%)</span>
      </div>
      <div class="btn-pill-group" role="group" aria-label="Sort and reset">
        <button type="button" class="chip-btn" data-sort="median" aria-pressed="true">Sort: median odds</button>
        <button type="button" class="chip-btn" data-sort="alpha" aria-pressed="false">A to Z</button>
        <button type="button" class="chip-btn" data-sort="group" aria-pressed="false">Policy &amp; control</button>
        <button type="button" class="btn-subtle" id="ctrl-reset">Reset profile</button>
      </div>
    </div>

    <div class="figure-stage">
      <div class="school-axis-row" aria-hidden="true">
        <span>Institution &amp; policy</span>
        <div class="school-axis-ticks">
          <span style="left:0%;">0%</span>
          <span style="left:20%;transform:translateX(-50%);">20%</span>
          <span style="left:50%;transform:translateX(-50%);">50%</span>
          <span style="left:65%;transform:translateX(-50%);">65%</span>
          <span style="right:0%;">100%</span>
        </div>
        <span style="text-align:right;">Median [90% interval] · R/T/S</span>
      </div>
      <div id="hero-whisker-rows" class="hero-chart-table" role="list" aria-label="15-school posterior probability intervals"></div>
      <p class="figure-note">
        Click any school row to inspect its latest verified cycle, GPA basis, and source tier below,
        or jump directly to its counterfactual differences in Section 02. Intervals reflect 400
        posterior draws from the baseline hierarchical model using shared standardization constants
        from <span class="mono">constants.json</span>.
      </p>
    </div>

    <div id="hero-focus-strip" class="focus-strip" aria-live="polite"></div>
  `;

  const formEl = root.querySelector("#profile-form");
  formEl.addEventListener("submit", (e) => e.preventDefault());

  const gpaInput = root.querySelector("#ctrl-gpa");
  const gpaRange = root.querySelector("#ctrl-gpa-range");
  const scoreRow = root.querySelector("#score-input-row");
  const scoreLabel = root.querySelector("#score-input-label");
  const scoreInput = root.querySelector("#ctrl-score-value");
  const concordanceHint = root.querySelector("#score-concordance-hint");
  const stateSelect = root.querySelector("#ctrl-state");
  const intlCheck = root.querySelector("#ctrl-intl");
  const cycleHint = root.querySelector("#cycle-hint");
  const resetBtn = root.querySelector("#ctrl-reset");
  const warningsEl = root.querySelector("#hero-warnings");
  const rowsEl = root.querySelector("#hero-whisker-rows");
  const focusEl = root.querySelector("#hero-focus-strip");

  for (const st of US_STATES) {
    const opt = document.createElement("option");
    opt.value = st;
    opt.textContent = st;
    stateSelect.appendChild(opt);
  }

  gpaRange.addEventListener("input", () => {
    const v = Number(gpaRange.value);
    gpaInput.value = v.toFixed(2);
    updateState({ profile: { ...getState().profile, gpa: v } });
  });

  gpaInput.addEventListener("input", () => {
    const raw = gpaInput.value.trim();
    if (raw === "") return;
    const v = Number(raw);
    if (!Number.isFinite(v)) return;
    gpaRange.value = String(Math.min(4.0, Math.max(2.0, v)));
    updateState({ profile: { ...getState().profile, gpa: v } });
  });

  scoreInput.addEventListener("input", () => {
    const raw = scoreInput.value.trim();
    const st = getState();
    if (raw === "") return;
    const v = Number(raw);
    if (!Number.isFinite(v)) return;
    if (st.scoreMode === "sat") {
      updateState({ profile: { ...st.profile, sat: v, act: null }, lastSat: v });
    } else if (st.scoreMode === "act") {
      updateState({ profile: { ...st.profile, sat: null, act: v }, lastAct: v });
    }
  });

  root.querySelectorAll("[data-score-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-score-mode");
      const st = getState();
      if (mode === "sat") {
        updateState({
          scoreMode: "sat",
          profile: { ...st.profile, sat: st.lastSat, act: null },
        });
      } else if (mode === "act") {
        updateState({
          scoreMode: "act",
          profile: { ...st.profile, sat: null, act: st.lastAct },
        });
      } else {
        updateState({
          scoreMode: "omit",
          profile: { ...st.profile, sat: null, act: null },
        });
      }
    });
  });

  root.querySelectorAll("[data-round]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rd = btn.getAttribute("data-round");
      updateState({ profile: { ...getState().profile, round: rd } });
    });
  });

  stateSelect.addEventListener("change", () => {
    updateState({ profile: { ...getState().profile, home_state: stateSelect.value } });
  });

  intlCheck.addEventListener("change", () => {
    updateState({ profile: { ...getState().profile, is_international: intlCheck.checked } });
  });

  root.querySelectorAll("[data-cycle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cy = btn.getAttribute("data-cycle");
      updateState({ profile: { ...getState().profile, cycle: cy } });
    });
  });

  resetBtn.addEventListener("click", () => {
    updateState({
      scoreMode: "sat",
      lastSat: 1500,
      lastAct: 34,
      profile: {
        gpa: 3.88,
        sat: 1500,
        act: null,
        round: "RD",
        home_state: "CA",
        is_international: false,
        cycle: "latest",
        sigma_h_multiplier: 1.0,
      },
    });
  });

  root.querySelectorAll("[data-sort]").forEach((btn) => {
    btn.addEventListener("click", () => {
      sortMode = btn.getAttribute("data-sort");
      root.querySelectorAll("[data-sort]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      render(getState());
    });
  });

  function render(state) {
    const { profile, scoreMode, selectedSlug } = state;
  const latestCycles = [...new Set(schools.map((s) => s.latest_verified_cycle).filter(Boolean))].sort();
  const latestCycleLabel =
    latestCycles.length === 1 ? `Verified ${latestCycles[0]} CDS` : `Verified CDS (${latestCycles[0]}–${latestCycles.at(-1)})`;

    // Sync controls without clobbering active typing
    if (document.activeElement !== gpaInput) {
      gpaInput.value = Number(profile.gpa).toFixed(2);
    }
    gpaRange.value = String(Math.min(4.0, Math.max(2.0, Number(profile.gpa))));
    stateSelect.value = profile.home_state;
    stateSelect.disabled = profile.is_international;
    intlCheck.checked = Boolean(profile.is_international);

    root.querySelectorAll("[data-score-mode]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-score-mode") === scoreMode));
    });
    root.querySelectorAll("[data-round]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-round") === profile.round));
    });
    root.querySelectorAll("[data-cycle]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-cycle") === profile.cycle));
    });
    if (cycleHint) {
      cycleHint.textContent =
        profile.cycle === "2026-27_forecast"
          ? "Projected + cycle drift"
          : latestCycleLabel;
    }

    if (scoreMode === "omit") {
      scoreRow.hidden = true;
      concordanceHint.textContent = "Omitted";
    } else if (scoreMode === "sat") {
      scoreRow.hidden = false;
      scoreLabel.textContent = "SAT (400-1600)";
      scoreInput.min = "200";
      scoreInput.max = "1800";
      scoreInput.step = "10";
      if (document.activeElement !== scoreInput) {
        scoreInput.value = profile.sat ?? "";
      }
      concordanceHint.textContent = profile.sat > 1600 || profile.sat < 400 ? "Clamped" : "Direct SAT";
    } else {
      scoreRow.hidden = false;
      scoreLabel.textContent = "ACT (12-36)";
      scoreInput.min = "8";
      scoreInput.max = "40";
      scoreInput.step = "1";
      if (document.activeElement !== scoreInput) {
        scoreInput.value = profile.act ?? "";
      }
      const satEq = Math.round(actToSat(Math.min(36, Math.max(12, Number(profile.act))), constants));
      concordanceHint.textContent = `SAT eq. ${satEq}`;
    }

    const baseProfile = { ...profile, sigma_h_multiplier: 1.0 };
    const results = evaluateAll(baselineDraws, schools, baseProfile, constants);
    const schoolBySlug = new Map(schools.map((s) => [s.slug, s]));

    // Warnings summary for extreme inputs / policy mismatches
    const warnings = [];
    if (profile.gpa > 4.0 || profile.gpa < 2.0) {
      warnings.push("GPA outside [2.00, 4.00] is clamped to the model scale.");
    }
    if (scoreMode === "sat" && (profile.sat > 1600 || profile.sat < 400)) {
      warnings.push("SAT outside [400, 1600] is clamped before standardization.");
    }
    if (scoreMode === "act" && (profile.act > 36 || profile.act < 12)) {
      warnings.push("ACT outside [12, 36] is clamped before concordance conversion.");
    }
    const reqMissing = results.filter((r) => r.badges.includes("test_required_missing_score"));
    if (reqMissing.length > 0) {
      warnings.push(
        `Score omitted on ${reqMissing.length} test-required school${reqMissing.length > 1 ? "s" : ""} (${reqMissing.map((r) => shortName(r.slug)).join(", ")}): evaluated at pool mean mu_test as a fallback, not a real test-optional option.`,
      );
    }
    const noEd = results.filter((r) => r.badges.includes("ed_not_offered"));
    if (noEd.length > 0) {
      warnings.push(
        `Early Decision is not offered at ${noEd.length} institutions (${noEd.map((r) => shortName(r.slug)).join(", ")}): shown at Regular Decision baseline.`,
      );
    }
    const noEa = results.filter((r) => r.badges.includes("ea_not_offered"));
    if (noEa.length > 0) {
      warnings.push(
        `Early Action is not offered at ${noEa.length} institutions (${noEa.map((r) => shortName(r.slug)).join(", ")}): shown at Regular Decision baseline.`,
      );
    }
    const pooledEa = results.filter((r) => r.ea_pooled_unreported);
    if (pooledEa.length > 0) {
      warnings.push(
        `Pooled EA warning: ${pooledEa.map((r) => shortName(r.slug)).join(", ")} did not report separate EA counts in the latest verified cycle.`,
      );
    }
    if (profile.cycle === "2026-27_forecast") {
      warnings.push(
        "2026-27 projected mode adds deterministic cycle drift (sigma_drift * z_drift, seed 2026) and switches announced policies (e.g., Stanford shifts from optional to required).",
      );
    }

    if (warnings.length > 0) {
      warningsEl.hidden = false;
      warningsEl.textContent = warnings.join(" ");
    } else {
      warningsEl.hidden = true;
      warningsEl.textContent = "";
    }

    // Sort results
    const sorted = [...results];
    if (sortMode === "median") {
      sorted.sort((a, b) => b.p_q50 - a.p_q50);
    } else if (sortMode === "alpha") {
      sorted.sort((a, b) => shortName(a.slug).localeCompare(shortName(b.slug)));
    } else {
      const rank = { required: 0, flexible: 1, optional: 2, blind: 3 };
      sorted.sort((a, b) => {
        const sa = schoolBySlug.get(a.slug);
        const sb = schoolBySlug.get(b.slug);
        if (sa.control !== sb.control) return sa.control === "private" ? -1 : 1;
        return (rank[a.test_policy] ?? 9) - (rank[b.test_policy] ?? 9) || b.p_q50 - a.p_q50;
      });
    }

    rowsEl.innerHTML = "";
    for (const row of sorted) {
      const school = schoolBySlug.get(row.slug);
      const isSelected = row.slug === selectedSlug;
      const item = document.createElement("div");
      item.className = "school-row-item";
      item.setAttribute("role", "listitem");

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "school-row-btn";
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.setAttribute(
        "aria-label",
        `${school.name}: median ${fmtPct(row.p_q50)}, 90% interval ${fmtPct(row.p_q05)} to ${fmtPct(row.p_q95)}, ${modalCategoryLabel(row)}`,
      );

      const left = document.createElement("span");
      left.className = "school-meta-left";
      const nameLine = document.createElement("span");
      nameLine.className = "school-name-line";
      nameLine.textContent = shortName(row.slug, school.name);
      const subLine = document.createElement("span");
      subLine.className = "school-sub-line";
      for (const t of rowBadges(row, school)) {
        const tag = document.createElement("span");
        tag.className = t.cls === "tag-inline" ? "tag-inline" : `tag-inline ${t.cls}`;
        tag.textContent = t.text;
        subLine.appendChild(tag);
      }
      left.appendChild(nameLine);
      left.appendChild(subLine);

      const track = buildWhiskerSvg(row, constants.reach_threshold, constants.target_threshold);

      const right = document.createElement("span");
      right.className = "school-meta-right";
      const iv = document.createElement("span");
      iv.className = "school-interval-text";
      iv.textContent = `${fmtPct(row.p_q50)} [${fmtPct(row.p_q05, 0)}-${fmtPct(row.p_q95, 0)}]`;
      const rts = document.createElement("span");
      rts.className = "school-rts-text";
      rts.textContent = `R ${Math.round(row.p_reach * 100)} · T ${Math.round(row.p_target * 100)} · S ${Math.round(row.p_safety * 100)}`;
      right.appendChild(iv);
      right.appendChild(rts);

      btn.appendChild(left);
      btn.appendChild(track);
      btn.appendChild(right);
      btn.addEventListener("click", () => {
        updateState({ selectedSlug: row.slug });
      });

      item.appendChild(btn);
      rowsEl.appendChild(item);
    }

    // Focus readout strip
    const focused = results.find((r) => r.slug === selectedSlug) || results[0];
    const fSchool = schoolBySlug.get(focused.slug);
    const fCycle = fSchool.cycles[fSchool.latest_verified_cycle] || {};
    const roundNote =
      focused.round_supported
        ? profile.round === "EA_or_REA"
          ? focused.ea_pooled_unreported
            ? "EA offered, pooled/unreported in latest CDS"
            : "EA offered and separately reported"
          : `${profile.round} supported`
        : `${profile.round} not offered (evaluated as RD)`;

    focusEl.innerHTML = `
      <div class="focus-strip-main">
        <p class="focus-strip-title">${escapeHtml(fSchool.name)}</p>
        <p class="focus-strip-copy">
          Median <span class="num">${fmtPct(focused.p_q50)}</span> (50% interval:
          <span class="num">${fmtPct(focused.p_q25)}</span> to <span class="num">${fmtPct(focused.p_q75)}</span>;
          90% interval: <span class="num">${fmtPct(focused.p_q05)}</span> to <span class="num">${fmtPct(focused.p_q95)}</span>).
          ${escapeHtml(fmtPolicy(focused.test_policy))}, ${escapeHtml(fSchool.control)} (${escapeHtml(fSchool.state)}),
          ${escapeHtml(roundNote)}.
        </p>
        <div class="focus-badges">
          <span class="tag-inline">Latest CDS: ${escapeHtml(fSchool.latest_verified_cycle)}</span>
          <span class="tag-inline">GPA basis: ${escapeHtml(fmtGpaBasis(fCycle.gpa_basis))}</span>
          <span class="tag-inline">Residency: ${escapeHtml(fmtResidency(focused.residency_used))}</span>
          <span class="tag-inline">CDS admit rate: ${escapeHtml(fmtPct(fCycle.admit_rate))}</span>
        </div>
      </div>
      <div class="btn-pill-group">
        <button type="button" class="btn-subtle" id="focus-jump-cf">Inspect counterfactuals</button>
        <button type="button" class="btn-subtle" id="focus-jump-sens">Test sensitivity</button>
      </div>
    `;

    focusEl.querySelector("#focus-jump-cf").addEventListener("click", () => {
      onInspectSchool(focused.slug, "#model");
    });
    focusEl.querySelector("#focus-jump-sens").addEventListener("click", () => {
      onInspectSchool(focused.slug, "#sensitivity");
    });
  }

  render(getState());
  return { render };
}
