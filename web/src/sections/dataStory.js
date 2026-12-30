/**
 * Section 01: Data Story - test-policy shift timeline and CDS missingness / gpa_basis matrix.
 */

import {
  COLORS,
  addSvgA11y,
  bindHoverTip,
  fmtGpaBasis,
  fmtPct,
  fmtPolicy,
  fmtSourceType,
  shortName,
  svgEl,
} from "../lib/charts.js";

function policyColor(p) {
  if (p === "required") return COLORS.accent;
  if (p === "flexible") return COLORS.ochre;
  if (p === "optional") return "#7a7568";
  if (p === "blind") return COLORS.pine;
  return COLORS.rule;
}

function buildPolicyTimelineSvg(schools) {
  const cols = ["2023-24", "2024-25", "2025-26", "2026-27 (ann.)"];
  const rowH = 26;
  const topPad = 42;
  const leftPad = 128;
  const colW = 124;
  const rightPad = 24;
  const W = leftPad + cols.length * colW + rightPad;
  const H = topPad + schools.length * rowH + 16;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(
    svg,
    "Test-policy shift timeline across 15 pilot colleges from 2023-24 to 2026-27 announced",
    "Shows which institutions stayed test-blind, test-optional, or test-required, and highlights Dartmouth, Brown, Cornell switching in 2025-26 and Stanford switching in 2026-27.",
  );

  // Header labels
  cols.forEach((col, cIdx) => {
    const cx = leftPad + cIdx * colW + colW / 2;
    svg.appendChild(
      svgEl(
        "text",
        {
          x: cx,
          y: 22,
          "text-anchor": "middle",
          "font-size": 12,
          "font-weight": 600,
          fill: cIdx === 3 ? COLORS.accent : COLORS.inkSecondary,
        },
        col,
      ),
    );
  });

  // Separator line before announced 2026-27 column
  svg.appendChild(
    svgEl("line", {
      x1: leftPad + 3 * colW,
      y1: 8,
      x2: leftPad + 3 * colW,
      y2: H - 8,
      stroke: COLORS.accent,
      "stroke-width": 1,
      "stroke-dasharray": "3,3",
      opacity: 0.6,
    }),
  );

  schools.forEach((s, rIdx) => {
    const y = topPad + rIdx * rowH;
    const midY = y + rowH / 2;

    if (rIdx % 2 === 1) {
      svg.appendChild(
        svgEl("rect", {
          x: 0,
          y,
          width: W,
          height: rowH,
          fill: "rgba(24,26,31,0.025)",
        }),
      );
    }

    const policies = [
      s.cycles["2023-24"]?.test_policy,
      s.cycles["2024-25"]?.test_policy,
      s.cycles["2025-26"]?.test_policy,
      s.announced_2026_27_test_policy || s.cycles["2025-26"]?.test_policy,
    ];
    const switched = new Set(policies).size > 1;

    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad - 12,
          y: midY + 4,
          "text-anchor": "end",
          "font-size": 12,
          "font-weight": switched ? 600 : 400,
          fill: COLORS.ink,
        },
        switched ? `${shortName(s.slug)} *` : shortName(s.slug),
      ),
    );

    // Connecting line across cycles
    svg.appendChild(
      svgEl("line", {
        x1: leftPad + colW * 0.5,
        y1: midY,
        x2: leftPad + colW * 3.5,
        y2: midY,
        stroke: COLORS.rule,
        "stroke-width": 1.25,
      }),
    );

    policies.forEach((pol, cIdx) => {
      const cx = leftPad + cIdx * colW + colW / 2;
      const fill = policyColor(pol);
      const isSwitchPoint = cIdx > 0 && pol !== policies[cIdx - 1];

      const g = svgEl("g", { style: "cursor:pointer;" });
      const pillW = 86;
      const pillH = 18;
      g.appendChild(
        svgEl("rect", {
          x: cx - pillW / 2,
          y: midY - pillH / 2,
          width: pillW,
          height: pillH,
          rx: 2,
          fill: cIdx === 3 ? COLORS.surface : fill,
          stroke: isSwitchPoint ? COLORS.ink : fill,
          "stroke-width": isSwitchPoint ? 2 : 1.25,
        }),
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: cx,
            y: midY + 4,
            "text-anchor": "middle",
            "font-size": 10.5,
            "font-weight": 500,
            fill: cIdx === 3 ? fill : COLORS.surface,
          },
          fmtPolicy(pol).replace("Test-", ""),
        ),
      );

      bindHoverTip(g, `${shortName(s.slug)} · ${cols[cIdx]}`, [
        { text: `Policy: ${fmtPolicy(pol)}` },
        { text: isSwitchPoint ? "Policy switch from prior cycle" : "Unchanged from prior cycle" },
        ...(cIdx < 3 && s.cycles[cols[cIdx]]
          ? [{ text: `Source: ${fmtSourceType(s.cycles[cols[cIdx]].source_type)}` }]
          : [{ text: "Announced policy used in 2026-27 projected mode" }]),
      ]);
      svg.appendChild(g);
    });
  });

  return svg;
}

function buildMissingnessMatrixSvg(schools) {
  const fields = [
    { key: "admit", label: "Admit", test: (c) => c.admit_rate !== null && c.admit_rate !== undefined },
    { key: "sat", label: "SAT q", test: (c) => c.sat_p25 !== null && c.sat_p75 !== null },
    { key: "c11", label: "C11 GPA", test: (c) => !c.c11_masked },
    { key: "basis", label: "Basis", test: (c) => c.gpa_basis && c.gpa_basis !== "unknown" },
    { key: "ed", label: "ED", test: (c, s) => (!s.offers_ed ? "na" : c.ed_applied !== null && c.ed_admitted !== null) },
    { key: "ea", label: "EA", test: (c, s) => (!s.offers_ea ? "na" : c.ea_reporting_status === "reported") },
    { key: "res", label: "Res.", test: (c, s) => (s.control === "private" ? "na" : Boolean(c.residency_counts)) },
    { key: "src", label: "Direct src", test: (c) => c.source_type !== "official_cds_search_excerpt" },
  ];

  const rowH = 26;
  const topPad = 40;
  const leftPad = 128;
  const cellW = 70;
  const rightPad = 16;
  const W = leftPad + fields.length * cellW + rightPad;
  const H = topPad + schools.length * rowH + 14;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  addSvgA11y(
    svg,
    "CDS field completeness and GPA basis matrix for latest verified cycle",
    "Marks which fields are reported, masked/missing, or not applicable across all 15 institutions.",
  );

  fields.forEach((f, idx) => {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad + idx * cellW + cellW / 2,
          y: 22,
          "text-anchor": "middle",
          "font-size": 11.2,
          "font-weight": 600,
          fill: COLORS.inkSecondary,
        },
        f.label,
      ),
    );
  });

  schools.forEach((s, rIdx) => {
    const cy = s.latest_verified_cycle;
    const c = s.cycles[cy];
    const y = topPad + rIdx * rowH;

    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad - 12,
          y: y + rowH / 2 + 4,
          "text-anchor": "end",
          "font-size": 12,
          fill: COLORS.ink,
        },
        shortName(s.slug),
      ),
    );

    fields.forEach((f, cIdx) => {
      const state = f.test(c, s);
      const x = leftPad + cIdx * cellW + 5;
      const w = cellW - 10;
      const h = rowH - 6;

      let fill = "#dcd5c8";
      let stroke = COLORS.rule;
      let text = "Masked";
      let txtColor = COLORS.inkSecondary;

      if (state === true) {
        fill = "rgba(33,87,64,0.16)";
        stroke = COLORS.pine;
        text = "Yes";
        txtColor = COLORS.pine;
        if (f.key === "basis") {
          text = c.gpa_basis === "unweighted_4.0" ? "UW 4.0" : c.gpa_basis === "truncated_4.0" ? "Trunc." : "Wtd.";
        }
      } else if (state === "na") {
        fill = "transparent";
        stroke = COLORS.ruleSoft;
        text = "n/a";
        txtColor = COLORS.inkMuted;
      } else if (f.key === "ea") {
        fill = "rgba(130,83,10,0.13)";
        stroke = COLORS.ochre;
        text = "Pooled";
        txtColor = COLORS.ochre;
      } else if (f.key === "src") {
        fill = "rgba(154,55,38,0.11)";
        stroke = COLORS.rust;
        text = "Excerpt";
        txtColor = COLORS.rust;
      }

      const g = svgEl("g", { style: "cursor:pointer;" });
      g.appendChild(svgEl("rect", { x, y: y + 3, width: w, height: h, rx: 2, fill, stroke, "stroke-width": 1 }));
      g.appendChild(
        svgEl(
          "text",
          {
            x: x + w / 2,
            y: y + 3 + h / 2 + 3.5,
            "text-anchor": "middle",
            "font-size": 10.2,
            "font-weight": state === true ? 600 : 400,
            fill: txtColor,
          },
          text,
        ),
      );

      const lagDiff =
        c.scorecard_adm_rate !== null && c.scorecard_adm_rate !== undefined && c.admit_rate !== null
          ? `CDS ${fmtPct(c.admit_rate)} vs Scorecard ${fmtPct(c.scorecard_adm_rate)}`
          : "Scorecard lag varies by cycle";

      bindHoverTip(g, `${shortName(s.slug)} (${cy}) · ${f.label}`, [
        { text: `Status: ${state === "na" ? "Not applicable" : state ? "Available" : text}` },
        { text: `GPA basis: ${fmtGpaBasis(c.gpa_basis)}` },
        { text: `Source: ${fmtSourceType(c.source_type)}` },
        { text: lagDiff, mono: true },
      ]);

      svg.appendChild(g);
    });
  });

  return svg;
}

export function mountDataStory({ root, data }) {
  const { schools } = data;

  const srcCounts = {};
  for (const s of schools) {
    for (const cy of s.cycle_years) {
      const t = s.cycles[cy]?.source_type || "unknown";
      srcCounts[t] = (srcCounts[t] || 0) + 1;
    }
  }

  root.innerHTML = `
    <div class="story-lead-grid">
      <div class="prose">
        <p>
          Point-estimate college calculators usually stitch together lagged federal summaries and
          unreported school fields as if every number described the same applicant pool. In reality,
          <strong>Scorecard lags CDS by a cycle or more</strong>, and its reported median SAT sums
          verbal and math medians (<code>SATVR50 + SATMT50</code>), which differs systematically from
          overall cohort averages (<code>SAT_AVG</code>).
        </p>
        <p>
          Even within official Common Data Sets, reporting is uneven. Out of 15 selective pilot
          institutions in 2025-26, several mask C11 GPA bands entirely, leave <code>gpa_basis</code>
          unspecified, or bundle Early Action applicants into overall totals without separate splits.
          Instead of inventing missing values, this model <strong>masks every unreported field</strong>
          in the likelihood and widens intervals where information disappears.
        </p>
      </div>
      <aside class="margin-callout" aria-label="Audited source breakdown">
        <h3>45 school-cycle records audited</h3>
        <ul>
          <li><span class="num">${srcCounts.official_cds_pdf || 0}</span> official CDS PDFs, <span class="num">${srcCounts.official_cds_xlsx || 0}</span> XLSX workbooks, <span class="num">${srcCounts.official_cds_html || 0}</span> HTML tables</li>
          <li><span class="num">${srcCounts.official_admissions_profile_html || 0}</span> admissions profiles (UCLA), <span class="num">${srcCounts.official_cds_portal_summary || 0}</span> Tableau summaries (Brown 2023-25)</li>
          <li><span class="num">${srcCounts.official_cds_search_excerpt || 0}</span> search-excerpt summaries across 5 portals returning HTTP 403/202</li>
          <li>Institution notes: Michigan ED starts Fall 2026 (off in 2023-26); Stanford 2025-26 C7 reflects Fall 2026+ policy; UVA 2025-26 EA uses preliminary blog counts.</li>
        </ul>
      </aside>
    </div>

    <div class="figure-stage">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">Test-policy shifts from 2023-24 to 2026-27 announced</h3>
          <p class="figure-subtitle">Asterisks (*) mark institutions that changed policy within the window; dashed line separates announced 2026-27 policies.</p>
        </div>
        <div class="legend-inline">
          <span class="legend-item"><span class="swatch swatch-cobalt"></span> Required</span>
          <span class="legend-item"><span class="swatch swatch-ochre"></span> Flexible</span>
          <span class="legend-item"><span class="swatch" style="background:#7a7568;"></span> Optional</span>
          <span class="legend-item"><span class="swatch swatch-pine"></span> Blind</span>
        </div>
      </div>
      <div class="svg-scroll" id="policy-timeline-mount"></div>
      <p class="figure-note">Hover or focus any cell to inspect policy status and source tier. Cornell shifted to test-flexible in 2025-26 (and announced required for 2026-27), while Dartmouth and Brown reinstated requirements in 2025-26 and Stanford announced a shift to required for 2026-27.</p>
    </div>

    <div class="figure-stage">
      <div class="figure-header">
        <div>
          <h3 class="figure-title">CDS reporting completeness &amp; GPA basis (latest verified cycle)</h3>
          <p class="figure-subtitle">Blank or unreported items are masked from the Bayesian likelihood rather than imputed with averages.</p>
        </div>
      </div>
      <div class="svg-scroll" id="missingness-matrix-mount"></div>
      <p class="figure-note">Only 5 of 15 schools disclose unmasked C11 GPA bands in 2025-26, and only 3 campuses specify <code>unweighted_4.0</code> or <code>truncated_4.0</code> explicitly. <code>Pooled</code> EA marks schools offering EA without separate admit-rate splits; <code>Excerpt</code> marks portals that blocked direct HTTP fetching (403/202).</p>
    </div>
  `;

  root.querySelector("#policy-timeline-mount").appendChild(buildPolicyTimelineSvg(schools));
  root.querySelector("#missingness-matrix-mount").appendChild(buildMissingnessMatrixSvg(schools));
}
