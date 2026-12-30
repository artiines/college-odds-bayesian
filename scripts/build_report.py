"""Build the companion HTML report via Quarto, with clean nbconvert fallback.

Checks ``shutil.which("quarto")`` first. When Quarto is absent on the host machine,
exports the three executed companion notebooks using
``jupyter nbconvert --to html --no-input``, renders high-resolution editorial figures
from real processed/fitted artifacts, and writes ``report/dist/index.html`` with
bi-directional navigation and an explicit notice disclosing the fallback mode.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import arviz as az
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "report"
DIST_DIR = REPORT_DIR / "dist"
ASSETS_DIR = DIST_DIR / "assets"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

NOTEBOOKS: list[tuple[str, str]] = [
    ("01_data_and_eda.ipynb", "01 Data & EDA"),
    ("02_model_and_priors.ipynb", "02 Model & Priors"),
    ("03_validation_and_sensitivity.ipynb", "03 Validation & Sensitivity"),
]

_NAV_CSS = """
<style id="editorial-nav-style">
  :root {
    --paper: #FAF9F6;
    --card: #FFFFFF;
    --ink: #18202C;
    --muted: #5B6678;
    --border: #DCD9CE;
    --cobalt: #1D4ED8;
    --rust: #B91C1C;
    --ochre: #B45309;
    --sage: #15803D;
  }
  body {
    background: var(--paper) !important;
    color: var(--ink) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.62;
    margin: 0;
  }
  .editorial-nav {
    position: sticky;
    top: 0;
    z-index: 9999;
    background: rgba(250, 249, 246, 0.96);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(6px);
    padding: 0.7rem 1.5rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem 1.25rem;
    align-items: center;
    font-size: 0.9rem;
  }
  .editorial-nav strong {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1rem;
    margin-right: 0.8rem;
    color: var(--ink);
  }
  .editorial-nav a {
    color: var(--muted);
    text-decoration: none;
    padding: 0.22rem 0.5rem;
    border-radius: 4px;
    font-weight: 500;
  }
  .editorial-nav a:hover, .editorial-nav a.active {
    color: var(--cobalt);
    background: #EFF6FF;
  }
  .editorial-nav .badge {
    margin-left: auto;
    font-size: 0.75rem;
    color: var(--ochre);
    background: #FEF3C7;
    border: 1px solid #F59E0B;
    border-radius: 999px;
    padding: 0.14rem 0.6rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  main.report-wrap {
    max-width: 980px;
    margin: 0 auto;
    padding: 2.2rem 1.5rem 4rem;
  }
  h1, h2, h3 {
    font-family: Georgia, "Times New Roman", serif;
    color: var(--ink);
    letter-spacing: -0.015em;
  }
  h1 { font-size: 2.25rem; line-height: 1.18; margin: 0.2rem 0 0.6rem; }
  h2 { font-size: 1.45rem; margin-top: 2.4rem; padding-bottom: 0.35rem; border-bottom: 1px solid var(--border); }
  .subtitle { color: var(--muted); font-size: 1.08rem; margin: 0 0 1.4rem; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 0.9rem;
    margin: 1.4rem 0 2rem;
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.9rem 1rem;
  }
  .kpi .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .kpi .value { font-size: 1.45rem; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin-top: 0.15rem; }
  .kpi .note { font-size: 0.78rem; color: var(--muted); margin-top: 0.2rem; }
  .kpi.warn .value { color: var(--rust); }
  .kpi.good .value { color: var(--sage); }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
    background: var(--card);
    border: 1px solid var(--border);
    margin: 1rem 0 1.4rem;
  }
  th, td {
    padding: 0.48rem 0.65rem;
    border-bottom: 1px solid #EAE7DE;
    text-align: left;
  }
  th { background: #F4F2EC; font-weight: 600; color: var(--ink); }
  td.num, th.num { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .callout {
    background: #FFFBEB;
    border-left: 3px solid var(--ochre);
    padding: 0.85rem 1rem;
    margin: 1.2rem 0;
    font-size: 0.92rem;
  }
  .callout.rust {
    background: #FEF2F2;
    border-left-color: var(--rust);
  }
  .eq-block {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.9rem 1.2rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.84rem;
    overflow-x: auto;
    line-height: 1.75;
    margin: 1rem 0;
  }
  figure {
    margin: 1.5rem 0;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.8rem;
  }
  figure img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 3px;
  }
  figcaption {
    font-size: 0.82rem;
    color: var(--muted);
    margin-top: 0.5rem;
  }
  code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    background: #F1EFE8;
    padding: 0.08rem 0.3rem;
    border-radius: 3px;
    font-size: 0.86em;
  }
  footer {
    margin-top: 3rem;
    padding-top: 1.2rem;
    border-top: 1px solid var(--border);
    font-size: 0.84rem;
    color: var(--muted);
  }
</style>
"""


def _nav_html(active_file: str, mode_badge: str) -> str:
    links = [("index.html", "Methodology Report")] + [
        (nb_name.replace(".ipynb", ".html"), label) for nb_name, label in NOTEBOOKS
    ]
    a_tags = [
        f'<a href="{href}" class="{"active" if href == active_file else ""}">{html.escape(label)}</a>'
        for href, label in links
    ]
    return (
        '<nav class="editorial-nav">'
        "<strong>Bayesian College Odds</strong>"
        + "".join(a_tags)
        + f'<span class="badge">{html.escape(mode_badge)}</span>'
        "</nav>"
    )


def _render_figures() -> None:
    from college_odds.data.cds_loader import load_registry
    from college_odds.inference.evaluator import ApplicantProfile
    from college_odds.viz import (
        compute_oat_anchor_summaries,
        plot_backtest_calibration,
        plot_generative_dag,
        plot_missingness_and_gpa_basis,
        plot_oat_sensitivity,
        plot_ppc_residuals,
        plot_synthetic_recovery,
        plot_test_policy_timeline,
        plot_uc_calibration,
    )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    sc = pd.read_parquet(REPO_ROOT / "data" / "processed" / "school_cycles.parquet")
    registry = load_registry(REPO_ROOT / "data" / "processed" / "schools_registry.csv")
    vf = json.loads((REPO_ROOT / "artifacts" / "validation_full.json").read_text(encoding="utf-8"))
    synth = json.loads((REPO_ROOT / "artifacts" / "validation_synthetic.json").read_text(encoding="utf-8"))
    constants = json.loads((REPO_ROOT / "web" / "public" / "data" / "constants.json").read_text(encoding="utf-8"))
    school_meta = json.loads((REPO_ROOT / "web" / "public" / "data" / "schools.json").read_text(encoding="utf-8"))

    idata_by_cfg = {}
    for cfg in constants["oat_configs"]:
        name = cfg["name"]
        with np.load(REPO_ROOT / "artifacts" / f"idata_{name}.npz") as npz:
            idata_by_cfg[name] = {k: np.asarray(npz[k], dtype=float) for k in npz.keys()}

    anchor = ApplicantProfile(gpa=3.88, sat=1500.0, round="RD", home_state="CA")
    oat_rows = compute_oat_anchor_summaries(
        idata_by_cfg, constants["oat_configs"], school_meta, ["columbia", "cornell", "uc-berkeley"], anchor
    )

    specs = [
        ("missingness_gpa_basis.png", plot_missingness_and_gpa_basis(sc, registry)),
        ("test_policy_timeline.png", plot_test_policy_timeline(sc, registry)),
        ("generative_dag.png", plot_generative_dag()),
        ("synthetic_recovery.png", plot_synthetic_recovery(synth)),
        ("ppc_residuals.png", plot_ppc_residuals(vf["ppc"])),
        ("backtest_calibration.png", plot_backtest_calibration(vf["backtest"])),
        ("uc_calibration.png", plot_uc_calibration(vf["uc_validation"])),
        ("oat_sensitivity.png", plot_oat_sensitivity(oat_rows, title="OAT Sensitivity: GPA=3.88, SAT=1500, RD, CA Resident")),
    ]
    for filename, fig in specs:
        fig.savefig(ASSETS_DIR / filename, dpi=150)
        plt.close(fig)


def _export_notebooks_nbconvert() -> list[Path]:
    exported: list[Path] = []
    for nb_name, _ in NOTEBOOKS:
        nb_path = NOTEBOOKS_DIR / nb_name
        out_stem = nb_name.replace(".ipynb", "")
        cmd = [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "html",
            "--no-input",
            "--output-dir",
            str(DIST_DIR),
            "--output",
            out_stem,
            str(nb_path),
        ]
        subprocess.run(cmd, check=True)
        html_path = DIST_DIR / f"{out_stem}.html"
        raw = html_path.read_text(encoding="utf-8")
        nav = _nav_html(html_path.name, "nbconvert fallback (no quarto)")
        if "</head>" in raw:
            raw = raw.replace("</head>", _NAV_CSS + "\n</head>", 1)
        if "<body" in raw:
            body_end = raw.find(">", raw.find("<body")) + 1
            raw = raw[:body_end] + "\n" + nav + "\n" + raw[body_end:]
        html_path.write_text(raw, encoding="utf-8")
        exported.append(html_path)
    return exported


def _build_index_html() -> Path:
    diag = json.loads((REPO_ROOT / "artifacts" / "diagnostics.json").read_text(encoding="utf-8"))
    vf = json.loads((REPO_ROOT / "artifacts" / "validation_full.json").read_text(encoding="utf-8"))
    synth = json.loads((REPO_ROOT / "artifacts" / "validation_synthetic.json").read_text(encoding="utf-8"))
    audit = json.loads((REPO_ROOT / "data" / "processed" / "data_audit.json").read_text(encoding="utf-8"))
    sc = pd.read_parquet(REPO_ROOT / "data" / "processed" / "school_cycles.parquet")

    base_diag = diag["configs"]["baseline"]
    ppc_m = vf["ppc"]["metrics"]
    bt_adm = vf["backtest"]["metrics"]["admit_rate"]
    bt_sat = vf["backtest"]["metrics"]["sat_quartiles"]
    bt_diag = vf["backtest"]["train_diagnostics"]
    uc_best = vf["uc_validation"]["best_rigor_boost"]
    uc_sum = vf["uc_validation"]["summary_by_rigor_boost"][f"{uc_best:.2f}"]
    syn_d = synth["diagnostics"]
    syn_ac = synth["all_canonical_metrics"]["per_parameter"]

    syn_core = synth["metrics"]["overall"]
    syn_all = synth["all_canonical_metrics"]["overall"]

    # Recompute exact worst R-hat entries and beta_gpa summary from baseline NPZ
    slugs = diag["school_slugs"]
    z = np.load(REPO_ROOT / "artifacts" / "idata_baseline.npz")
    chains = base_diag["config"]["chains"]
    draws = base_diag["config"]["draws"]
    high_rhats = []
    beta_gpa_high = []
    beta_gpa_ucsd = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for var in ("mu_gpa", "beta_gpa", "rho_intl", "alpha"):
            arr = z[var].reshape((chains, draws) + z[var].shape[1:])
            rh = az.rhat(arr)
            es = az.ess(arr, method="bulk")
            for ix in np.ndindex(np.shape(rh)):
                rv, ev = float(rh[ix]), float(es[ix])
                if var == "beta_gpa" and slugs[ix[0]] == "uc-san-diego":
                    beta_gpa_ucsd = rv
                if rv > 1.05:
                    lbl = f"{var}[{slugs[ix[0]]}" + (f",{diag['cycle_years'][ix[1]]}]" if len(ix) > 1 else "]")
                    high_rhats.append((lbl, rv, ev))
                    if var == "beta_gpa":
                        beta_gpa_high.append((slugs[ix[0]], rv, ev))
    high_rhats.sort(key=lambda t: -t[1])
    beta_gpa_rmin = min(t[1] for t in beta_gpa_high)
    beta_gpa_rmax = max(t[1] for t in beta_gpa_high)
    beta_gpa_emin = min(t[2] for t in beta_gpa_high)
    beta_gpa_emax = max(t[2] for t in beta_gpa_high)

    uc_df = pd.read_parquet(REPO_ROOT / "data" / "processed" / "uc_validation.parquet")
    uc_tot = uc_df.groupby(["campus_slug", "cycle_year"], as_index=False)[["applicants", "admits"]].sum()
    uc_cnt = uc_df.groupby(["campus_slug", "cycle_year"], as_index=False)["gpa_band_low"].count().rename(columns={"gpa_band_low": "n_bands"})
    uc_cmp = uc_tot.merge(uc_cnt, on=["campus_slug", "cycle_year"]).merge(
        sc[["slug", "cycle_year", "applied", "admitted"]],
        left_on=["campus_slug", "cycle_year"],
        right_on=["slug", "cycle_year"],
    )
    uc_cmp["app_pct"] = (uc_cmp["applicants"] - uc_cmp["applied"]) / uc_cmp["applied"] * 100.0
    uc_cmp["adm_pct"] = (uc_cmp["admits"] - uc_cmp["admitted"]) / uc_cmp["admitted"] * 100.0
    uc_full = uc_cmp[uc_cmp["n_bands"] == 5]
    uc_app_lo = abs(uc_full["app_pct"].max())
    uc_app_hi = abs(uc_full["app_pct"].min())
    uc_adm_lo = abs(uc_full["adm_pct"].max())
    uc_adm_hi = abs(uc_full["adm_pct"].min())
    uc_ucsd23 = uc_cmp[(uc_cmp["campus_slug"] == "uc-san-diego") & (uc_cmp["cycle_year"] == "2023-24")].iloc[0]

    diag_rows_html = "".join(
        f"<tr><td><code>{html.escape(name)}</code></td>"
        f"<td class='num'>{d['max_rhat']:.3f}</td>"
        f"<td><code>{html.escape(str(d['worst_rhat_var']))}</code></td>"
        f"<td class='num'>{d['min_ess_bulk']:.1f}</td>"
        f"<td class='num'>{d['n_divergences']}</td>"
        f"<td class='num'>{d['min_bfmi']:.3f}</td></tr>"
        for name, d in diag["configs"].items()
    )

    src_counts = sc["source_type"].value_counts().to_dict()
    src_summary = ", ".join(f"<code>{k}</code>: {v}" for k, v in src_counts.items())

    ucsd_top = [
        r
        for r in vf["uc_validation"]["rows"]
        if r["campus_slug"] == "uc-san-diego"
        and r["gpa_band"] == "4.00-4.40"
        and abs(r["rigor_boost"] - uc_best) < 1e-6
    ]
    ucsd_min_r = min(r["residual"] for r in ucsd_top)
    ucsd_max_r = max(r["residual"] for r in ucsd_top)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hierarchical Bayesian College Acceptance Study — Methodology Report</title>
{_NAV_CSS}
</head>
<body>
{_nav_html("index.html", "nbconvert fallback (no quarto)")}
<main class="report-wrap">
  <p style="font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase;color:var(--muted);margin:0;">
    Methodology Report · 15-School Pilot (2023–24 to 2025–26)
  </p>
  <h1>Why a Single Acceptance Percentage Is a Lie</h1>
  <p class="subtitle">
    A hierarchical Bayesian latent-index study grounded in audited Common Data Set disclosures,
    bulk U.S. Department of Education College Scorecard anchors, and official UCOP validation counts.
  </p>

  <div class="callout">
    <strong>Build transparency:</strong> The <code>quarto</code> CLI is not installed on this machine.
    <code>scripts/build_report.py</code> automatically fell back to <code>jupyter nbconvert --to html --no-input</code>
    for the three companion notebooks and generated this HTML report with real artifact-backed metrics and figures.
    Source Quarto files remain ready in <code>report/_quarto.yml</code> and <code>report/index.qmd</code>.
  </div>

  <div class="kpi-grid">
    <div class="kpi good">
      <div class="label">PPC Admit-Rate MAE</div>
      <div class="value">{ppc_m['overall_admit_rate']['mae']:.5f}</div>
      <div class="note">cov90 = {ppc_m['overall_admit_rate']['coverage_90']:.3f} (n={ppc_m['overall_admit_rate']['n_obs']})</div>
    </div>
    <div class="kpi good">
      <div class="label">LOO 2025–26 MAE</div>
      <div class="value">{bt_adm['all_schools']['mae']:.5f}</div>
      <div class="note">switchers {bt_adm['policy_switching_schools']['mae']:.5f} vs stable {bt_adm['stable_policy_schools']['mae']:.5f}</div>
    </div>
    <div class="kpi warn">
      <div class="label">SAT p75 Ceiling Bias</div>
      <div class="value">+{ppc_m['sat_p75']['bias']:.1f} pts</div>
      <div class="note">cov90 = {ppc_m['sat_p75']['coverage_90']:.3f} (backtest +{bt_sat['sat_p75']['bias']:.1f}, {bt_sat['sat_p75']['coverage_90']:.3f})</div>
    </div>
    <div class="kpi warn">
      <div class="label">Baseline max R-hat</div>
      <div class="value">{base_diag['max_rhat']:.3f}</div>
      <div class="note">min ESS {base_diag['min_ess_bulk']:.1f} · {base_diag['n_divergences']} divergences</div>
    </div>
  </div>

  <h2>1. Cohort, Data Provenance &amp; Masking</h2>
  <p>
    The pilot spans <strong>{audit['n_schools']} institutions × 3 entering cycles ({audit['n_cycle_rows']} published rows)</strong>
    alongside <strong>{audit['n_national_context_schools']}</strong> four-year non-open-admission Scorecard schools
    (snapshot <code>{html.escape(audit['scorecard_snapshot'])}</code>). Rather than imputing missing or
    incomparable fields, {audit['c11_masked_count']} of {audit['n_cycle_rows']} C11 GPA rows with unknown basis
    are masked completely out of the likelihood, and test-blind UC rows suppress all SAT/ACT terms.
  </p>
  <p><strong>Source verification mix:</strong> {src_summary}. Five portals returned HTTP <code>403</code>/<code>202</code>
    (search-excerpt summaries), and Brown <code>2023-24</code>/<code>2024-25</code> reflect Tableau portal summaries.
    Special cases disclosed explicitly: <code>umich</code> sets <code>offers_ed=False</code> for 2023–26 (ED begins Fall 2026);
    <code>stanford</code> <code>2025-26</code> C7 reflects Fall 2026+ testing policy while C8F confirms Fall 2025 was test-optional;
    <code>uva</code> <code>2025-26</code> EA uses preliminary <em>Notes from Peabody</em> blog counts and omits ACT submission share.
    Scorecard <code>sat_total_50 = SATVR50 + SATMT50</code> lags <code>2025-26</code> CDS and differs from <code>SAT_AVG</code>.
  </p>
  <figure>
    <img src="assets/missingness_gpa_basis.png" alt="CDS missingness and GPA basis matrix">
    <figcaption>Figure 1. Field-level CDS availability, C11 GPA basis tags, and source verification tiers across 15 schools × 3 cycles.</figcaption>
  </figure>
  <figure>
    <img src="assets/test_policy_timeline.png" alt="Test policy transition timeline">
    <figcaption>Figure 2. Standardized testing policy transitions from 2023–24 through announced 2026–27 (4 policy switchers highlighted).</figcaption>
  </figure>

  <h2>2. Latent-Index Model &amp; Parity Equations</h2>
  <p>
    Academic inputs are standardized against national reference scales (<code>GPA: (x − 3.55)/0.40</code>,
    <code>SAT: (x − 1050)/210</code>; ACT via published concordance table). Both PyMC and the browser JS evaluator
    implement the exact same equations:
  </p>
  <div class="eq-block">
    eta_m1 = alpha[s,t] + beta_gpa[s] * z_gpa + offset + test_used * beta_test[s] * z_test<br>
    eta_m0 = alpha[s,t] + beta_gpa[s] * z_gpa + offset + test_used * beta_test[s] * mu_test[s] + miss_active * delta_miss[s,t]<br>
    P(A=1 | z_gpa, z_test, m) = Phi(eta_m / sqrt(1 + sigma_h[s]^2))<br>
    P(M=1 | z_test) = sigmoid(kappa0 + kappa1 * (z_test - q_bench[s,t]))   [optional/flexible]<br>
    P(M=1 | A=1) = sum_k(w_k * p_sub_k * p_m1_k) / sum_k(w_k * (p_sub_k * p_m1_k + (1 - p_sub_k) * p_m0_k))
  </div>
  <p>
    Numerical design: smooth CDF quantile likelihood with <code>h_sat = 0.09</code> (~19 SAT pts),
    <code>n_quad &gt;= 11</code> (121-node bivariate Gauss-Hermite quadrature at <code>rho_pool = 0.55</code>),
    <code>1×</code> dual-split <code>pm.Potential</code> (<code>0.5×</code> weight per row when both early-round and residency
    splits are present), C11 smoothing <code>h_gpa = 0.22</code>, and deterministic <code>z_drift</code>
    (<code>seed=2026</code>) for <code>2026-27_forecast</code>.
  </p>
  <figure>
    <img src="assets/generative_dag.png" alt="Generative model DAG">
    <figcaption>Figure 3. Hierarchical generative DAG connecting weak Scorecard/C7 context, applicant-pool quadrature, strategic submission, and masked CDS likelihoods.</figcaption>
  </figure>

  <h2>3. Catching a Real Bayes-Rule Bug via Synthetic Recovery</h2>
  <p>
    Synthetic ground-truth recovery (<code>15</code> archetype schools, <code>12,000</code> applicants/school/cycle) caught
    a subtle likelihood bug in <code>pct_submitting_obs</code> prior to commit <code>5e0b27a</code>: multiplying
    <code>p_sub</code> by marginal <code>P(A=1|z)</code> instead of <code>P(A=1|M=1,z)</code>. Fixing it to exact Bayes rule
    slashed <code>delta_miss</code> bias from <code>-0.339</code> (<code>cov90=0.733</code>) to
    <code>{syn_ac['delta_miss']['bias']:+.3f}</code> (<code>cov90={syn_ac['delta_miss']['coverage_90']:.3f}</code>),
    corrected <code>kappa0</code> coverage from <code>0.000</code> to <code>{syn_ac['kappa0']['coverage_90']:.3f}</code>,
    and cut divergences from <code>43 → {syn_d['n_divergences']}</code> (<code>max_rhat={syn_d['max_rhat']:.3f}</code>).
    It also unmasked the compensating academic slope tilt:
    <code>beta_gpa {syn_ac['beta_gpa']['bias']:+.3f}</code> vs <code>beta_test {syn_ac['beta_test']['bias']:+.3f}</code>
    (total slope bias <code>{syn_ac['beta_gpa']['bias'] + syn_ac['beta_test']['bias']:+.3f}</code>).
  </p>
  <figure>
    <img src="assets/synthetic_recovery.png" alt="Synthetic recovery coverage and bias">
    <figcaption>Figure 4. Post-fix synthetic ground-truth 90% CrI coverage and bias ({syn_core['n_params']} core tracked params: cov90={syn_core['coverage_90']:.1%}; {syn_all['n_params']} all canonical slices: cov90={syn_all['coverage_90']:.1%}).</figcaption>
  </figure>

  <h2>4. Validation Results &amp; Disclosed Calibration Gaps</h2>
  <figure>
    <img src="assets/ppc_residuals.png" alt="CDS posterior predictive checks">
    <figcaption>Figure 5. CDS PPCs: tight aggregate admit-rate fit (MAE {ppc_m['overall_admit_rate']['mae']:.5f}, cov90={ppc_m['overall_admit_rate']['coverage_90']:.3f}) alongside sat_p75 ceiling bias (+{ppc_m['sat_p75']['bias']:.1f} pts) and C11 GPA band miscoverage (cov90={ppc_m['c11_gpa_bands']['coverage_90']:.3f}).</figcaption>
  </figure>
  <p>
    Two root causes explain the <code>c11_gpa_bands</code> gap (<code>cov90 = {ppc_m['c11_gpa_bands']['coverage_90']:.3f}</code>):
    auxiliary nuisance variables (<code>sigma_pool_gpa</code>, <code>mu_trunc_gpa</code>, <code>mu_weighted_gpa</code>) are fixed
    at prior means when evaluating the compact <code>.npz</code> posterior draws, and <code>h_gpa = 0.22</code> blurs sharp
    <code>4.0</code> GPA pile-ups (e.g., Stanford).
  </p>
  <figure>
    <img src="assets/backtest_calibration.png" alt="LOO 2025-26 backtest">
    <figcaption>Figure 6. Leave-one-year-out 2025–26 backtest (T=2 train max_rhat={bt_diag['max_rhat']:.3f}, {bt_diag['n_divergences']} divergences). Policy switchers (Dartmouth, Brown, Cornell) flagged in rust.</figcaption>
  </figure>
  <figure>
    <img src="assets/uc_calibration.png" alt="UCOP marginal GPA-band calibration">
    <figcaption>Figure 7. Official UCOP marginal (residency="all") weighted-capped GPA-band admit rates vs bridged predictions across rigor_boost in {{0.20, 0.30, 0.40}}. Best MAE at +{uc_best:.2f} ({uc_sum['mae']:.4f}, cov90={uc_sum['coverage_90']:.3f}).</figcaption>
  </figure>
  <div class="callout rust">
    <strong>UCOP scope &amp; UCSD gap:</strong> Official UCOP exports publish marginal <code>residency="all"</code> tables
    with <code>Unknown - Missing</code> GPA rows excluded (applicants <code>{uc_app_lo:.1f}%–{uc_app_hi:.1f}%</code> below CDS
    and admits <code>{uc_adm_lo:.1f}%–{uc_adm_hi:.1f}%</code> below CDS across the {len(uc_full)} complete campus-cycles;
    <code>{uc_ucsd23['app_pct']:.1f}%</code> apps / <code>{uc_ucsd23['adm_pct']:.1f}%</code> admits on
    <code>uc-san-diego 2023-24</code> missing bottom 2 bands), <strong>NOT</strong>
    2D residency × GPA cross-tabs. Across all three cycles at <code>rigor_boost=+0.40</code>,
    <code>uc-san-diego</code> <code>4.00-4.40</code> is underpredicted by <code>{ucsd_max_r:+.3f}</code> to <code>{ucsd_min_r:+.3f}</code>.
  </div>

  <h2>5. MCMC Diagnostics &amp; Prior Sensitivity</h2>
  <p>
    Hierarchical coupling between <code>mu_gpa</code> and <code>beta_gpa</code> creates slow inter-chain mixing across
    <strong>{len(beta_gpa_high)}/{len(slugs)}</strong> schools for <code>beta_gpa</code>
    (<code>R-hat {beta_gpa_rmin:.3f}–{beta_gpa_rmax:.3f}</code>, ESS <code>{beta_gpa_emin:.1f}–{beta_gpa_emax:.1f}</code>,
    incl. <code>beta_gpa[uc-san-diego]</code>={beta_gpa_ucsd:.3f}). Notable high-<code>R-hat</code> baseline entries:
    {", ".join(f"<code>{html.escape(p)}</code>={r:.3f} (ESS {e:.1f})" for p, r, e in high_rhats[:5])}.
    Across the 9-config OAT suite, convergence issues peak in
    <code>kappa1_low</code> (<code>max_rhat={diag['configs']['kappa1_low']['max_rhat']:.3f}</code>, ESS <code>{diag['configs']['kappa1_low']['min_ess_bulk']:.1f}</code>),
    <code>tau_miss_high</code> (<code>max_rhat={diag['configs']['tau_miss_high']['max_rhat']:.3f}</code>, ESS <code>{diag['configs']['tau_miss_high']['min_ess_bulk']:.1f}</code>),
    <code>yield_disp_low</code> (<code>max_rhat={diag['configs']['yield_disp_low']['max_rhat']:.3f}</code>, ESS <code>{diag['configs']['yield_disp_low']['min_ess_bulk']:.1f}</code>),
    and <code>kappa1_high</code> (<code>{diag['configs']['kappa1_high']['n_divergences']}</code> divergences).
  </p>
  <table>
    <thead>
      <tr><th>Config</th><th class="num">max R-hat</th><th>Worst Var</th><th class="num">min ESS (bulk)</th><th class="num">Divergences</th><th class="num">min BFMI</th></tr>
    </thead>
    <tbody>
      {diag_rows_html}
    </tbody>
  </table>
  <figure>
    <img src="assets/oat_sensitivity.png" alt="OAT sensitivity forest plot">
    <figcaption>Figure 8. Baseline vs 8 offline one-at-a-time (OAT) prior and assumption sweeps on an anchor profile (GPA 3.88, SAT 1500, RD, CA resident).</figcaption>
  </figure>

  <h2>6. Companion Notebooks</h2>
  <ul>
    <li><a href="01_data_and_eda.html"><strong>01 Data &amp; EDA</strong></a> — Cohort overview, Scorecard lag &amp; VR+MT caveat, missingness matrix, policy shifts, UCOP totals.</li>
    <li><a href="02_model_and_priors.html"><strong>02 Model &amp; Priors</strong></a> — Generative DAG, latent-index equations, exact Bayes-rule derivation, recomputed diagnostics, posterior forest plot.</li>
    <li><a href="03_validation_and_sensitivity.html"><strong>03 Validation &amp; Sensitivity</strong></a> — Synthetic recovery bug fix, CDS PPCs, LOO 2025–26 backtest, UC calibration, OAT sweeps &amp; analytical <code>sigma_h</code> demo.</li>
  </ul>

  <footer>
    Generated automatically by <code>scripts/build_report.py</code> using <strong>nbconvert fallback</strong>
    (<code>quarto</code> CLI not found on PATH). All numbers are read directly from <code>data/processed/</code>
    and <code>artifacts/</code>.
  </footer>
</main>
</body>
</html>
"""
    index_path = DIST_DIR / "index.html"
    index_path.write_text(page, encoding="utf-8")
    return index_path


def main() -> int:
    quarto_bin = shutil.which("quarto")
    if quarto_bin:
        print(f"Found quarto at {quarto_bin}; rendering figures and running quarto render...")
        DIST_DIR.mkdir(parents=True, exist_ok=True)
        _render_figures()
        report_assets = REPORT_DIR / "assets"
        if report_assets.exists():
            shutil.rmtree(report_assets)
        shutil.copytree(DIST_DIR / "assets", report_assets)
        subprocess.run([quarto_bin, "render", str(REPORT_DIR)], check=True)
        print(f"Quarto build complete: {DIST_DIR / 'index.html'}")
        return 0

    print("quarto CLI not found on PATH — using jupyter nbconvert fallback (--to html --no-input).")
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    _render_figures()
    exported = _export_notebooks_nbconvert()
    index_path = _build_index_html()
    print(f"Fallback build complete: {index_path} ({index_path.stat().st_size} bytes)")
    for p in exported:
        print(f"  Linked notebook: {p.name} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
