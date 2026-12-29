# Design Specification: Hierarchical Bayesian College Acceptance Estimator

**Date:** 2026-12-28  
**Project Folder (once approved):** `<repo-root>/college-odds-bayesian/`  
**Status:** Ready for user approval (updated to static editorial web page)

---

## 1. Intent & Why

Build a standout **data science and statistical modeling portfolio project** presented as a **static editorial web page** (in the spirit of *The Pudding*, *Distill.pub*, or *NYT Upshot*) that estimates U.S. undergraduate admissions probabilities honestly from **public aggregate data**—no fake labels, no scraped self-reports, and no false precision like `"27.4% chance"`.

The statistical centerpiece is **aggregate-to-individual Bayesian inference**: recovering plausible school-level admission curves and uncertainty intervals from marginal distributions published in the **Common Data Set (CDS)** and U.S. Department of Education **College Scorecard** bulk datasets, while accounting for real-world quirks (test-optional selection bias, mixed GPA reporting scales, missing CDS sections, Early Decision vs. Regular Decision, residency splits, enrolled-vs-admitted yield drift, and unobserved holistic variance).

A reviewer should be able to:
1. Open one fast, zero-login **scrolling interactive web page** and play with the estimator, counterfactuals, sensitivity sweeps, and validation visuals in under 30 seconds.
2. Read the deeper **Quarto/HTML methodology report** and executed **Jupyter notebooks** detailing the full math, priors, diagnostics, and limitations.
3. Inspect a clean, reproducible **Python (`PyMC` + `ArviZ`)** repository with automated Python + JS-parity tests and auditable data provenance.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
* **Defensible statistical inference:** Estimate $P(\text{admit} \mid \text{GPA}, \text{test score / omitted}, \text{round}, \text{residency}, \text{school})$ as a full **posterior predictive distribution** (median + 50%/90% credible intervals + Reach/Target/Safety tier probabilities).
* **v1 Exit Criterion (Verified 15-School Pilot, Expandable to 50):** Deliver the complete schema, pipeline, hierarchical `PyMC` model, 4-part validation suite, notebooks/report, and interactive static web page end-to-end on a **verified 15-school pilot cohort** spanning every admissions archetype (test-required, test-optional, test-blind UC, ED private, REA/SCEA private, public flagships) across **3 recent post-2023 cycles** (`2023–24`, `2024–25`, and `2025–26` where published), designed so expanding `data/raw/cds/` to 50 recognizable U.S. colleges requires zero code changes.
* **Keyless, reproducible federal ingestion:** Use official U.S. Dept. of Education **keyless bulk College Scorecard CSV downloads** (no API key setup, zero rate limits) for both the target cohort and ~1,500+ national 4-year non-open-admission context schools.
* **Rigorous 4-part validation:** Prove credibility despite lacking individual-level training labels via (1) synthetic ground-truth recovery, (2) CDS marginal posterior predictive checks (PPCs), (3) leave-one-year-out temporal backtesting, and (4) external calibration against official UC GPA-band/residency admissions tables.
* **Cohesive editorial web page:** One responsive, static scrolling web page (`web/`) backed purely by precomputed offline `PyMC` posterior draws exported as compact JSON/binary artifacts—instant load, zero backend server, free hosting on GitHub Pages or Vercel.

### Non-Goals
* Building a dashboard-style web app, multi-tab admin shell, Streamlit app, or SaaS wrapper.
* User accounts, login, database persistence, or saving PII.
* Scraping/modeling crowdsourced Reddit/College Confidential outcomes or third-party aggregator sites.
* Automated scraping of arbitrary PDF layouts across 1,000+ universities.
* Modeling major-specific admit rates (e.g., CS vs. Humanities), essays, recommendations, extracurricular quality, or hooks (legacy, recruited athlete, first-gen) as fitted point parameters—those remain inside the explicit unobserved holistic variance term.
* Pre-2023 historical forecasting (post-2023 landscape only).

### Anti-Goals (Failure even if it technically runs)
* Looking like a generic AI dashboard or multi-tab SaaS app rather than a crafted editorial data story.
* Presenting narrow, overconfident point probabilities (e.g., `"14.2%"`) without credible intervals or holistic-noise caveats.
* Silently dropping, zero-filling, or misclassifying missing or mixed-basis CDS fields (e.g., treating weighted `C11` GPA tables as unweighted 4.0).
* Comparing raw unweighted 4.0 GPA inputs directly against UC's official **weighted, capped UC GPA** validation tables without an explicit scale bridge and sensitivity range.
* Mixing mismatched academic cycles silently (IPEDS/Scorecard lags CDS by ~1–2 years in some variables).
* Presenting ED vs. RD or Submit vs. Test-Optional counterfactual diffs as guaranteed causal boosts.
* Divergent predictions between the Python NumPy posterior evaluator and the browser JS evaluator.

---

## 3. Constraints & Environment Realities

* **OS & Runtime:** Windows, **Python 3.12.10**, **Git 2.56.1**, **Node.js v26.14.0**, **npm 11.21.3** installed. `uv`, `conda`, `pnpm`, and `quarto` CLI are **not currently installed** (use `python -m venv` + `pip` and `npm`; document Quarto CLI installation and include a pure-Python `jupyter nbconvert` HTML fallback script).
* **PyMC on Windows:** PyTensor C-compiler setup can be finicky on bare Windows pip installs; verify sampling backend/speed early during implementation (e.g., C/MinGW vs. NumPyro/JAX/Numba backend inside `PyMC`) and pin verified versions in `pyproject.toml`.
* **Keyless Bulk Scorecard Data:** Download official College Scorecard bulk CSV archives directly from `ed.gov` (cache selected columns into `data/raw/scorecard/` with SHA-256 checksum, download URL, and date; do not commit multi-hundred-MB raw zips to Git).
* **Data Access & Provenance:** Every curated CDS row records primary institutional `source_url`, `source_type`, `cycle_year`, `verified_date`, and `notes`. Respect site ToS; zero scraping of paywalled or anti-bot-gated sites. Zero fabricated/guessed cells—mark unavailable data `NA`.
* **Static Hosting & Browser Budget:** Must deploy cleanly as pure static files on GitHub Pages or Vercel with zero API keys, zero backend server, and compact exported posterior payloads (target **< 2 MB gzipped** for the 15-school pilot baseline + OAT sweeps so the page loads quickly on mobile and desktop).
* **Privacy:** All interactive math runs locally in the visitor's browser—zero data leaves the client.

---

## 4. Approaches Considered

### Data Strategy & v1 Scope
| Approach | Tradeoff | Decision |
| :--- | :--- | :--- |
| **Hybrid: Keyless Bulk Scorecard CSV + verified CDS (15-school pilot → expandable to 50)** | Real GPA bands, ED/EA/RD splits, test-submission %, zero API setup, zero fake labels, realistic v1 scope that completes cleanly end-to-end. | **Selected** |
| All 50 schools × 3 cycles (~150 CDS records) before v1 completion | Larger catalog immediately, but curation bottleneck dominates schedule before model/page prove out. | Deferred to post-v1 expansion |
| Scorecard REST API | Needs `api.data.gov` key and paginates/throttles for 1,500+ national context schools. | Rejected |
| Crowdsourced outcome data (Reddit/Kaggle) | Enables ROC/Brier metrics, but severe self-selection bias and ToS/verification risks. | Rejected |

### Modeling Paradigm
| Approach | Tradeoff | Decision |
| :--- | :--- | :--- |
| **Hierarchical Bayesian / moment-matching latent-index model (`PyMC` + `ArviZ`)** | Directly addresses aggregate-to-individual inference, pools across schools, handles missing CDS fields cleanly, outputs calibrated credible intervals & rich PPCs. | **Selected** |
| Empirical Bayes logistic baseline + literature effect sizes | Simpler, weaker connection to published CDS marginals and less rigorous DS storytelling. | Rejected |
| Maximum-entropy / raking (IPF) | Transparent discrete tables, coarse at tails, harder to pool hierarchically. | Rejected |

### Deliverable Format
| Approach | Tradeoff | Decision |
| :--- | :--- | :--- |
| **Python `PyMC` repo + executed notebooks + companion Quarto report + custom static editorial web page (`web/`)** | Instant zero-server editorial reading experience (*Pudding*/*Upshot* style) with inline interactive estimator, plus full statistical rigor in Python/notebooks. | **Selected** |
| Streamlit dashboard app | All-Python, but looks/feels like an app dashboard with cold starts rather than a crafted web page. | Rejected |
| Unified Quarto + Observable JS page | Single Python-native build, less typographic/layout freedom for bespoke editorial storytelling. | Rejected |
| Read-only Quarto/HTML case study | Zero JS complexity, loses hands-on interactive exploration. | Rejected |

---

## 5. Architecture & Technical Design

### 5.1 Repository Layout
```text
college-odds-bayesian/
├── pyproject.toml                  # Python dependencies & tooling config
├── README.md                       # Overview, quickstart, pilot-to-50 expansion guide, screenshots
├── data/
│   ├── raw/
│   │   ├── scorecard/              # Bulk Scorecard CSV metadata + filtered national/cohort CSVs
│   │   ├── cds/                    # schools_registry.csv + per-school YAML/CSV (3 cycles, source URLs)
│   │   └── uc_validation/          # Official UC Info Center GPA-band / residency tables (+ scale metadata)
│   ├── schemas/                    # Pydantic schema definitions (CDS, Scorecard, UC validation)
│   └── processed/                  # Validated parquet/CSV modeling tables + data audit report
├── src/college_odds/
│   ├── data/                       # Bulk Scorecard loader, CDS validator, cycle alignment, UC loader
│   ├── model/                      # PyMC latent-index model, priors, test-optional mechanism, PPCs
│   ├── validation/                 # Synthetic recovery, LOO-year backtest, UC validation, monotonicity tests
│   ├── inference/                  # Vectorized NumPy posterior evaluation + web JSON export
│   └── viz/                        # Shared Matplotlib/ArviZ static figure helpers (notebooks/report)
├── scripts/
│   ├── fetch_scorecard.py          # Reproducible keyless bulk CSV fetch/filter + checksum
│   ├── build_dataset.py            # Validate & merge Scorecard + CDS + missingness/gpa_basis flags
│   ├── fit_model.py                # Offline PyMC baseline + OAT sweeps -> artifacts/ + web/public/data/
│   └── run_validation.py           # Runs 4-part validation suite -> artifacts/ + web/public/data/
├── artifacts/                      # Full Python posterior draws (.npz), PPCs, validation JSON
├── notebooks/                      # 01_data_and_eda, 02_model_and_priors, 03_validation_and_sensitivity
├── report/                         # Companion Quarto project (.qmd -> static HTML) + nbconvert fallback
├── web/                            # Standalone static editorial web page (Vite + lean JS/TS, deploys free)
│   ├── public/data/                # Compact exported JSON/metadata (no secrets, zero backend)
│   └── src/                        # Prose sections, client-side probit/posterior engine, charts, styles
└── tests/                          # Pytest suites + Python↔JS numerical parity fixture tests
```

### 5.2 College Cohort & Data Schema
* **v1 Verified Pilot Cohort (15 schools, expandable to 50):** Curate 15 recognizable U.S. universities covering every policy/reporting archetype—exact roster finalized by builder (e.g., 3–4 test-required/reinstated privates such as MIT, Yale/Brown/Dartmouth, Georgetown; 3–4 test-optional ED/REA privates such as Columbia/Cornell/Northwestern/NYU/UChicago/Vanderbilt; 3 test-blind UC campuses such as UC Berkeley, UCLA, UC San Diego; 3–4 public flagships with residency splits such as Michigan, UVA, UT Austin, Georgia Tech; 1–2 top LACs such as Williams/Amherst/Swarthmore). All expansion to 50 uses the exact same `schools_registry.csv` + per-school YAML/CSV format and re-runs the scripts to regenerate `web/public/data/`.
* **National Context Table (My call):** `fetch_scorecard.py` filters ~1,500+ 4-year non-open-admission U.S. institutions from the bulk Scorecard CSV to inform weak empirical hyperpriors on admit-rate vs. SAT-score relationships at higher acceptance rates (compensating for selectivity skew in the recognizable top-school cohort).
* **3 Recent Cycles:** `2023–24`, `2024–25`, and `2025–26` (explicit `NA` if a school hasn't published a given cycle yet; never silently backfill). Record Scorecard-vs-CDS cycle lag explicitly in a mapping table.
* **CDS Fields Captured (per school-cycle):**
  * `C1`: applied, admitted, enrolled totals
  * `C21` / official releases: `ed1_applied`, `ed1_admitted`, `ed2_applied`, `ed2_admitted` (stored separately in raw schema; collapsed to `ED` in primary model); `ea_applied`, `ea_admitted` (only when officially published, else `NA`); `round_policy` flags (`offers_ed`, `offers_ea`, `is_restrictive_ea`)
  * Residency splits: in-state / out-of-state / international applied & admitted where reported (mostly public flagships; `NA` elsewhere)
  * `C9`: SAT/ACT 25th, 50th, 75th percentiles + `% submitting SAT` and `% submitting ACT`
  * `C11`: GPA band proportions + `% reporting GPA`
  * **`gpa_basis` metadata (My call):** Classify each school-cycle's `C11` distribution as `unweighted_4.0`, `weighted_recalculated`, `truncated_4.0`, or `unknown` (cross-checked against `C12` average GPA and CDS footnotes), plus `gpa_basis_note`.
  * `test_policy`: `required`, `optional`, `blind`, or `flexible` (per cycle, capturing 2024–2026 reinstatements and announced `2026–27` policy flags for forecast mode)
  * `C7`: factor importance ratings (contextual explanation + weak prior anchor for holistic variance $\sigma_{h,s}$)
  * Provenance: `source_url`, `source_type`, `verified_date`, `notes`
* **Schema Assertions:** Pydantic validates bounds, SAT `25th ≤ 50th ≤ 75th`, probabilities summing to `1 ± tol`, ED admits ≤ total admits, and explicit `NA` handling for missing sections.

### 5.3 Statistical Model Design (`PyMC` + `ArviZ`)

#### Latent-Index Formulation
For student $i$ applying to school $s$ in cycle $t$, round $r \in \{\text{RD}, \text{EA\_or\_REA}, \text{ED}\}$, and residency $g \in \{\text{in-state}, \text{out-of-state}, \text{international}\}$:

$$
\eta_{i,s,t} = \alpha_{s,t} + \beta^{\text{GPA}}_s \, z^{\text{GPA}}_i + \beta^{\text{TEST}}_s \, z^{\text{TEST}}_i \cdot m_{i,s,t} + \delta^{\text{miss}}_{s,t} \cdot (1 - m_{i,s,t}) + \gamma_{s,r} + \rho_{s,g}
$$

$$
P(\text{admit}_{i,s,t} = 1) = \Phi\!\left(\frac{\eta_{i,s,t}}{\sqrt{1 + \sigma_{h,s}^2}}\right)
$$

* **Reference scale & applicant-pool structure (My call):**
  * Standardize $z^{\text{GPA}}$ on the unweighted 4.0 scale and $z^{\text{TEST}}$ on the College Board SAT national concordance scale (ACT mapped via official concordance tables).
  * Model each school's latent applicant pool as a bivariate Gaussian $(\mu^{\text{GPA}}_s, \mu^{\text{TEST}}_s, \sigma^{\text{GPA}}_{\text{pool}}, \sigma^{\text{TEST}}_{\text{pool}}, \rho_{\text{pool}})$ with **hierarchical school-specific mean priors** anchored weakly to Scorecard selectivity/SAT and national test-taker norms (avoiding distortion from a single global pool).
  * Keep pool shape shared across rounds/residency to preserve identifiability—explicitly documenting that estimated $\gamma_{s,r}$ (ED/EA) and $\rho_{s,g}$ (residency) reflect **conditional associations including unobserved pool shifts**, not pure causal effects.
* **Round representation (My call):**
  * Primary model uses `r ∈ {RD, EA_or_REA, ED}` (`ed1`/`ed2` collapsed into `ED`; `REA/SCEA` flagged in metadata/page as `EA (Restrictive)` and pooled into `EA_or_REA`).
  * When a school offers `EA` without publishing separate EA counts, `γ_EA` shrinks to the hierarchical pooled distribution with an explicit `"pooled (unreported)"` badge and wide interval.
* **Test-optional submission rule & $\delta^{\text{miss}}$ (My call):**
  * `m = 0` forced under `blind`; `m = 1` forced under `required`.
  * Under `optional`, model strategic score-sending relative to each school's published score benchmark $q_s$: $\operatorname{logit} P(m=1 \mid z^{\text{TEST}}, s) = \kappa_0 + \kappa_1 (z^{\text{TEST}} - q_s)$, jointly constrained by CDS `C9` `% submitting` and submitted score quartiles.
  * Weakly informative hierarchical prior $\delta^{\text{miss}}_{s,t} \sim \mathcal{N}(\mu_{\text{miss}}, \tau_{\text{miss}})$ centered at `0` (informed lightly by policy-switching schools and `C11` GPA bands), with an explicit non-causal/unidentified caveat in the counterfactual section AND $\tau_{\text{miss}}$ exposed in the sensitivity explorer.
* **CDS `C11` GPA basis handling (My call):**
  * `unweighted_4.0` enters directly; `truncated_4.0` accounts for top-band censoring at 4.0; `weighted_recalculated` adds a hierarchical positive shift + extra observation dispersion; `unknown` is excluded/masked from the `C11` likelihood with a visible badge.
* **Aggregate Likelihood (Moment-Matching):**
  * Integrate $P(\text{admit})$ over each school's latent applicant pool via deterministic quadrature/fixed grid inside PyTensor (avoiding Monte Carlo noise inside NUTS gradients).
  * Overall & reported round/residency admit counts: overdispersed **Beta-Binomial** likelihood (skipped cleanly when `NA`).
  * Conditional enrolled SAT/ACT 25th/50th/75th quantiles (`m = 1`): Normal quantile likelihoods with calibrated dispersion absorbing finite-sample + **enrolled-vs-admitted yield drift**.
  * Enrolled GPA band proportions (`C11`): **Dirichlet-Multinomial** (soft-count) likelihood when compatible `gpa_basis` and non-`NA`.
  * Submitted-score fraction (`C9`): Beta-Binomial / Beta likelihood jointly constraining $(\kappa_0, \kappa_1)$.
* **Holistic Variance $\sigma_{h,s}$ & Cycle Drift:**
  * $\sigma_{h,s}$ represents unobserved essays, ECs, recommendations, hooks, and major selectivity, informed weakly by CDS `C7` ratings.
  * $\alpha_{s,t}$ uses a hierarchical random-walk drift across `2023–24 → 2024–25 → 2025–26`, enabling a principled `2026–27` one-step forecast with expanded drift variance.
* **Offline Export & Sensitivity Sweeps (My call):**
  * `scripts/fit_model.py` runs `PyMC` NUTS (auditing `R-hat`, `ESS`, divergences, BFMI) for the baseline fit **plus One-At-A-Time (OAT) sensitivity sweeps** (1 baseline + 2 values each for `ρ_pool`, test-optional sharpness `κ_1`, `δ_miss` prior width `τ_miss`, and yield-gap dispersion = **9 fits total**). Holistic variance multiplier `σ_h` rescales analytically at query time in both NumPy and browser JS (zero extra MCMC fits).
  * Exports full draws to `artifacts/*.npz` AND thinned/rounded compact payloads (e.g., 500–1,000 draws per parameter, float rounded to 4 decimals) to `web/public/data/` targeting **< 2 MB gzipped**.
* **Python ↔ JS Numerical Parity Invariant:** Generate fixture test vectors from the Python NumPy evaluator and assert via automated test that the browser JS `probit` / posterior quantile engine matches within `1e-4` across all archetypes (test-required, test-optional submit/omit, test-blind, ED/EA/RD, in-state/out-of-state/international, `σ_h` rescaling).

### 5.4 Four-Part Validation Suite (`scripts/run_validation.py`)
1. **Synthetic Ground-Truth Recovery:** Simulate a 15-school applicant population with known true parameters, aggregate into synthetic CDS-style marginals (missingness, mixed `gpa_basis`, test-optional withholding, yield drift), fit the exact `PyMC` model, and report parameter bias & 90% credible-interval coverage.
2. **CDS Posterior Predictive Checks (PPCs):** Compare posterior predictive admit rates, ED/RD splits, residency splits, SAT/ACT quartiles, `% submitting`, and `C11` GPA bands against observed CDS figures; highlight worst residuals transparently.
3. **Leave-One-Year-Out Temporal Backtest:** Fit on `{2023–24, 2024–25}` and forecast held-out `2025–26` (latest available cycle per school), reporting MAE, RMSE, and 50%/90% interval coverage (separately flagging policy-switching schools).
4. **Official UC GPA-Band & Residency Validation:** Validate UC campuses in the pilot against official UC Information Center tables of **admit rates by GPA band and residency**. Explicitly bridge unweighted 4.0 GPA inputs to UC's **weighted, capped 10th–11th A–G GPA scale** across a realistic rigor-boost range (e.g., `+0.20` to `+0.40`, capped appropriately) and show calibration curves across all 3 residencies.

### 5.5 Companion Notebooks & Technical Report
* **Executed Notebooks (`notebooks/`):**
  1. `01_data_and_eda.ipynb` — pilot coverage, missingness & `gpa_basis` heatmap, Scorecard-vs-CDS lag audit, 2023–2026 policy shifts.
  2. `02_model_and_priors.ipynb` — generative DAG, equations, prior predictive checks, NUTS diagnostics (`R-hat`, rank plots, divergences, BFMI).
  3. `03_validation_and_sensitivity.ipynb` — synthetic recovery, PPC residuals, temporal backtest, UC calibration curves, OAT sensitivity plots.
* **Companion Quarto Report (`report/`):** Full archival technical report (PDF/HTML ready). Because `quarto` CLI is absent on this machine, include installation docs and an executable `nbconvert --to html` fallback script.

### 5.6 Static Editorial Web Page (`web/`)
One cohesive, responsive **scrolling editorial web page** (*Pudding.cool* / *NYT Upshot* feel—NOT a dashboard or tabbed app shell!), running 100% client-side on `web/public/data/`:

1. **Opening Hero & Live Estimator:** Concise editorial headline, 2–3 sentence hook explaining *why* probability ranges beat fake exact numbers, paired immediately with compact inline profile controls (unweighted 4.0 GPA, SAT/ACT or omit/test-optional, `RD` / `EA` / `ED`, home state & residency, cycle selector defaulting to **latest verified cycle per school** with optional `2026–27 projected` toggle) (My call) driving a crisp 15-school interval dot/whisker chart (median, 50%/90% CI, Reach/Target/Safety, policy & data-basis badges).
2. **Why Most College Calculators Lie (Data Story):** Short narrative with a visual cohort overview (test-policy shifts across 2023–2026, CDS missingness & `gpa_basis` matrix, Scorecard lag).
3. **Inside the Model & Counterfactuals (Explorable Math):** Plain-English walkthrough of the latent-index equation (with clean rendered formula), hierarchical pooling, and strategic test-optional submission—paired directly with an inline **Counterfactual Explorer** comparing posterior difference distributions for **ED vs. RD** (where offered) and **Submit score vs. Test-optional** (disabled/explained for test-required & test-blind schools). Prominent non-causal caveats directly beside the charts.
4. **What the Data Can't Identify (Sensitivity Section):** Interactive holistic variance multiplier $\sigma_h$ slider + single-axis **OAT sweep** toggles (`ρ_pool`, test-optional sharpness `κ_1`, `δ_miss` prior width `τ_miss`, yield-gap dispersion) showing intervals expand and contract live against the baseline.
5. **How We Checked Our Work (Validation & Diagnostics):** Crisp charts summarizing all 4 validation suites (synthetic recovery coverage, CDS PPC residual plot, leave-one-year-out backtest, official UC GPA-band/residency calibration curves) with links to the full notebooks and technical report.
6. **Data Sources, Limitations & Roadmap to 50:** Auditable provenance table linking directly to each school's primary CDS URL, `gpa_basis`, and verified cycle years, plus a short note on dropping in 35 more YAML/CSV records to expand the cohort to 50.

*(When implementing `web/`, build with clean editorial typography, restrained color palette, readable contrast, accessible keyboard/focus states, responsive mobile reflow, and subtle purposeful motion—avoiding generic dashboard chrome or AI boilerplate visuals.)*

---

## 6. Builder Calls Made (Verify While Reading)

1. **School-specific hierarchical applicant pools** weakly anchored to Scorecard/national SAT norms (shared `ρ_pool`, shared pool shape across rounds/residency, documented non-causal caveats).
2. **Relative-to-school strategic test-optional curve** + weakly informative pooled `δ_miss` prior (exposed in Sensitivity section + non-causal caveat in Counterfactuals).
3. **Explicit `gpa_basis` field** (`unweighted_4.0`, `weighted_recalculated`, `truncated_4.0`, `unknown`) handling mixed CDS `C11` reporting scales cleanly.
4. **OAT sensitivity sweeps** (9 offline PyMC fits + exact analytical `σ_h` rescaling in Python & JS) instead of an 81-fit 4D Cartesian grid.
5. **Round mapping:** `r ∈ {RD, EA_or_REA, ED}` (`ed1`/`ed2` collapsed, `REA/SCEA` badged & pooled into `EA_or_REA`, unreported `EA` pooled with explicit badge).
6. **Default cycle in the estimator:** Latest verified fitted cycle per school + optional `2026–27 projected` one-step forecast toggle.
7. **National Scorecard context prior:** Filtering ~1,500+ 4-year non-open-admission schools from the bulk CSV solely to weakly anchor the upper admit-rate curve.
8. **Python ↔ JS parity test:** Automated fixture test verifying the browser JS posterior evaluator matches Python NumPy output within `1e-4`.

---

## 7. What's Left to the Builder

* Exact 15-school pilot roster (covering every archetype in Section 5.2) and exact YAML/CSV column names.
* Exact deterministic quadrature grid size & PyTensor implementation for fast, divergence-free NUTS sampling.
* Exact PyMC backend configuration on Windows (verifying C/Numba/JAX availability and pinning working versions).
* Exact overdispersion & quantile-error hyperparameters validated via prior/posterior predictive checks.
* Exact `web/` tooling (Vite + vanilla JS/TS or lightweight framework, SVG/Canvas/D3/Observable Plot charting), visual art direction, typography, and responsive layout—prioritizing a fast, lean static bundle.
* Exact JSON/Float32 quantization format keeping `web/public/data/` under ~2 MB gzipped.
* Synthetic simulation sample sizes and pytest/JS test runner layout.

---

## 8. Major Risks & Mitigations

| Risk | Mitigation |
| :--- | :--- |
| **CDS PDFs/pages vary in layout or lack latest `2025–26` postings** | Curate the 15-school pilot from official institutional sources with audited URLs; mark unpublished cycles or missing sections explicitly as `NA` rather than inventing numbers. |
| **Non-identifiability causes divergences or falsely tight intervals** | Non-centered parameterizations, prior predictive checks, overdispersed Beta-Binomial likelihoods, synthetic recovery test *before* real-data fitting, and OAT sensitivity sweeps. |
| **Conflating causal boosts with selection in Counterfactual Explorer** | Explicit non-causal caveats directly adjacent to both *ED vs. RD* and *Submit vs. Test-Optional* visuals. |
| **Browser payload bloat from raw posterior draws** | Thin + quantize exported JSON/Float32 draws and use OAT sweeps (not a 4D grid) to keep static payload under ~2 MB gzipped. |
| **Quarto CLI absent on host machine** | Document install step + ship `nbconvert --to html` fallback script for the companion technical report. |
