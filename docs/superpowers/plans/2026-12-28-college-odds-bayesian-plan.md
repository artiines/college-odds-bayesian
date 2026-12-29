# Hierarchical Bayesian College Acceptance Estimator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an end-to-end data science portfolio project delivering a reproducible hierarchical Bayesian admissions model (`PyMC` + `ArviZ`) on a verified 15-school pilot (expandable to 50 via data-only additions), a 4-part validation suite, companion notebooks/report, and a static editorial scrolling web page (`web/`) powered client-side by compact exported posterior draws.

**Architecture:** Python owns ingestion (keyless bulk College Scorecard CSV + verified primary-source CDS YAML + official UC GPA-band tables), schema validation (`Pydantic`), deterministic-quadrature `PyMC` aggregate-likelihood inference (baseline + 8 OAT sensitivity fits), validation, and compact JSON export. A standalone Vite static web page (*Pudding.cool* / *NYT Upshot* style) evaluates posterior quantiles and counterfactuals purely in browser JS from `web/public/data/*.json`, verified against the NumPy evaluator by automated parity tests.

**Tech Stack:** Python 3.12 (`pymc`, `arviz`, `pytensor`, `pydantic`, `pandas`, `numpy`, `scipy`, `matplotlib`, `jupyter`, `nbconvert`, `pytest`), Node.js v26 / npm 11 (`vite`, vanilla ES modules + SVG/D3-scale or hand-crafted SVG charts, `node:test`).

**Spec:** [2026-12-28-college-acceptance-estimator-design.md](../specs/2026-12-28-college-acceptance-estimator-design.md) (mirrored into `college-odds-bayesian/docs/superpowers/` in Task 1).

## Global Constraints

- Project directory: `<repo-root>/college-odds-bayesian/` (Git repo, `python -m venv` + `pip`, `npm` — do not assume `uv`, `conda`, `pnpm`, or `quarto`).
- Runtime floor: Windows, Python `3.12.10`, Git `2.56.1`, Node `v26.14.0`, npm `11.21.3`.
- v1 exit cohort: **15 verified U.S. schools** covering all archetypes (`required`, `optional`, `blind` UC, `ED` private, `REA/SCEA` private, public flagships, top LAC) across 3 post-2023 cycles (`2023-24`, `2024-25`, `2025-26` where published), zero fabricated/guessed numbers, every CDS figure tied to a primary `source_url` or marked `NA`.
- Federal data: keyless official bulk College Scorecard CSV download only (no `api.data.gov` key, no large raw zip committed to Git).
- Model constraints: `r ∈ {RD, EA_or_REA, ED}`; `gpa_basis ∈ {unweighted_4.0, weighted_recalculated, truncated_4.0, unknown}`; `test_policy ∈ {required, optional, blind, flexible}`; 1 baseline + 8 OAT sweeps (2 alternates each for `rho_pool`, `kappa_1`, `tau_miss`, `yield_disp`); exact analytical `sigma_h` rescaling at query time.
- Browser payload budget: `web/public/data/` `< 2 MB` gzipped total (lazy-load OAT JSONs on demand); zero backend, zero secrets, zero live MCMC in browser.
- Cross-language parity: browser JS `evaluatePosterior` must match Python NumPy evaluator within `1e-4` on all parity fixtures.
- Anti-goals: no Streamlit/dashboard tabs, no fake exact point probabilities without 50%/90% credible intervals, no causal claims on ED-vs-RD or Submit-vs-Omit counterfactuals, no raw unweighted-vs-UC-weighted-capped comparisons.

## Review Focus

1. **Boundary/extreme applicant inputs** (`GPA` at `2.0`/`4.0` or out-of-range, `SAT` at `400`/`1600`, `ACT` at `12`/`36`, blank inputs) must clamp cleanly without producing `NaN`, `Infinity`, probabilities outside `[0, 1]`, or inverted quantiles (`q05 > q50 > q95`). *(Tests in Tasks 4, 7, 10.)*
2. **Test-blind and test-required policy overrides** (submitting a score to a test-blind UC must ignore the score and disable/explain the Submit-vs-Omit counterfactual; requesting omit on a test-required school like MIT must reject invalid `m=0` counterfactuals and guide the user). *(Tests in Tasks 5, 7, 10.)*
3. **Unreported `EA` rounds and absent `ED` rounds** (selecting `ED` on a non-ED public like UCLA must fail gracefully / disable in UI; selecting `EA` where offered but unreported in CDS must use the pooled `gamma_EA` distribution with an explicit `"pooled (unreported)"` badge and wider interval, never silently copying `RD`). *(Tests in Tasks 3, 7, 10.)*
4. **Home-state residency routing for publics vs. privates** (changing home state must flip matching public flagships between `in_state` and `out_of_state` while leaving privates unaffected; `international` applies where modeled). *(Tests in Tasks 3, 7, 10.)*
5. **Unpublished `2025-26` CDS cycles & `unknown` `gpa_basis` rows** (schools lacking `2025-26` must report their actual latest verified cycle year in metadata/UI badge rather than mislabeling `2024-25` as `2025-26`; `unknown` `gpa_basis` rows must mask `C11` likelihood cleanly without crashing dataset build or PyMC sampling). *(Tests in Tasks 3, 5, 7.)*

---

## File Structure Map

```text
college-odds-bayesian/
├── pyproject.toml                        # Dependencies, pytest config, package metadata
├── .gitignore                            # Ignore .venv, raw bulk zips, __pycache__, web/node_modules, web/dist
├── README.md                             # Overview, quickstart, pilot-to-50 expansion guide
├── docs/superpowers/{specs,plans}/       # Copies of approved spec & this plan
├── data/
│   ├── raw/scorecard/                    # Download metadata JSON (URL, date, SHA-256) + filtered CSVs
│   ├── raw/cds/schools_registry.csv      # 15-school metadata (unitid, state, control, archetypes)
│   ├── raw/cds/schools/<slug>.yaml       # Per-school 3-cycle CDS records with provenance URLs
│   ├── raw/uc_validation/                # Official UC GPA-band & residency tables + scale JSON
│   └── processed/                        # Validated modeling CSV/Parquet + data_audit.json
├── src/college_odds/
│   ├── __init__.py
│   ├── data/schemas.py                   # Pydantic schemas & invariant validators
│   ├── data/scorecard.py                 # Keyless bulk Scorecard downloader, filter & context builder
│   ├── data/cds_loader.py                # Registry + YAML loader, NA normalization, cycle resolver
│   ├── data/uc_loader.py                 # Official UC validation table loader
│   ├── data/dataset_builder.py           # Merges Scorecard + CDS, flags lag/missingness/audit report
│   ├── model/transforms.py               # ACT->SAT concordance, scaling, quadrature grid, UC bridge
│   ├── model/priors.py                   # Hyperprior configs & OAT sensitivity definitions
│   ├── model/latent_index.py             # PyMC hierarchical aggregate-likelihood model & sampling
│   ├── validation/synthetic.py           # Synthetic applicant population & ground-truth recovery
│   ├── validation/ppc.py                 # CDS marginal posterior predictive checks & residuals
│   ├── validation/backtest.py            # Leave-one-year-out temporal backtest
│   ├── validation/uc_validation.py       # Official UC GPA-band/residency calibration (with scale bridge)
│   ├── inference/evaluator.py            # Vectorized NumPy posterior & counterfactual evaluator
│   ├── inference/exporter.py             # Compact quantized JSON + npz + parity fixture exporter
│   └── viz/figures.py                    # Shared Matplotlib/ArviZ static plotting helpers
├── scripts/
│   ├── fetch_scorecard.py                # Reproducible bulk Scorecard fetch/filter CLI
│   ├── build_dataset.py                  # Validates & builds data/processed/
│   ├── fit_model.py                      # Baseline + 8 OAT PyMC fits -> artifacts/ + web/public/data/
│   ├── run_validation.py                 # Runs all 4 validation suites -> artifacts/ + web/public/data/
│   └── build_report.py                   # Quarto render or nbconvert HTML fallback
├── artifacts/                            # Full .npz draws, diagnostics & validation JSONs
├── notebooks/                            # 01_data_and_eda, 02_model_and_priors, 03_validation_and_sensitivity
├── report/                               # _quarto.yml, index.qmd, dist/index.html
├── web/                                  # Standalone Vite static editorial web page
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   ├── public/data/                      # Compact JSON payloads (<2 MB gzipped total)
│   ├── src/
│   │   ├── main.js
│   │   ├── styles/main.css
│   │   ├── lib/posterior.js              # Browser probit/erf, quantiles, counterfactuals, sigma_h
│   │   ├── lib/data.js                   # Initial + lazy OAT loader
│   │   └── sections/                     # HeroEstimator, DataStory, ModelCounterfactuals, Sensitivity, Validation, Sources
│   └── tests/parity.test.mjs             # node:test parity assertions vs Python fixtures
└── tests/                                # pytest unit & invariant suites
```

---

### Task 1: Project Scaffolding, Pydantic Schemas & PyMC Windows Backend Check

**Files:**
- Create: `college-odds-bayesian/pyproject.toml`
- Create: `college-odds-bayesian/.gitignore`
- Create: `college-odds-bayesian/src/college_odds/__init__.py`
- Create: `college-odds-bayesian/src/college_odds/data/__init__.py`
- Create: `college-odds-bayesian/src/college_odds/data/schemas.py`
- Create: `college-odds-bayesian/tests/test_schemas.py`
- Copy: spec & plan into `college-odds-bayesian/docs/superpowers/`

**Interfaces:**
- Produces in `college_odds.data.schemas`:
  - `TestPolicy = Literal["required", "optional", "blind", "flexible"]`
  - `GpaBasis = Literal["unweighted_4.0", "weighted_recalculated", "truncated_4.0", "unknown"]`
  - `CycleYear = Literal["2023-24", "2024-25", "2025-26"]`
  - `C7Rating = Literal["very_important", "important", "considered", "not_considered", "unknown"]`
  - `SchoolRegistryEntry(BaseModel)` — `slug`, `name`, `unitid: int`, `state: str` (2-letter), `control: Literal["public", "private"]`, `archetype: str`, `offers_ed: bool`, `offers_ea: bool`, `is_restrictive_ea: bool`, `announced_2026_27_test_policy: TestPolicy | None`
  - `ScoreQuantiles(BaseModel)` — `p25: float | None`, `p50: float | None`, `p75: float | None`
  - `CycleCDSRecord(BaseModel)` — `slug`, `cycle_year: CycleYear`, `published: bool`, `applied: int | None`, `admitted: int | None`, `enrolled: int | None`, `ed1_applied/ed1_admitted/ed2_applied/ed2_admitted`, `ea_applied/ea_admitted`, `residency_counts: dict[str, CountsPair | None]`, `sat_total: ScoreQuantiles`, `act_composite: ScoreQuantiles`, `pct_submitting_sat: float | None`, `pct_submitting_act: float | None`, `gpa_bands: dict[str, float] | None`, `pct_reporting_gpa: float | None`, `gpa_basis: GpaBasis`, `gpa_basis_note: str`, `test_policy: TestPolicy`, `c7: dict[str, C7Rating]`, `source_url: HttpUrl | str`, `source_type: str`, `verified_date: str`, `notes: str`
  - `SchoolCDSFile(BaseModel)` — `slug: str`, `cycles: list[CycleCDSRecord]`
  - `UCGpaBandRow(BaseModel)` — `campus_slug: str`, `cycle_year: str`, `residency: Literal["in_state", "out_of_state", "international"]`, `gpa_band_low: float`, `gpa_band_high: float`, `applicants: int`, `admits: int`, `gpa_scale: Literal["weighted_capped_uc"]`, `source_url: str`

- [ ] **Step 1: Initialize repo directory, virtualenv, dependencies, and verify PyMC backend**
  - Create `<repo-root>/college-odds-bayesian/`, run `git init`, copy spec & plan to `docs/superpowers/`.
  - Create `pyproject.toml` (Python `>=3.12`, dependencies: `pymc`, `arviz`, `pytensor`, `pydantic>=2.7`, `pyyaml`, `pandas`, `numpy`, `scipy`, `matplotlib`, `pyarrow`, `requests`, `jupyter`, `nbconvert`, `pytest`) and `.gitignore`.
  - Create `.venv` with `python -m venv .venv`, install editable package `pip install -e .`, and run a 3-second PyMC tiny-normal smoke check printing `pytensor.config.cxx` / sampler speed (documenting whether pure-C, Numba, or fallback backend works cleanly on Windows).
- [ ] **Step 2: Write failing schema tests in `tests/test_schemas.py`**
  - `test_valid_cycle_cds_record_passes()`
  - `test_rejects_inverted_sat_quartiles()` (`p25=1500, p50=1450, p75=1550` raises `ValidationError`)
  - `test_rejects_ed_admits_exceeding_total_admits()`
  - `test_rejects_gpa_bands_not_summing_near_one()` (sum `0.70` raises; sum `0.999` passes)
  - `test_allows_unpublished_cycle_with_na_fields()` (`published=False`, counts/SAT/GPA `None`, `gpa_basis="unknown"` passes)
  - `test_rejects_non_uc_scale_in_uc_validation_row()`
  - `test_rejects_pct_submitting_out_of_bounds()` (`> 1.0` or `< 0.0`)
- [ ] **Step 3: Run pytest to confirm tests fail**
  - Run: `.venv\Scripts\pytest tests/test_schemas.py -v` -> Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 4: Implement `src/college_odds/data/schemas.py`**
  - Add Pydantic v2 `@model_validator` rules enforcing bounds, `p25 <= p50 <= p75`, `admitted <= applied`, `ed1+ed2 <= total`, `ea <= total`, `gpa_bands` sum tolerance `±0.03` (handles CDS rounding), and `published=False` allowing all-`None` stats.
- [ ] **Step 5: Run pytest and commit**
  - Run: `.venv\Scripts\pytest tests/test_schemas.py -v` -> Expected: PASS.
  - Commit: `feat: scaffold project, verify PyMC backend, and add CDS/UC schemas`.

---

### Task 2: Keyless Bulk College Scorecard Ingestion & National Context Table

**Files:**
- Create: `src/college_odds/data/scorecard.py`
- Create: `scripts/fetch_scorecard.py`
- Create: `tests/test_scorecard.py`

**Interfaces:**
- Consumes: `schools_registry.csv` (`unitid` column when filtering cohort; optional during fixture tests).
- Produces in `college_odds.data.scorecard`:
  - `SCORECARD_COLUMNS: list[str]` — `UNITID`, `INSTNM`, `STABBR`, `CONTROL`, `HIGHDEG`, `PREDDEG`, `OPENADMP`, `ADM_RATE`, `SAT_AVG`, `SATVR25`, `SATVR50`, `SATVR75`, `SATMT25`, `SATMT50`, `SATMT75`, `ACTCM25`, `ACTCM50`, `ACTCM75`, `PCT_WHITE` (optional metadata), `UGDS`
  - `filter_national_context(df: pd.DataFrame) -> pd.DataFrame` — keeps 4-year (`PREDDEG == 3`), non-open-admission (`OPENADMP != 1`), non-null `ADM_RATE` in `(0, 1)`, computes `sat_total_25/50/75` (sum of VR + MT when both present).
  - `filter_cohort(df: pd.DataFrame, unitids: list[int]) -> pd.DataFrame`
  - `download_and_extract_scorecard(output_dir: Path, zip_url: str) -> dict` — downloads official `ed.gov` keyless bulk zip to temp dir (never left in Git), extracts selected columns, records `source_url`, `downloaded_at`, `sha256`, `row_count` to `download_metadata.json`, deletes huge raw zip cleanly after writing filtered CSVs.
  - `scripts/fetch_scorecard.py` — discovers/fetches latest official bulk Scorecard CSV URL (plus recent historical file if available for lag comparison), writes `data/raw/scorecard/national_context.csv`, `cohort_scorecard.csv`, and `metadata.json`.

- [ ] **Step 1: Write failing tests in `tests/test_scorecard.py`**
  - `test_filter_national_context_excludes_open_admission_and_2yr()`
  - `test_filter_national_context_computes_sat_total_percentiles()` (handles `PrivacySuppressed` / `NULL` strings coerced to `NaN`)
  - `test_filter_cohort_preserves_missing_unitid_warning()`
  - `test_sha256_metadata_roundtrip(tmp_path)`
- [ ] **Step 2: Run pytest -> Expected: FAIL.**
- [ ] **Step 3: Implement `scorecard.py` and `scripts/fetch_scorecard.py`**
  - Use `search_web` during execution only if needed to confirm the exact current `ed-public-download.app.cloud.gov` bulk zip filename (`Most-Recent-Cohorts-Institution.zip` / `College_Scorecard_Raw_Data_*.zip`).
- [ ] **Step 4: Run pytest -> PASS; execute `python scripts/fetch_scorecard.py` and verify `national_context.csv` has `>= 1000` schools and `metadata.json` records SHA-256 + URL.**
- [ ] **Step 5: Commit** (excluding raw zip): `feat: add keyless bulk College Scorecard ingestion`.

---

### Task 3: Verified 15-School Pilot CDS Records, UC Validation Tables & Dataset Builder

**Files:**
- Create: `data/raw/cds/schools_registry.csv`
- Create: `data/raw/cds/schools/<slug>.yaml` (15 files, 3 cycles each)
- Create: `data/raw/uc_validation/uc_gpa_residency.csv`
- Create: `src/college_odds/data/cds_loader.py`
- Create: `src/college_odds/data/uc_loader.py`
- Create: `src/college_odds/data/dataset_builder.py`
- Create: `scripts/build_dataset.py`
- Create: `tests/test_dataset_builder.py`

**Interfaces:**
- Consumes: `schemas.py`, `data/raw/scorecard/*.csv`.
- Produces:
  - `load_registry(path: Path) -> list[SchoolRegistryEntry]`
  - `load_school_cds(cds_dir: Path, registry: list[SchoolRegistryEntry]) -> list[SchoolCDSFile]`
  - `load_uc_validation(path: Path) -> list[UCGpaBandRow]`
  - `resolve_latest_published_cycle(school_file: SchoolCDSFile) -> CycleCDSRecord | None`
  - `build_processed_dataset(scorecard_dir: Path, cds_dir: Path, uc_path: Path, out_dir: Path) -> dict` — writes `data/processed/school_cycles.parquet`, `data/processed/national_context.parquet`, `data/processed/uc_validation.parquet`, `data/processed/schools_registry.csv`, and `data/processed/data_audit.json` (includes `latest_published_cycle`, `missingness_matrix`, `gpa_basis_counts`, `scorecard_cds_lag_notes`, `ea_reporting_status`).

**Pilot 15-school roster (covering every archetype):**
- Test-required/reinstated privates (4): MIT, Dartmouth, Brown, Georgetown
- Test-optional ED/REA privates (4): Columbia, Cornell, NYU, Stanford *(note: Stanford reinstated testing for 2025–26/2026–27 — verify exact cycle policy from official Stanford announcements!)*
- Test-blind UC campuses (3): UC Berkeley, UCLA, UC San Diego *(aligned with official UC Info Center validation tables!)*
- Public flagships with residency splits (3): University of Michigan, UVA, Georgia Tech *(check ED/EA offerings carefully — Michigan added ED or EA, UVA offers ED/EA, GT offers EA)*
- Top LAC (1): Williams *(or Amherst/Swarthmore — verify latest CDS PDF availability)*

*(Every single figure MUST come from verified primary institutional CDS pages/PDFs or official admissions releases checked via web search/HTTP — never guess a number from memory; mark unpublished cycles like `2025-26` or missing `C11`/residency cells explicitly as `null`/`NA` and `published: false` if not yet released!)*

- [ ] **Step 1: Write failing tests in `tests/test_dataset_builder.py`**
  - `test_resolve_latest_published_cycle_skips_unpublished_2025_26()` *(pins Review Focus #5!)*
  - `test_unknown_gpa_basis_flags_c11_masked_without_crashing()` *(pins Review Focus #5!)*
  - `test_unreported_ea_marks_pooled_status_not_rd_fallback()` *(pins Review Focus #3!)*
  - `test_residency_metadata_distinguishes_public_vs_private()` *(pins Review Focus #4!)*
  - `test_build_dataset_produces_audit_report_with_missingness()`
- [ ] **Step 2: Run pytest -> Expected: FAIL.**
- [ ] **Step 3: Curate verified 15-school registry, 15 per-school YAML files (3 cycles with `source_url` & `verified_date`), and official UC GPA-band/residency CSV (tagged `weighted_capped_uc`).** Note exact `gpa_basis` by checking `C12` + footnotes on each school's CDS.
- [ ] **Step 4: Implement `cds_loader.py`, `uc_loader.py`, `dataset_builder.py`, and `scripts/build_dataset.py`.**
- [ ] **Step 5: Run `python scripts/build_dataset.py` + `pytest tests/test_dataset_builder.py -v` (plus a pilot-integrity test validating all 15 real YAML files against Pydantic schemas & verifying every `published=True` row has non-empty `source_url`).**
- [ ] **Step 6: Commit:** `feat: add verified 15-school CDS pilot, UC tables, and dataset builder`.

---

### Task 4: Standardization, ACT→SAT Concordance, Quadrature Grid & UC GPA Bridge

**Files:**
- Create: `src/college_odds/model/__init__.py`
- Create: `src/college_odds/model/transforms.py`
- Create: `tests/test_transforms.py`

**Interfaces:**
- Produces in `college_odds.model.transforms`:
  - `REFERENCE_GPA_MEAN: float = 3.55`, `REFERENCE_GPA_SD: float = 0.40` (documented reference constants; exported into web JSON so JS shares exact constants)
  - `REFERENCE_SAT_MEAN: float = 1050.0`, `REFERENCE_SAT_SD: float = 210.0` (College Board national scale benchmark)
  - `clamp_gpa(gpa: float) -> float` (`[2.0, 4.0]`), `clamp_sat(sat: float) -> float` (`[400.0, 1600.0]`), `clamp_act(act: float) -> float` (`[12.0, 36.0]`)
  - `act_to_sat(act: float) -> float` (official ACT/College Board 2018 concordance table with linear clamping/rounding)
  - `standardize_gpa(gpa: float) -> float`, `standardize_sat(sat: float) -> float`
  - `bridge_unweighted_to_uc_gpa(unweighted_gpa: float, rigor_boost: float = 0.30, cap: float = 4.30) -> float` (caps at UC weighted-capped ceiling, maps `2.0..4.0` cleanly)
  - `make_bivariate_quadrature(rho: float, n_per_axis: int = 11) -> tuple[np.ndarray, np.ndarray, np.ndarray]` (returns standard-normal `(z1, z2, log_weights)` via Gauss-Hermite nodes rotated by Cholesky factor of `[[1, rho], [rho, 1]]` — zero Monte Carlo noise inside NUTS!)
  - `submission_prob_np(z_test: np.ndarray, q_bench: float, kappa0: float, kappa1: float) -> np.ndarray`

- [ ] **Step 1: Write failing tests in `tests/test_transforms.py`**
  - `test_act_to_sat_concordance_anchors_and_monotonicity()` (`act=36 -> 1590`, `act=30 -> 1370`, `act=24 -> 1180`, clamped out-of-range inputs `10` / `40` produce finite valid SAT in `[400, 1600]`) *(Review Focus #1)*
  - `test_clamp_gpa_and_sat_extremes_finite()` (`gpa=0.0, 4.5, sat=200, 1800`) *(Review Focus #1)*
  - `test_bivariate_quadrature_matches_moments()` (mean ≈ 0, var ≈ 1, corr ≈ `rho` for `rho in [0.0, 0.5, 0.7]`, weights sum to `1.0` within `1e-6`)
  - `test_uc_gpa_bridge_respects_weighted_capped_ceiling()` (`unweighted=4.0, boost=0.40 -> <= 4.30`; `boost=0.20 -> 4.20`)
  - `test_strategic_submission_prob_increases_with_score()`
- [ ] **Step 2: Run pytest -> FAIL.**
- [ ] **Step 3: Implement `src/college_odds/model/transforms.py`.**
- [ ] **Step 4: Run pytest -> PASS.**
- [ ] **Step 5: Commit:** `feat: add concordance, standardization, UC bridge, and bivariate quadrature`.

---

### Task 5: Hierarchical Bayesian Latent-Index Model (`PyMC` + `ArviZ`)

**Files:**
- Create: `src/college_odds/model/priors.py`
- Create: `src/college_odds/model/latent_index.py`
- Create: `tests/test_model.py`

**Interfaces:**
- Produces:
  - `ModelConfig(dataclass)` in `priors.py` — `name: str`, `rho_pool: float = 0.55`, `kappa1_prior_mean: float = 1.6`, `kappa1_prior_sd: float = 0.35`, `tau_miss_scale: float = 0.25`, `yield_disp_scale: float = 0.15`, `sigma_h_base: float = 0.75`, `n_quad: int = 11`, `draws: int = 1000`, `tune: int = 1000`, `chains: int = 4`, `target_accept: float = 0.92`, `random_seed: int = 42`
  - `get_oat_configs() -> list[ModelConfig]` — returns **9 configs**: `baseline` + 2 alternates each for `rho_pool` (`0.35`, `0.75`), `kappa1` (`0.9`, `2.5`), `tau_miss` (`0.10`, `0.50`), `yield_disp` (`0.08`, `0.30`).
  - `prepare_model_data(school_cycles_df: pd.DataFrame, national_context_df: pd.DataFrame, registry: list[SchoolRegistryEntry]) -> PreparedModelData` — encodes integer indices, policy masks (`required`/`optional`/`blind`/`flexible`), `gpa_basis` likelihood masks (`unweighted_4.0` / `truncated_4.0` / `weighted_recalculated` / `unknown` masked!), round/residency masks, and weak empirical Scorecard hyperprior slopes.
  - `build_pymc_model(data: PreparedModelData, config: ModelConfig) -> pm.Model` — implements Spec Section 5.3 verbatim: non-centered hierarchical `alpha_{s,t}` (random-walk drift across cycles), `beta_gpa_s`, `beta_test_s`, `gamma_{s,r}` (`RD=0`, `EA_or_REA`, `ED`), `rho_{s,g}` (`in_state=0` for publics / `0` neutral for privates without residency data, `out_of_state`, `international`), `delta_miss_{s,t}`, `sigma_h_s` (weakly modulated by `C7`), hierarchical school-specific applicant-pool means `(mu_gpa_s, mu_test_s)`, strategic relative-to-school `P(m=1 | z_test - q_s)`, deterministic quadrature integration in PyTensor, Beta-Binomial admit counts, conditional `m=1` enrolled SAT 25th/50th/75th Normal quantile likelihoods (computed by inverting the quadrature CDF cleanly with soft-interpolation/normal approximation + `yield_disp`), Dirichlet-Multinomial `C11` proportions (masked when `unknown`), and `C9` submission fraction likelihood.
  - `sample_model(model: pm.Model, config: ModelConfig) -> tuple[az.InferenceData, dict]` — returns `idata` and convergence diagnostics (`max_rhat`, `min_ess_bulk`, `n_divergences`, `min_bfmi`).

- [ ] **Step 1: Write failing tests in `tests/test_model.py`**
  - `test_oat_configs_count_is_9_with_unique_names()`
  - `test_prepare_model_data_masks_unknown_gpa_basis_and_missing_residency()` *(Review Focus #5)*
  - `test_model_builds_and_prior_predictive_finite_for_all_policies()` (fixture with 1 `required`, 1 `optional`, 1 `blind` school + missing `C11` + missing `EA`; asserts prior logp finite, zero NaNs, `blind` forces `m=0`, `required` forces `m=1`) *(Review Focus #2 & #5)*
  - `test_smoke_sample_3_synthetic_schools()` (tiny `draws=100, tune=100, chains=2` completes without crash and produces valid `InferenceData` + diagnostics dict)
- [ ] **Step 2: Run pytest -> FAIL.**
- [ ] **Step 3: Implement `priors.py` and `latent_index.py`.** Keep PyTensor graph strictly vectorized with deterministic quadrature and no Python loops inside likelihood evaluation.
- [ ] **Step 4: Run pytest -> PASS.**
- [ ] **Step 5: Commit:** `feat: implement hierarchical PyMC latent-index admissions model`.

---

### Task 6: Synthetic Ground-Truth Recovery Validation (Before Fitting Real Data)

**Files:**
- Create: `src/college_odds/validation/__init__.py`
- Create: `src/college_odds/validation/synthetic.py`
- Create: `tests/test_synthetic_recovery.py`

**Interfaces:**
- Consumes: `latent_index.py`, `priors.py`, `transforms.py`.
- Produces:
  - `simulate_synthetic_cohort(n_schools: int = 15, n_applicants_per_school: int = 15000, seed: int = 123) -> tuple[PreparedModelData, dict[str, np.ndarray]]` — simulates individual applicants with known true parameters, applies strategic test-optional withholding, mixed `gpa_basis` (including `truncated_4.0`, `weighted_recalculated`, `unknown`), enrolled-vs-admitted yield shift, and realistic missing `C11`/residency/EA patterns, then aggregates to synthetic CDS marginals.
  - `run_synthetic_recovery(config: ModelConfig | None = None, quick: bool = False) -> dict` — fits `build_pymc_model` on simulated CDS marginals and computes `bias`, `mae`, `rmse`, `coverage_50`, `coverage_90`, per-parameter summary, and sampler diagnostics. Writes `artifacts/validation_synthetic.json`.

- [ ] **Step 1: Write failing tests in `tests/test_synthetic_recovery.py`**
  - `test_simulator_creates_upward_sat_selection_bias_under_test_optional()`
  - `test_simulator_injects_missing_c11_and_mixed_gpa_basis()`
  - `test_recovery_metric_calculator_coverage_and_bias()` (known array fixture)
- [ ] **Step 2: Run pytest -> FAIL.**
- [ ] **Step 3: Implement `synthetic.py`.**
- [ ] **Step 4: Run pytest -> PASS; then run full synthetic recovery check (`python -m college_odds.validation.synthetic`) and verify `coverage_90` is well-calibrated (no catastrophic collapse or divergence spike) and inspect `artifacts/validation_synthetic.json`. Tune parameterization/non-centering in `latent_index.py` if divergences occur.**
- [ ] **Step 5: Commit:** `feat: add synthetic ground-truth recovery validation suite`.

---

### Task 7: Vectorized NumPy Evaluator, Offline Fit Pipeline (Baseline + 8 OAT) & Compact Web JSON Export

**Files:**
- Create: `src/college_odds/inference/__init__.py`
- Create: `src/college_odds/inference/evaluator.py`
- Create: `src/college_odds/inference/exporter.py`
- Create: `scripts/fit_model.py`
- Create: `tests/test_evaluator_and_export.py`

**Interfaces:**
- Produces in `college_odds.inference.evaluator`:
  - `ApplicantProfile(dataclass)` — `gpa: float`, `sat: float | None`, `act: float | None`, `round: Literal["RD", "EA_or_REA", "ED"]`, `home_state: str`, `is_international: bool`, `cycle: str = "latest"`, `sigma_h_multiplier: float = 1.0`
  - `PosteriorSummary(dataclass)` — `slug: str`, `cycle_used: str`, `is_forecast: bool`, `p_q05`, `p_q25`, `p_q50`, `p_q75`, `p_q95`, `p_reach` (`<0.20`), `p_target` (`0.20–0.65`), `p_safety` (`>0.65`), `residency_used`, `ea_pooled_unreported: bool`, `round_supported: bool`, `test_policy: str`, `badges: list[str]`
  - `evaluate_profile(draws: dict, school_meta: list[dict], profile: ApplicantProfile) -> list[PosteriorSummary]` (pure vectorized NumPy; exact analytical `sigma_h * sigma_h_multiplier` rescaling; `2026-27` forecast adds `N(0, sigma_drift)` uncertainty per draw and swaps announced `2026-27` test policy!).
  - `evaluate_counterfactuals(draws: dict, school_meta: dict, profile: ApplicantProfile) -> dict` — returns `{ed_vs_rd: {enabled, reason, diff_q05..q95, p_positive} | None, submit_vs_omit: {enabled, reason, diff_q05..q95, p_positive} | None}`.
- Produces in `college_odds.inference.exporter`:
  - `export_web_artifacts(idata_by_config: dict, data: PreparedModelData, registry: list[SchoolRegistryEntry], out_dir: Path, n_draws_web: int = 600, decimals: int = 4) -> dict` — writes `schools.json`, `draws_baseline.json`, `draws_oat_<name>.json`, `constants.json`, `parity_fixtures.json`, and returns gzipped byte sizes per file (asserting total `< 2 MB` gzipped!).
- Produces CLI `scripts/fit_model.py`: fits baseline + 8 OAT configs, writes `artifacts/idata_*.npz` + `artifacts/diagnostics.json`, calls `export_web_artifacts` to populate `web/public/data/`.

- [ ] **Step 1: Write failing tests in `tests/test_evaluator_and_export.py`**
  - `test_higher_gpa_never_decreases_median_probability()` (monotonicity invariant)
  - `test_extreme_inputs_clamp_and_produce_ordered_quantiles()` (`gpa=0.0/4.5, sat=200/1800, act=8/40`) *(Review Focus #1)*
  - `test_test_blind_ignores_score_and_disables_submit_counterfactual()` *(Review Focus #2)*
  - `test_test_required_disables_omit_counterfactual()` *(Review Focus #2)*
  - `test_ed_absent_public_marks_unsupported_without_keyerror()` *(Review Focus #3)*
  - `test_unreported_ea_sets_pooled_badge_and_wider_ci_than_rd()` *(Review Focus #3)*
  - `test_home_state_flips_public_residency_leaves_private_unchanged()` *(Review Focus #4)*
  - `test_sigma_h_multiplier_moves_extremes_toward_half()`
  - `test_forecast_2026_27_has_wider_interval_than_latest_fitted_cycle()`
  - `test_export_web_artifacts_payload_under_2mb_gzipped(tmp_path)`
- [ ] **Step 2: Run pytest -> FAIL.**
- [ ] **Step 3: Implement `evaluator.py`, `exporter.py`, and `scripts/fit_model.py`.**
- [ ] **Step 4: Run pytest -> PASS; execute `python scripts/fit_model.py` on the real 15-school pilot data (check `max_rhat < 1.02`, `min_ess_bulk > 400`, zero or explained negligible divergences, and verify `web/public/data/` total gzipped size `< 2 MB`).**
- [ ] **Step 5: Commit:** `feat: add vectorized evaluator, offline OAT fitting, and web JSON exporter`.

---

### Task 8: Validation Suites (CDS PPCs, Leave-One-Year-Out Backtest, Official UC Calibration)

**Files:**
- Create: `src/college_odds/validation/ppc.py`
- Create: `src/college_odds/validation/backtest.py`
- Create: `src/college_odds/validation/uc_validation.py`
- Create: `scripts/run_validation.py`
- Create: `tests/test_validation_suites.py`

**Interfaces:**
- Produces:
  - `compute_cds_ppcs(idata_draws: dict, data: PreparedModelData) -> dict` — observed vs. posterior predictive 50%/90% CI for admit rate, ED/RD, residency, SAT 25/50/75, `% submitting`, `C11` bands; sorted `worst_residuals` list.
  - `run_loo_year_backtest(school_cycles_df, national_context_df, registry, config: ModelConfig) -> dict` — trains on `{2023-24, 2024-25}`, predicts held-out `2025-26` (skipping schools without `2025-26` cleanly and listing them), reports `mae`, `rmse`, `coverage_50`, `coverage_90`, and flags policy-switching schools.
  - `evaluate_uc_validation(draws: dict, school_meta: list[dict], uc_rows: list[UCGpaBandRow], rigor_boosts: tuple[float, ...] = (0.20, 0.30, 0.40)) -> dict` — maps unweighted GPA grid through `bridge_unweighted_to_uc_gpa` for each rigor boost, compares predicted vs. official UC admit rate by GPA band and residency (`in_state`, `out_of_state`, `international`).
  - `scripts/run_validation.py` — combines `validation_synthetic.json` + PPCs + LOO backtest + UC validation into `artifacts/validation_full.json` and compact `web/public/data/validation.json`.

- [ ] **Step 1: Write failing tests in `tests/test_validation_suites.py`**
  - `test_ppc_residuals_sorted_largest_abs_error_first()`
  - `test_backtest_excludes_schools_missing_holdout_year()`
  - `test_uc_validation_uses_bridged_scale_not_raw_unweighted()` (verifies `rigor_boost` shifts calibration bands monotonically and caps at UC ceiling)
- [ ] **Step 2: Run pytest -> FAIL.**
- [ ] **Step 3: Implement `ppc.py`, `backtest.py`, `uc_validation.py`, and `scripts/run_validation.py`.**
- [ ] **Step 4: Run pytest -> PASS; execute `python scripts/run_validation.py` and verify `web/public/data/validation.json` contains all 4 suites with real numbers.**
- [ ] **Step 5: Commit:** `feat: add PPC, temporal backtest, and official UC validation suites`.

---

### Task 9: Executed Companion Notebooks & Quarto Report (+ `nbconvert` Fallback)

**Files:**
- Create: `src/college_odds/viz/__init__.py`
- Create: `src/college_odds/viz/figures.py`
- Create: `notebooks/01_data_and_eda.ipynb`
- Create: `notebooks/02_model_and_priors.ipynb`
- Create: `notebooks/03_validation_and_sensitivity.ipynb`
- Create: `report/_quarto.yml`
- Create: `report/index.qmd`
- Create: `scripts/build_report.py`
- Create: `README.md` (overview, quickstart, data provenance, pilot-to-50 expansion instructions)

**Interfaces:**
- Consumes: `data/processed/*`, `artifacts/*.npz`, `artifacts/validation_full.json`, `artifacts/diagnostics.json`.
- Produces: executed notebooks with embedded outputs + `report/dist/index.html` (via `quarto render` if installed, else clean `jupyter nbconvert --to html` combined/linked report with clear notice).

- [ ] **Step 1: Implement `src/college_odds/viz/figures.py`** (missingness/`gpa_basis` heatmap, test-policy timeline, PPC residual forest plot, UC calibration curve, OAT sensitivity intervals).
- [ ] **Step 2: Author and execute all 3 notebooks (`jupyter nbconvert --to notebook --execute --inplace`).** Verify zero cell errors, clear prose, LaTeX equations, and embedded ArviZ/Matplotlib figures.
- [ ] **Step 3: Author `report/_quarto.yml`, `report/index.qmd`, `scripts/build_report.py`, and `README.md`.**
- [ ] **Step 4: Run `python scripts/build_report.py` and verify `report/dist/index.html` exists and renders all sections non-empty.**
- [ ] **Step 5: Commit:** `docs: add executed companion notebooks, methodology report, and README`.

---

### Task 10: Static Editorial Web Page (`web/`), Python↔JS Parity Tests & End-to-End Verification

**Files:**
- Create: `web/package.json`
- Create: `web/vite.config.js`
- Create: `web/index.html`
- Create: `web/src/styles/main.css`
- Create: `web/src/lib/posterior.js`
- Create: `web/src/lib/data.js`
- Create: `web/src/lib/charts.js`
- Create: `web/src/sections/heroEstimator.js`
- Create: `web/src/sections/dataStory.js`
- Create: `web/src/sections/modelCounterfactuals.js`
- Create: `web/src/sections/sensitivity.js`
- Create: `web/src/sections/validation.js`
- Create: `web/src/sections/sources.js`
- Create: `web/src/main.js`
- Create: `web/tests/parity.test.mjs`

**Interfaces:**
- Consumes: `web/public/data/*.json` produced by Tasks 7–8 (`constants.json`, `schools.json`, `draws_baseline.json`, `draws_oat_*.json`, `validation.json`, `parity_fixtures.json`).
- Produces:
  - `web/src/lib/posterior.js`: `normalCdf(x)`, `actToSat(act)`, `evaluateSchool(draws, school, profile)`, `evaluateAll(draws, schools, profile)`, `evaluateCounterfactuals(draws, school, profile)` matching `evaluator.py` within `1e-4`.
  - `web/dist/` static site ready for GitHub Pages or Vercel (zero backend, zero API keys).

**Design direction:** Before writing `web/src/styles/main.css` and markup, read `design-taste-frontend` and `antislop` skills so the page genuinely achieves a *Pudding.cool* / *NYT Upshot* editorial aesthetic: refined editorial serif headlines paired with crisp readable sans body and tabular monospace numerals, warm paper ground + high-contrast ink + restrained accent palette, generous vertical rhythm, equal-margin article column with full-bleed interactive chart stages, subtle transitions, accessible keyboard/focus states, zero dashboard sidebars/tabs/cards-everywhere clutter, zero fake precision.

- [ ] **Step 1: Write failing parity + edge-case tests in `web/tests/parity.test.mjs`** (using Node built-in `node:test` + `node:assert`)
  - Loads `web/public/data/parity_fixtures.json` and `draws_baseline.json` / `schools.json` / `constants.json`.
  - Asserts `|js - py| <= 1e-4` for `p_q05`, `p_q25`, `p_q50`, `p_q75`, `p_q95`, `p_reach`, `p_target`, `p_safety`, `ed_vs_rd`, and `submit_vs_omit` across all archetypes (test-required, test-optional submit/omit, test-blind UC, public flagship in-state/out-of-state/international, `sigma_h` multiplier `0.5`/`1.5`, `2026-27` forecast).
  - Asserts extreme inputs (`gpa=0/4.5`, `sat=200/1800`, `act=8/40`, empty test score) clamp cleanly with zero `NaN` and ordered quantiles. *(Review Focus #1)*
  - Asserts policy disables (`blind` disables omit/submit diff, `required` disables omit, non-ED disables `ED`, unreported `EA` returns `ea_pooled_unreported: true`). *(Review Focus #2, #3, #4, #5)*
- [ ] **Step 2: Run `cd web && node --test tests/parity.test.mjs` -> Expected: FAIL.**
- [ ] **Step 3: Initialize `web/package.json` (`vite`), implement `posterior.js` and `data.js` (lazy-loading OAT JSONs on demand).**
- [ ] **Step 4: Run `node --test tests/parity.test.mjs` -> Expected: PASS (`<= 1e-4` across all fixtures!).**
- [ ] **Step 5: Build all 6 scrolling editorial sections in `web/src/` matching Spec Section 5.6:**
  1. Opening Hero & Live Estimator (GPA, SAT/ACT or omit, round, home state/residency, cycle selector defaulting to latest verified cycle + `2026-27 projected` toggle) + 15-school interval whisker chart with Reach/Target/Safety & policy/basis/cycle badges.
  2. *Why Most College Calculators Lie* (narrative + test-policy shift timeline + CDS missingness & `gpa_basis` matrix).
  3. *Inside the Model & Counterfactuals* (rendered latent-index formula + ED-vs-RD and Submit-vs-Omit posterior difference plots with prominent non-causal caveats & policy-disabled explanations).
  4. *What the Data Can't Identify* (live `sigma_h` analytical slider + single-axis OAT sweep buttons lazy-loading alternate draws).
  5. *How We Checked Our Work* (4-part validation charts: synthetic recovery, PPC residuals, LOO backtest, UC GPA-band/residency calibration + links to companion report/notebooks).
  6. *Data Sources, Caveats & Roadmap to 50* (provenance table linking directly to every school's primary CDS URL, `gpa_basis`, and verified cycles + concise expansion guide).
- [ ] **Step 6: Verify build, payload size, and live browser rendering**
  - Run `cd web && npm run build`; verify `web/dist/` builds cleanly with zero errors and measure gzipped total of `web/public/data/` (`< 2 MB`).
  - Run full Python test suite: `.venv\Scripts\pytest -v` -> all PASS.
  - Serve `web/dist/` locally and visually inspect via browser subagent across desktop & mobile widths: check zero console errors, responsive reflow, legible contrast, interactive GPA/SAT/home-state/round/cycle/`sigma_h`/OAT updates, disabled states on test-blind UC & test-required MIT, and copy accuracy. Fix any visual/UX defects found and re-verify.
- [ ] **Step 7: Commit:** `feat: build static editorial web page with Python-JS parity tests`.

---

## Self-Review Check

- **Spec coverage:** Repo layout (T1), keyless bulk Scorecard + national context (T2), 15-school verified 3-cycle CDS + `gpa_basis` + UC validation tables + provenance URLs (T3), concordance/UC bridge/quadrature (T4), full hierarchical PyMC model with test-optional mechanism & OAT sweeps (T5, T7), synthetic recovery before real fit (T6), compact `<2 MB` JSON export + parity fixtures (T7), PPC/LOO-year/UC calibration (T8), notebooks + Quarto/nbconvert fallback report (T9), 6-section static editorial web page + `node:test` parity (T10). Zero gaps.
- **Type & signature consistency:** `SchoolRegistryEntry`, `CycleCDSRecord`, `UCGpaBandRow`, `PreparedModelData`, `ModelConfig`, `ApplicantProfile`, `PosteriorSummary`, and `web/public/data/*.json` filenames match across all tasks.
- **Review Focus pinned:** Every single one of the 5 failure modes has explicit tests in its owning tasks.
- **Proportion:** Plan gives exact interfaces, constraints, assertions, and verification commands without transcribing full function bodies.
