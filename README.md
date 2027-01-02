# Hierarchical Bayesian College Acceptance Estimator

An end-to-end Bayesian modeling, data-auditing, and validation study estimating admissions probability **intervals** across **15 selective U.S. colleges** (`2023-24` to `2025-26`) using public Common Data Set (CDS) disclosures, keyless bulk U.S. Department of Education College Scorecard data (`1,520` four-year institutions), and official UCOP validation exports.

Rather than reporting a fake point percentage, the model propagates parameter uncertainty, strategic test-optional submission selection, unobserved holistic variance (`sigma_h`), missing-data masking, and prior sensitivity.

> **Live site:** https://artiines.github.io/college-odds-bayesian/  
> **Live methodology report:** https://artiines.github.io/college-odds-bayesian/report/  
> **Web UI status:** Static scrolling editorial web page built in `web/` (vanilla ES modules + hand-crafted SVG + Vite), reading exported JSON artifacts from `web/public/data/*.json` (`< 2 MB` gzipped) with verified Python↔JS parity tests, auto-deployed via GitHub Pages.

## What This Project Demonstrates

- **Audited public data engineering:** Strict Pydantic validation, explicit `source_type` provenance tagging (primary PDFs/XLSX/HTML vs. HTTP `403`/`202` search excerpts), Scorecard-vs-CDS lag tracking, and `gpa_basis` masking instead of silent imputation.
- **Smooth hierarchical PyMC latent-index modeling:** Bivariate Gauss-Hermite quadrature (`n_quad >= 11`), smooth Gaussian-kernel CDF likelihood for SAT quartiles (`h_sat = 0.09`), `1×` dual-split `pm.Potential` weighting, exact Bayes rule for `pct_submitting_obs`, and deterministic `z_drift` (`seed=2026`) for `2026-27_forecast`.
- **Verification-first debugging:** Synthetic ground-truth recovery caught a real Bayes-rule bug in `pct_submitting_obs`, cutting `delta_miss` bias from `-0.339` to `-0.112` and NUTS divergences from `43 → 2`.
- **Honest validation & limitations reporting:** Full CDS posterior predictive checks, leave-one-year-out `2025-26` temporal backtesting, official UCOP external calibration, offline 8-config OAT sensitivity sweeps, and unfiltered MCMC diagnostics.

## Key Findings & Honest Limitations

All numbers come directly from `artifacts/diagnostics.json`, `artifacts/validation_synthetic.json`, and `artifacts/validation_full.json`.

| Check | Result | Honest Caveat / Disclosed Gap |
| --- | --- | --- |
| **Bayes-rule bug fix** (`5e0b27a`) | `delta_miss` bias `-0.339 → -0.112` (`cov90: 0.733 → 1.000`); `43 → 2` div | Unmasked compensating slope tilt: `beta_gpa +0.229`, `beta_test -0.238` (sum `-0.009`). Recovery denominator: `121` core tracked params (`cov90=85.1%`) vs `228` all canonical slices (`cov90=91.7%`). |
| **CDS PPC overall admit rate** | `MAE = 0.00491`, `cov90 = 1.000` (`n=45`) | `sat_p75` upper-tail ceiling bias `+30.0` pts (`cov90 = 0.471`); `c11_gpa_bands` `cov90 = 0.385` (auxiliary nuisance vars fixed at prior means in `.npz` + `h_gpa=0.22` smoothing the `4.0` pile-up). |
| **LOO `2025-26` backtest** | `MAE = 0.00683`, `cov90 = 1.000` (`n=15`) | Switchers (`dartmouth`/`brown`/`cornell`): `0.00890` vs stable `0.00632`; `sat_p75` bias `+31.2` pts (`cov90 = 0.583`). Train `T=2` `max_rhat = 1.035`, `13` div. |
| **UCOP GPA-band calibration** | Best `MAE = 0.0303`, `cov90 = 0.860` (`+0.40` rigor) | `uc-san-diego` `4.00-4.40` underpredicted by `-0.169` to `-0.191`. Marginal `residency="all"` only (`Unknown - Missing` excluded; applicants `4.7%–6.3%` below CDS and admits `3.0%–8.4%` below CDS across the 8 complete campus-cycles, plus `-12.0%` apps / `-5.8%` admits on `uc-san-diego 2023-24`), not 2D residency × GPA cross-tabs. |
| **MCMC diagnostics (baseline + OAT)** | `min_bfmi = 0.792`, `35` divergences | Hierarchical coupling drives `beta_gpa` `R-hat > 1.05` on `12/15` schools (`1.055–1.227`, ESS `7.7–44.5`, incl. `beta_gpa[uc-berkeley]=1.227`, `beta_gpa[uva]=1.096`, `beta_gpa[uc-san-diego]=1.085`), plus `mu_gpa[uc-berkeley]=1.233`, `rho_intl[uc-berkeley]=1.098`, `mu_gpa[uc-san-diego]=1.067`. Worst OAT configs: `kappa1_low` (`max_rhat=1.299`, ESS `5.4`), `tau_miss_high` (`max_rhat=1.283`, ESS `5.7`), `yield_disp_low` (`max_rhat=1.185`, ESS `10.3`), `kappa1_high` (`63` div). |

Additional data caveats:
- **Source tiers:** 18 primary CDS PDFs, 4 XLSX, 3 HTML, 3 admissions profiles, 2 Tableau summaries (`brown` `2023-25`), and 15 search-excerpt summaries across 5 portals returning HTTP `403`/`202`.
- **Institution notes:** `umich` sets `offers_ed=False` for `2023-26` (ED starts Fall 2026); `stanford` `2025-26` C7 reflects Fall 2026+ testing policy (excluded from `c7_holistic_score`); `uva` `2025-26` EA uses preliminary *Notes from Peabody* blog counts; Scorecard `SATVR50 + SATMT50` sum approximates medians and differs from `SAT_AVG`.

## Repository Map

```text
college-odds-bayesian/
├── data/
│   ├── raw/                     # Bulk Scorecard extracts, 15 CDS YAMLs, UCOP CSV
│   └── processed/               # school_cycles/national_context/uc_validation parquet, registry, data_audit.json
├── src/college_odds/
│   ├── data/                    # Pydantic schemas, Scorecard/CDS/UC loaders, dataset builder
│   ├── model/                   # Transforms, priors/OAT configs, PyMC latent-index model
│   ├── inference/               # Vectorized NumPy evaluator, compact web JSON exporter
│   ├── validation/              # Synthetic recovery, CDS PPCs, LOO backtest, UC calibration
│   └── viz/                     # Editorial Matplotlib figures for notebooks & report
├── scripts/
│   ├── fetch_scorecard.py       # Keyless bulk College Scorecard downloader/filter
│   ├── build_dataset.py         # Validate raw inputs -> processed parquet + data_audit.json
│   ├── fit_model.py             # Fit baseline + 8 OAT sweeps -> artifacts/ & web/public/data/
│   ├── run_validation.py        # Run PPC, LOO 2025-26 backtest, UC validation
│   └── build_report.py          # Render report (Quarto if installed, else nbconvert fallback)
├── notebooks/                   # 3 executed companion notebooks with embedded outputs
├── report/                      # _quarto.yml, index.qmd, generated dist/index.html + linked HTMLs
├── artifacts/                   # Compact idata_*.npz draws, diagnostics.json, validation_*.json
├── web/public/data/             # Exported JSON payloads + parity fixtures (< 2 MB gzipped)
└── tests/                       # pytest suite covering schemas, transforms, model, validation, export
```

## Reproducible Setup & Pipeline

```powershell
# 1. Create virtualenv and install package
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .

# 2. Fetch keyless bulk College Scorecard snapshot & build processed tables
.\.venv\Scripts\python scripts/fetch_scorecard.py --registry data/raw/cds/schools_registry.csv
.\.venv\Scripts\python scripts/build_dataset.py

# 3. Fit baseline + 8 OAT sensitivity sweeps (parallel subprocesses; writes artifacts/ + web/public/data/)
.\.venv\Scripts\python scripts/fit_model.py

# 4. Run validation suites (CDS PPCs, LOO 2025-26 backtest, official UCOP calibration)
.\.venv\Scripts\python scripts/run_validation.py

# 5. Execute companion notebooks & build companion HTML report
#    (uses Quarto when available; otherwise falls back cleanly to jupyter nbconvert --to html --no-input)
.\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_and_eda.ipynb
.\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_model_and_priors.ipynb
.\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_validation_and_sensitivity.ipynb
.\.venv\Scripts\python scripts/build_report.py

# 6. Run test suite
.\.venv\Scripts\pytest -v
```

### Editorial Web Interface (`web/`)
The static scrolling editorial page reads directly from `web/public/data/` with Python↔JS parity checks:

```powershell
cd web
npm install
node --test tests/parity.test.mjs
npm run dev      # local development server
npm run build    # static production bundle in web/dist/
```

## Expanding From 15 Pilot Schools to 50

1. **Add institution metadata & CDS disclosures:** Append 35 rows to `data/raw/cds/schools_registry.csv` (with verified IPEDS `unitid`, `control`, `offers_ed`, `offers_ea`, `announced_2026_27_test_policy`) and create matching `data/raw/cds/schools/<slug>.yaml` files following the existing schema (tag every `source_type` honestly and leave unknown `gpa_basis` masked).
2. **Refresh Scorecard cohort match & rebuild tables:** Run `.\.venv\Scripts\python scripts/fetch_scorecard.py --from-local-all --registry data/raw/cds/schools_registry.csv` followed by `.\.venv\Scripts\python scripts/build_dataset.py` to regenerate `data/processed/*.parquet` and `data_audit.json`.
3. **Refit, re-validate, and rebuild companion outputs:** Run `scripts/fit_model.py`, `scripts/run_validation.py`, re-execute the three notebooks, and run `scripts/build_report.py`. (Consider increasing `chains=4`, `tune>=1500`, and adding a tighter test-blind `mu_gpa`/`beta_gpa` reparameterization before fitting 50 schools.)

## License

Code, modeling scripts, and web UI are released under the [MIT License](LICENSE) © 2027 Artur Sahakyan. Underlying public datasets (U.S. Department of Education College Scorecard, institutional Common Data Sets, and UCOP disclosures) remain governed by their respective source terms and attributions.
