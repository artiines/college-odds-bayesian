"""Hierarchical Bayesian latent-index admissions model built with PyMC and PyTensor.

Key numerical design choices for smooth, fast NUTS sampling on PyTensor/NumbaLinker:
1. Smooth CDF-at-observed-quantile likelihood for conditional enrolled SAT 25/50/75 (m=1):
   Instead of sorting quadrature nodes and piecewise-interpolating empirical quantiles
   (which introduces gradient kinks), we evaluate the Gaussian-kernel-smoothed model CDF
   ``F_model(q_obs)`` at each observed standardized SAT quantile ``q_obs`` and model
   ``Normal(mu=F_model(q_obs), sigma=yield_disp, observed=tau)`` for ``tau in {0.25, 0.50, 0.75}``.
   This is infinitely differentiable everywhere and vectorizes cleanly with zero sorting.
2. Smooth Gaussian-kernel integration onto canonical CDS C11 GPA bands:
   Each quadrature node is mapped into the 7 contiguous GPA bands using telescoping
   normal CDF differences with bandwidth ``h_gpa``, guaranteeing strictly positive,
   unit-sum band probabilities and smooth gradients across all parameters.
   - ``unweighted_4.0`` (code 0): top band absorbs ``>= 3.995`` directly.
   - ``truncated_4.0`` (code 1): adds a positive shift ``mu_trunc_gpa`` before top-band censoring.
   - ``weighted_recalculated`` (code 2): adds a positive shift ``mu_weighted_gpa`` and uses
     softer Dirichlet-Multinomial concentration (35 vs 50) plus 0.5x soft count cap (<= 100).
   - ``unknown`` (code 3): masked out completely (``gpa_band_mask == False``).
3. Non-numeric CDS C7 holistic summary (``c7_holistic_score``) intentionally excludes
   ``c7_test_scores`` so Stanford's 2025-26 C7 update (reflecting Fall 2026+ testing policy
   while C1/C9 reflect Fall 2025) does not distort the weak ``sigma_h`` prior modulation.
   Schools with fewer than 3 distinct known non-numeric C7 factors (e.g., UCLA) default to 0.5.
4. Unreported EA rounds (e.g., MIT, Georgetown, Stanford, UMich, Georgia Tech 2024-25/2025-26):
   ``gamma_ea`` pools transparently to the hierarchical EA prior while ``alpha`` absorbs the
   pooled admit rate.
5. SAT kernel bandwidth tradeoff: ``h_sat = 0.09`` (~19 SAT pts) keeps inflation of tight
   selective IQRs (50 pts ≈ 0.176 SD) modest (+12% vs +43% at ``h_sat = 0.18``) while staying
   smooth across ``n_quad >= 11`` quadrature grids.
6. Dual-split trial weighting: when a school-cycle reports both an early-round split
   (ED/EA + RD) and a residency split (in-state/OOS/intl), each ``BetaBinomial`` row is
   weighted by ``0.5`` via ``pm.Potential`` so every school-cycle contributes 1x total
   applicant log-likelihood weight rather than 2x.
7. Non-submitter centering (``m=0``): standardized SAT scores ``z_test`` are centered at the
   national reference mean (1050), not each school's applicant pool mean (``mu_test``).
   For non-blind test-optional schools, ``eta_m0`` anchors at
   ``beta_test * mu_test + delta_miss`` so ``delta_miss`` represents a mild omission
   adjustment relative to the school's mean applicant score rather than an implied ~1018 SAT.
   Test-blind schools keep ``test_used=0`` (zero ``beta_test`` gradient) and test-required
   schools keep ``p_sub=1`` (zero ``delta_miss`` gradient).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import ndtri

from college_odds.data.schemas import SchoolRegistryEntry
from college_odds.model.priors import ModelConfig
from college_odds.model.transforms import (
    REFERENCE_GPA_MEAN,
    REFERENCE_GPA_SD,
    act_to_sat,
    make_bivariate_quadrature,
    standardize_sat,
)

POLICY_TO_CODE: dict[str, int] = {
    "required": 0,
    "optional": 1,
    "blind": 2,
    "flexible": 3,
}

GPA_BASIS_TO_CODE: dict[str, int] = {
    "unweighted_4.0": 0,
    "truncated_4.0": 1,
    "weighted_recalculated": 2,
    "unknown": 3,
}

GPA_BAND_KEYS: tuple[str, ...] = (
    "4.0",
    "3.75-3.99",
    "3.50-3.74",
    "3.25-3.49",
    "3.00-3.24",
    "2.50-2.99",
    "2.00-2.49",
)

GPA_BAND_EDGES: list[tuple[float, float]] = [
    (4.00, 4.01),
    (3.75, 3.99),
    (3.50, 3.74),
    (3.25, 3.49),
    (3.00, 3.24),
    (2.50, 2.99),
    (2.00, 2.49),
]

# Contiguous cutpoints (6 boundaries dividing 7 bands) in standardized GPA units.
_GPA_CUTPOINTS_STD: tuple[float, ...] = tuple(
    (edge - REFERENCE_GPA_MEAN) / REFERENCE_GPA_SD
    for edge in (3.995, 3.745, 3.495, 3.245, 2.995, 2.495)
)

_C7_NON_NUMERIC_COLS: tuple[str, ...] = (
    "c7_essay",
    "c7_recommendations",
    "c7_extracurriculars",
    "c7_character",
    "c7_talent",
    "c7_interview",
)

_C7_RATING_SCORE: dict[str, float] = {
    "very_important": 1.0,
    "important": 0.70,
    "considered": 0.35,
    "not_considered": 0.0,
}

CANONICAL_POSTERIOR_VARS: tuple[str, ...] = (
    "alpha",
    "beta_gpa",
    "beta_test",
    "gamma_ea",
    "gamma_ed",
    "rho_oos",
    "rho_intl",
    "delta_miss",
    "sigma_h",
    "sigma_drift",
    "kappa0",
    "kappa1",
    "mu_gpa",
    "mu_test",
)

_CYCLE_SORT_ORDER: dict[str, int] = {
    "2023-24": 0,
    "2024-25": 1,
    "2025-26": 2,
    "2026-27": 3,
}


@dataclass
class PreparedModelData:
    """Structured NumPy arrays consumed by ``build_pymc_model``."""

    school_slugs: list[str]
    cycle_years: list[str]
    S: int
    T: int
    is_public: np.ndarray
    offers_ed: np.ndarray
    offers_ea: np.ndarray
    c7_holistic_score: np.ndarray
    prior_alpha_anchor: np.ndarray
    prior_mu_test_anchor: np.ndarray
    q_bench: np.ndarray
    obs_mask: np.ndarray
    applied: np.ndarray
    admitted: np.ndarray
    ed_obs_mask: np.ndarray
    ed_applied: np.ndarray
    ed_admitted: np.ndarray
    ea_obs_mask: np.ndarray
    ea_applied: np.ndarray
    ea_admitted: np.ndarray
    res_in_obs_mask: np.ndarray
    res_in_applied: np.ndarray
    res_in_admitted: np.ndarray
    res_oos_obs_mask: np.ndarray
    res_oos_applied: np.ndarray
    res_oos_admitted: np.ndarray
    res_intl_obs_mask: np.ndarray
    res_intl_applied: np.ndarray
    res_intl_admitted: np.ndarray
    policy_code: np.ndarray
    sat_p25_obs: np.ndarray
    sat_p50_obs: np.ndarray
    sat_p75_obs: np.ndarray
    sat_p25_mask: np.ndarray
    sat_p50_mask: np.ndarray
    sat_p75_mask: np.ndarray
    pct_sub_obs: np.ndarray
    pct_sub_mask: np.ndarray
    gpa_band_edges: list[tuple[float, float]]
    gpa_band_props: np.ndarray
    gpa_band_mask: np.ndarray
    gpa_basis_code: np.ndarray
    gpa_report_n: np.ndarray


def _is_valid_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return bool(pd.notna(value) and math.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _row_std_sat_quantile(row: pd.Series, pct: int) -> float | None:
    """Return standardized SAT quantile, converting ACT composite via concordance if SAT absent."""
    sat_val = row.get(f"sat_p{pct}")
    if _is_valid_number(sat_val):
        return standardize_sat(float(sat_val))
    act_val = row.get(f"act_p{pct}")
    if _is_valid_number(act_val):
        return standardize_sat(act_to_sat(float(act_val)))
    return None


def _valid_pair(applied_val: Any, admitted_val: Any) -> tuple[bool, int, int]:
    if not (_is_valid_number(applied_val) and _is_valid_number(admitted_val)):
        return False, 0, 0
    app_i = int(round(float(applied_val)))
    adm_i = int(round(float(admitted_val)))
    if app_i <= 0 or adm_i < 0 or adm_i > app_i:
        return False, 0, 0
    return True, app_i, adm_i


def _parse_gpa_bands(raw_json: Any) -> tuple[bool, np.ndarray]:
    props = np.zeros(len(GPA_BAND_KEYS), dtype=float)
    if raw_json is None or (isinstance(raw_json, float) and math.isnan(raw_json)):
        return False, props
    try:
        parsed = json.loads(str(raw_json)) if isinstance(raw_json, str) else dict(raw_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False, props
    if not isinstance(parsed, dict) or not parsed:
        return False, props
    for idx, key in enumerate(GPA_BAND_KEYS):
        val = parsed.get(key)
        if _is_valid_number(val):
            props[idx] = max(0.0, float(val))
    total = float(np.sum(props))
    if total <= 0.0:
        return False, np.zeros(len(GPA_BAND_KEYS), dtype=float)
    props /= total
    return True, props


def _resolve_slug_col(df: pd.DataFrame) -> str:
    if "slug" in df.columns:
        return "slug"
    if "school_slug" in df.columns:
        return "school_slug"
    raise KeyError("school_cycles_df must contain a 'slug' column")


def _resolve_policy_col(df: pd.DataFrame) -> str:
    if "test_policy" in df.columns:
        return "test_policy"
    if "testing_policy" in df.columns:
        return "testing_policy"
    raise KeyError("school_cycles_df must contain a 'test_policy' column")


def _scorecard_lookup(
    national_context_df: pd.DataFrame,
) -> tuple[dict[int, tuple[float | None, float | None]], float]:
    """Build UNITID -> (adm_rate, sat_50) lookup and fallback median admit rate."""
    lookup: dict[int, tuple[float | None, float | None]] = {}
    adm_rates: list[float] = []
    if national_context_df is None or national_context_df.empty:
        return lookup, 0.50

    for _, row in national_context_df.iterrows():
        adm_val = row.get("ADM_RATE")
        adm = float(adm_val) if _is_valid_number(adm_val) else None
        if adm is not None and 0.0 < adm < 1.0:
            adm_rates.append(adm)

        sat_val = row.get("sat_total_50")
        if not _is_valid_number(sat_val):
            sat_val = row.get("SAT_AVG")
        sat50 = float(sat_val) if _is_valid_number(sat_val) else None

        unitid_val = row.get("UNITID")
        if _is_valid_number(unitid_val):
            lookup[int(unitid_val)] = (adm, sat50)

    median_adm = float(np.median(adm_rates)) if adm_rates else 0.50
    return lookup, median_adm


def prepare_model_data(
    school_cycles_df: pd.DataFrame,
    national_context_df: pd.DataFrame,
    registry: list[SchoolRegistryEntry],
) -> PreparedModelData:
    """Convert processed CDS/Scorecard tables into masked NumPy arrays for PyMC."""
    slug_col = _resolve_slug_col(school_cycles_df)
    policy_col = _resolve_policy_col(school_cycles_df)

    present_slugs = set(school_cycles_df[slug_col].astype(str).unique())
    ordered_entries = [entry for entry in registry if entry.slug in present_slugs]
    if not ordered_entries:
        raise ValueError("No overlapping schools found between school_cycles_df and registry")

    school_slugs = [entry.slug for entry in ordered_entries]
    cycle_years = sorted(
        school_cycles_df["cycle_year"].astype(str).unique(),
        key=lambda y: (_CYCLE_SORT_ORDER.get(y, 999), y),
    )
    slug_to_idx = {slug: idx for idx, slug in enumerate(school_slugs)}
    cycle_to_idx = {year: idx for idx, year in enumerate(cycle_years)}

    S = len(school_slugs)
    T = len(cycle_years)
    B = len(GPA_BAND_KEYS)

    is_public = np.array([entry.control == "public" for entry in ordered_entries], dtype=bool)
    offers_ed = np.array([bool(entry.offers_ed) for entry in ordered_entries], dtype=bool)
    offers_ea = np.array([bool(entry.offers_ea) for entry in ordered_entries], dtype=bool)

    c7_holistic_score = np.full(S, 0.5, dtype=float)
    prior_alpha_anchor = np.zeros(S, dtype=float)
    prior_mu_test_anchor = np.zeros(S, dtype=float)
    q_bench = np.zeros((S, T), dtype=float)

    obs_mask = np.zeros((S, T), dtype=bool)
    applied = np.zeros((S, T), dtype=np.int64)
    admitted = np.zeros((S, T), dtype=np.int64)

    ed_obs_mask = np.zeros((S, T), dtype=bool)
    ed_applied = np.zeros((S, T), dtype=np.int64)
    ed_admitted = np.zeros((S, T), dtype=np.int64)

    ea_obs_mask = np.zeros((S, T), dtype=bool)
    ea_applied = np.zeros((S, T), dtype=np.int64)
    ea_admitted = np.zeros((S, T), dtype=np.int64)

    res_in_obs_mask = np.zeros((S, T), dtype=bool)
    res_in_applied = np.zeros((S, T), dtype=np.int64)
    res_in_admitted = np.zeros((S, T), dtype=np.int64)

    res_oos_obs_mask = np.zeros((S, T), dtype=bool)
    res_oos_applied = np.zeros((S, T), dtype=np.int64)
    res_oos_admitted = np.zeros((S, T), dtype=np.int64)

    res_intl_obs_mask = np.zeros((S, T), dtype=bool)
    res_intl_applied = np.zeros((S, T), dtype=np.int64)
    res_intl_admitted = np.zeros((S, T), dtype=np.int64)

    policy_code = np.ones((S, T), dtype=np.int64)  # default optional
    sat_p25_obs = np.zeros((S, T), dtype=float)
    sat_p50_obs = np.zeros((S, T), dtype=float)
    sat_p75_obs = np.zeros((S, T), dtype=float)
    sat_p25_mask = np.zeros((S, T), dtype=bool)
    sat_p50_mask = np.zeros((S, T), dtype=bool)
    sat_p75_mask = np.zeros((S, T), dtype=bool)

    pct_sub_obs = np.zeros((S, T), dtype=float)
    pct_sub_mask = np.zeros((S, T), dtype=bool)

    gpa_band_props = np.zeros((S, T, B), dtype=float)
    gpa_band_mask = np.zeros((S, T), dtype=bool)
    gpa_basis_code = np.full((S, T), GPA_BASIS_TO_CODE["unknown"], dtype=np.int64)
    gpa_report_n = np.zeros((S, T), dtype=float)

    sc_lookup, national_median_adm = _scorecard_lookup(national_context_df)
    sc_adm_by_school: dict[int, float | None] = {s: None for s in range(S)}
    sc_sat50_by_school: dict[int, float | None] = {s: None for s in range(S)}
    c7_ratings_by_school: list[list[float]] = [[] for _ in range(S)]
    c7_keys_by_school: list[set[str]] = [set() for _ in range(S)]
    sat_p50_by_school: list[list[float]] = [[] for _ in range(S)]
    sat_mid_by_school: list[list[float]] = [[] for _ in range(S)]
    cycle_raw_bench: list[list[float | None]] = [[None] * T for _ in range(S)]

    for _, row in school_cycles_df.iterrows():
        slug = str(row[slug_col])
        if slug not in slug_to_idx:
            continue
        s = slug_to_idx[slug]
        t = cycle_to_idx[str(row["cycle_year"])]

        p_str = str(row[policy_col]).strip().lower()
        if p_str not in POLICY_TO_CODE:
            raise ValueError(f"Unknown test_policy {p_str!r} for {slug} {row['cycle_year']}")
        p_code = POLICY_TO_CODE[p_str]
        policy_code[s, t] = p_code

        if _is_valid_number(row.get("scorecard_adm_rate")):
            sc_adm_by_school[s] = float(row["scorecard_adm_rate"])
        if _is_valid_number(row.get("scorecard_sat_50")):
            sc_sat50_by_school[s] = float(row["scorecard_sat_50"])

        for col in _C7_NON_NUMERIC_COLS:
            if col in row.index and pd.notna(row[col]):
                rating = str(row[col]).strip().lower()
                if rating in _C7_RATING_SCORE:
                    c7_ratings_by_school[s].append(_C7_RATING_SCORE[rating])
                    c7_keys_by_school[s].add(col)

        published = bool(row.get("published", False))
        ok_tot, app_i, adm_i = _valid_pair(row.get("applied"), row.get("admitted"))
        if published and ok_tot:
            obs_mask[s, t] = True
            applied[s, t] = app_i
            admitted[s, t] = adm_i

        if published and offers_ed[s]:
            ok_ed, ed_app, ed_adm = _valid_pair(row.get("ed_applied"), row.get("ed_admitted"))
            if ok_ed:
                ed_obs_mask[s, t] = True
                ed_applied[s, t] = ed_app
                ed_admitted[s, t] = ed_adm

        if published and offers_ea[s]:
            ok_ea, ea_app, ea_adm = _valid_pair(row.get("ea_applied"), row.get("ea_admitted"))
            if ok_ea:
                ea_obs_mask[s, t] = True
                ea_applied[s, t] = ea_app
                ea_admitted[s, t] = ea_adm

        res_applies = bool(row["residency_applies"]) if "residency_applies" in row.index and pd.notna(row["residency_applies"]) else bool(is_public[s])
        if published and is_public[s] and res_applies:
            for rkey, r_mask, r_app, r_adm in (
                ("in_state", res_in_obs_mask, res_in_applied, res_in_admitted),
                ("out_of_state", res_oos_obs_mask, res_oos_applied, res_oos_admitted),
                ("international", res_intl_obs_mask, res_intl_applied, res_intl_admitted),
            ):
                ok_r, app_r, adm_r = _valid_pair(
                    row.get(f"residency_{rkey}_applied"),
                    row.get(f"residency_{rkey}_admitted"),
                )
                if ok_r:
                    r_mask[s, t] = True
                    r_app[s, t] = app_r
                    r_adm[s, t] = adm_r

        # Standardized SAT quantiles (masked off completely for test-blind cycles)
        if published and p_code != POLICY_TO_CODE["blind"]:
            z25 = _row_std_sat_quantile(row, 25)
            z50 = _row_std_sat_quantile(row, 50)
            z75 = _row_std_sat_quantile(row, 75)
            if z25 is not None:
                sat_p25_obs[s, t] = z25
                sat_p25_mask[s, t] = True
            if z50 is not None:
                sat_p50_obs[s, t] = z50
                sat_p50_mask[s, t] = True
                sat_p50_by_school[s].append(z50)
                cycle_raw_bench[s][t] = z50
            if z75 is not None:
                sat_p75_obs[s, t] = z75
                sat_p75_mask[s, t] = True
            if z25 is not None and z75 is not None:
                mid = 0.5 * (z25 + z75)
                sat_mid_by_school[s].append(mid)
                if cycle_raw_bench[s][t] is None:
                    cycle_raw_bench[s][t] = mid

        # Submitted-score fraction only enters likelihood for optional/flexible policies
        # when BOTH SAT and ACT submission shares are reported (avoids downward bias when
        # one component is missing, e.g., UVA 2025-26 reporting SAT=0.60 with ACT=NaN).
        if published and p_code in (POLICY_TO_CODE["optional"], POLICY_TO_CODE["flexible"]):
            pct_sat = row.get("pct_submitting_sat")
            pct_act = row.get("pct_submitting_act")
            if _is_valid_number(pct_sat) and _is_valid_number(pct_act):
                total_sub = float(pct_sat) + float(pct_act)
                pct_sub_obs[s, t] = float(np.clip(total_sub, 0.01, 0.99))
                pct_sub_mask[s, t] = True

        # Enrolled GPA bands (C11) with strict masking for unknown basis or c11_masked
        basis_str = str(row.get("gpa_basis", "unknown")).strip().lower()
        b_code = GPA_BASIS_TO_CODE.get(basis_str, GPA_BASIS_TO_CODE["unknown"])
        gpa_basis_code[s, t] = b_code
        row_masked = bool(row.get("c11_masked", False))
        if published and not row_masked and b_code != GPA_BASIS_TO_CODE["unknown"]:
            ok_gpa, props = _parse_gpa_bands(row.get("gpa_bands_json"))
            if ok_gpa:
                gpa_band_mask[s, t] = True
                gpa_band_props[s, t, :] = props
                enrolled_val = row.get("enrolled")
                pct_rep_val = row.get("pct_reporting_gpa")
                if _is_valid_number(enrolled_val) and _is_valid_number(pct_rep_val):
                    raw_n = float(enrolled_val) * float(pct_rep_val)
                elif _is_valid_number(enrolled_val):
                    raw_n = float(enrolled_val) * 0.80
                else:
                    raw_n = 100.0
                soft_n = min(200.0, max(10.0, raw_n))
                if b_code == GPA_BASIS_TO_CODE["weighted_recalculated"]:
                    soft_n *= 0.50
                gpa_report_n[s, t] = soft_n

    # Compute school-level weak anchors and fill q_bench fallbacks
    base_probit_scale = math.sqrt(1.0 + 0.75 * 0.75)
    for s, entry in enumerate(ordered_entries):
        # Require at least 3 distinct known non-numeric C7 factors before departing from
        # neutral 0.5 (avoids skewing schools like UCLA that report only not_considered items).
        if len(c7_keys_by_school[s]) >= 3:
            c7_holistic_score[s] = float(np.mean(c7_ratings_by_school[s]))

        sc_adm, sc_sat50 = sc_lookup.get(entry.unitid, (None, None))
        if sc_adm_by_school[s] is None:
            sc_adm_by_school[s] = sc_adm
        if sc_sat50_by_school[s] is None:
            sc_sat50_by_school[s] = sc_sat50

        sc_sat_std = standardize_sat(sc_sat50_by_school[s]) if sc_sat50_by_school[s] is not None else None
        if sat_p50_by_school[s]:
            school_bench = float(np.mean(sat_p50_by_school[s]))
            prior_mu_test_anchor[s] = float(np.clip(school_bench - 0.35, -2.0, 2.5))
        elif sat_mid_by_school[s]:
            school_bench = float(np.mean(sat_mid_by_school[s]))
            prior_mu_test_anchor[s] = float(np.clip(school_bench - 0.35, -2.0, 2.5))
        elif sc_sat_std is not None:
            school_bench = sc_sat_std
            prior_mu_test_anchor[s] = float(np.clip(sc_sat_std - 0.35, -2.0, 2.5))
        else:
            school_bench = 0.0
            prior_mu_test_anchor[s] = 0.0

        for t in range(T):
            if policy_code[s, t] == POLICY_TO_CODE["blind"]:
                q_bench[s, t] = 0.0
            elif cycle_raw_bench[s][t] is not None:
                q_bench[s, t] = float(cycle_raw_bench[s][t])
            elif sc_sat_std is not None:
                q_bench[s, t] = sc_sat_std
            else:
                q_bench[s, t] = school_bench

        adm_ref = sc_adm_by_school[s] if sc_adm_by_school[s] is not None else national_median_adm
        adm_ref = float(np.clip(adm_ref, 0.01, 0.99))
        # Rough academic lift offset so alpha starts near the probit posterior mode.
        rough_lift = 0.7 * 0.55 + 0.5 * max(0.0, float(prior_mu_test_anchor[s]))
        prior_alpha_anchor[s] = float(ndtri(adm_ref) * base_probit_scale - rough_lift)

    return PreparedModelData(
        school_slugs=school_slugs,
        cycle_years=cycle_years,
        S=S,
        T=T,
        is_public=is_public,
        offers_ed=offers_ed,
        offers_ea=offers_ea,
        c7_holistic_score=c7_holistic_score,
        prior_alpha_anchor=prior_alpha_anchor,
        prior_mu_test_anchor=prior_mu_test_anchor,
        q_bench=q_bench,
        obs_mask=obs_mask,
        applied=applied,
        admitted=admitted,
        ed_obs_mask=ed_obs_mask,
        ed_applied=ed_applied,
        ed_admitted=ed_admitted,
        ea_obs_mask=ea_obs_mask,
        ea_applied=ea_applied,
        ea_admitted=ea_admitted,
        res_in_obs_mask=res_in_obs_mask,
        res_in_applied=res_in_applied,
        res_in_admitted=res_in_admitted,
        res_oos_obs_mask=res_oos_obs_mask,
        res_oos_applied=res_oos_applied,
        res_oos_admitted=res_oos_admitted,
        res_intl_obs_mask=res_intl_obs_mask,
        res_intl_applied=res_intl_applied,
        res_intl_admitted=res_intl_admitted,
        policy_code=policy_code,
        sat_p25_obs=sat_p25_obs,
        sat_p50_obs=sat_p50_obs,
        sat_p75_obs=sat_p75_obs,
        sat_p25_mask=sat_p25_mask,
        sat_p50_mask=sat_p50_mask,
        sat_p75_mask=sat_p75_mask,
        pct_sub_obs=pct_sub_obs,
        pct_sub_mask=pct_sub_mask,
        gpa_band_edges=list(GPA_BAND_EDGES),
        gpa_band_props=gpa_band_props,
        gpa_band_mask=gpa_band_mask,
        gpa_basis_code=gpa_basis_code,
        gpa_report_n=gpa_report_n,
    )


def _probit(x: Any) -> Any:
    return 0.5 * (1.0 + pt.erf(x / math.sqrt(2.0)))


def build_betabinomial_table(data: PreparedModelData) -> dict[str, np.ndarray]:
    """Build compact unique (cell, round, residency) BetaBinomial table with 1x per-cycle weights.

    When a school-cycle reports both an early-round split and a residency split (e.g., UVA
    2024-25/2025-26, Georgia Tech 2023-24), each row receives ``lik_weight = 0.5`` so the
    two partitions together contribute 1x total applicant log-likelihood weight instead of 2x.
    """
    S, T = data.S, data.T
    res_all_obs = (
        data.is_public[:, None]
        & data.res_in_obs_mask
        & data.res_oos_obs_mask
        & data.res_intl_obs_mask
    )
    res_any_obs = (
        data.is_public[:, None]
        & (data.res_in_obs_mask | data.res_oos_obs_mask | data.res_intl_obs_mask)
    )
    w_in = np.ones((S, T), dtype="float64")
    w_oos = np.zeros((S, T), dtype="float64")
    w_intl = np.zeros((S, T), dtype="float64")
    res_tot = (data.res_in_applied + data.res_oos_applied + data.res_intl_applied).astype("float64")
    res_valid = res_all_obs & (res_tot > 0.0)
    w_in[res_valid] = data.res_in_applied[res_valid] / res_tot[res_valid]
    w_oos[res_valid] = data.res_oos_applied[res_valid] / res_tot[res_valid]
    w_intl[res_valid] = data.res_intl_applied[res_valid] / res_tot[res_valid]

    app_f = np.maximum(data.applied.astype("float64"), 1.0)
    ed_share = np.where(data.ed_obs_mask & data.obs_mask, data.ed_applied / app_f, 0.0)
    ea_share = np.where(data.ea_obs_mask & data.obs_mask, data.ea_applied / app_f, 0.0)
    rd_share = np.clip(1.0 - ed_share - ea_share, 0.0, 1.0)

    # Disjoint RD / overall residual counts (skip overall when residency split already partitions it)
    has_early = data.ed_obs_mask | data.ea_obs_mask
    rd_applied_arr = data.applied - np.where(data.ed_obs_mask, data.ed_applied, 0) - np.where(data.ea_obs_mask, data.ea_applied, 0)
    rd_admitted_arr = data.admitted - np.where(data.ed_obs_mask, data.ed_admitted, 0) - np.where(data.ea_obs_mask, data.ea_admitted, 0)
    rd_mask = (
        data.obs_mask
        & (has_early | (~res_all_obs))
        & (rd_applied_arr > 0)
        & (rd_admitted_arr >= 0)
        & (rd_admitted_arr <= rd_applied_arr)
    )
    dual_split = has_early & res_any_obs
    cell_lik_weight = np.where(dual_split, 0.5, 1.0).ravel()

    ed_idx = np.flatnonzero(data.ed_obs_mask.ravel())
    ea_idx = np.flatnonzero(data.ea_obs_mask.ravel())
    rd_idx = np.flatnonzero(rd_mask.ravel())
    res_in_idx = np.flatnonzero(data.res_in_obs_mask.ravel())
    res_oos_idx = np.flatnonzero(data.res_oos_obs_mask.ravel())
    res_intl_idx = np.flatnonzero(data.res_intl_obs_mask.ravel())

    # round_kind: 0=RD, 1=ED, 2=EA; res_kind: 0=in_state/none, 1=out_of_state, 2=international
    combo_to_eval: dict[tuple[int, int, int], int] = {}
    eval_cells: list[int] = []
    eval_rounds: list[int] = []
    eval_res: list[int] = []
    bb_cell_list: list[int] = []
    bb_n_list: list[int] = []
    bb_k_list: list[int] = []
    bb_w_list: list[float] = []
    bb_mix_triples: list[tuple[int, int, float]] = []

    def _register_combo(cell_i: int, r_kind: int, res_kind: int) -> int:
        key = (cell_i, r_kind, res_kind)
        if key not in combo_to_eval:
            combo_to_eval[key] = len(eval_cells)
            eval_cells.append(cell_i)
            eval_rounds.append(r_kind)
            eval_res.append(res_kind)
        return combo_to_eval[key]

    def _add_round_obs(flat_idx: np.ndarray, r_kind: int, n_arr: np.ndarray, k_arr: np.ndarray) -> None:
        w_in_f = w_in.ravel()
        w_oos_f = w_oos.ravel()
        w_intl_f = w_intl.ravel()
        n_f = n_arr.ravel()
        k_f = k_arr.ravel()
        for cell_i in flat_idx:
            row_i = len(bb_n_list)
            bb_cell_list.append(int(cell_i))
            bb_n_list.append(int(n_f[cell_i]))
            bb_k_list.append(int(k_f[cell_i]))
            bb_w_list.append(float(cell_lik_weight[cell_i]))
            for res_kind, w_val in ((0, float(w_in_f[cell_i])), (1, float(w_oos_f[cell_i])), (2, float(w_intl_f[cell_i]))):
                if w_val > 0.0:
                    bb_mix_triples.append((row_i, _register_combo(int(cell_i), r_kind, res_kind), w_val))

    def _add_res_obs(flat_idx: np.ndarray, res_kind: int, n_arr: np.ndarray, k_arr: np.ndarray) -> None:
        rd_f = rd_share.ravel()
        ed_f = ed_share.ravel()
        ea_f = ea_share.ravel()
        n_f = n_arr.ravel()
        k_f = k_arr.ravel()
        for cell_i in flat_idx:
            row_i = len(bb_n_list)
            bb_cell_list.append(int(cell_i))
            bb_n_list.append(int(n_f[cell_i]))
            bb_k_list.append(int(k_f[cell_i]))
            bb_w_list.append(float(cell_lik_weight[cell_i]))
            for r_kind, w_val in ((0, float(rd_f[cell_i])), (1, float(ed_f[cell_i])), (2, float(ea_f[cell_i]))):
                if w_val > 0.0:
                    bb_mix_triples.append((row_i, _register_combo(int(cell_i), r_kind, res_kind), w_val))

    _add_round_obs(ed_idx, 1, data.ed_applied, data.ed_admitted)
    _add_round_obs(ea_idx, 2, data.ea_applied, data.ea_admitted)
    _add_round_obs(rd_idx, 0, rd_applied_arr, rd_admitted_arr)
    _add_res_obs(res_in_idx, 0, data.res_in_applied, data.res_in_admitted)
    _add_res_obs(res_oos_idx, 1, data.res_oos_applied, data.res_oos_admitted)
    _add_res_obs(res_intl_idx, 2, data.res_intl_applied, data.res_intl_admitted)

    n_bb = len(bb_n_list)
    n_eval = len(eval_cells)
    mix_mat = np.zeros((n_bb, n_eval), dtype="float64")
    for row_i, col_i, w_val in bb_mix_triples:
        mix_mat[row_i, col_i] = w_val

    return {
        "eval_cells": np.asarray(eval_cells, dtype="int64"),
        "eval_rounds": np.asarray(eval_rounds, dtype="int64"),
        "eval_res": np.asarray(eval_res, dtype="int64"),
        "bb_cells": np.asarray(bb_cell_list, dtype="int64"),
        "bb_n": np.asarray(bb_n_list, dtype="int64"),
        "bb_k": np.asarray(bb_k_list, dtype="int64"),
        "bb_lik_weight": np.asarray(bb_w_list, dtype="float64"),
        "mix_mat": mix_mat,
        "w_oos": w_oos,
        "w_intl": w_intl,
        "ed_share": ed_share,
        "ea_share": ea_share,
    }


def build_pymc_model(data: PreparedModelData, config: ModelConfig) -> pm.Model:
    """Build the vectorized hierarchical latent-index PyMC model."""
    S, T = data.S, data.T
    z1_q, z2_q, log_w_q = make_bivariate_quadrature(config.rho_pool, config.n_quad)
    z1_t = pt.as_tensor_variable(z1_q, dtype="float64")
    z2_t = pt.as_tensor_variable(z2_q, dtype="float64")
    log_w_t = pt.as_tensor_variable(log_w_q, dtype="float64")
    w_q_t = pt.exp(log_w_t)

    is_public_f = data.is_public.astype("float64")
    offers_ed_f = data.offers_ed.astype("float64")
    offers_ea_f = data.offers_ea.astype("float64")

    is_required = (data.policy_code == POLICY_TO_CODE["required"]).astype("float64")
    is_optional = (
        (data.policy_code == POLICY_TO_CODE["optional"])
        | (data.policy_code == POLICY_TO_CODE["flexible"])
    ).astype("float64")
    test_used = (data.policy_code != POLICY_TO_CODE["blind"]).astype("float64")
    miss_active = is_optional

    bb_table = build_betabinomial_table(data)
    eval_cells_arr = bb_table["eval_cells"]
    eval_rounds_arr = bb_table["eval_rounds"]
    eval_res_arr = bb_table["eval_res"]
    bb_n_arr = bb_table["bb_n"]
    bb_k_arr = bb_table["bb_k"]
    bb_w_arr = bb_table["bb_lik_weight"]
    mix_mat_np = bb_table["mix_mat"]
    w_oos = bb_table["w_oos"]
    w_intl = bb_table["w_intl"]
    ed_share = bb_table["ed_share"]
    ea_share = bb_table["ea_share"]
    n_bb = int(bb_n_arr.size)
    n_eval = int(eval_cells_arr.size)

    sat25_idx = np.flatnonzero(data.sat_p25_mask.ravel())
    sat50_idx = np.flatnonzero(data.sat_p50_mask.ravel())
    sat75_idx = np.flatnonzero(data.sat_p75_mask.ravel())
    sub_idx = np.flatnonzero(data.pct_sub_mask.ravel())

    # Precompute integer soft counts for unmasked C11 GPA bands
    c11_idx_all = np.flatnonzero(data.gpa_band_mask.ravel())
    c11_props_flat = data.gpa_band_props.reshape(S * T, -1)
    c11_n_flat = data.gpa_report_n.ravel()
    c11_basis_flat = data.gpa_basis_code.ravel()
    c11_keep_indices: list[int] = []
    c11_counts_list: list[np.ndarray] = []
    c11_conc_list: list[float] = []
    for flat_i in c11_idx_all:
        counts = np.round(c11_props_flat[flat_i] * c11_n_flat[flat_i]).astype("int64")
        if int(counts.sum()) > 0:
            c11_keep_indices.append(int(flat_i))
            c11_counts_list.append(counts)
            c11_conc_list.append(
                35.0 if int(c11_basis_flat[flat_i]) == GPA_BASIS_TO_CODE["weighted_recalculated"] else 50.0
            )
    c11_idx = np.asarray(c11_keep_indices, dtype="int64")
    c11_counts = np.asarray(c11_counts_list, dtype="int64") if c11_keep_indices else np.zeros((0, len(GPA_BAND_KEYS)), dtype="int64")
    c11_n_obs = c11_counts.sum(axis=-1)
    c11_conc = np.asarray(c11_conc_list, dtype="float64")

    coords = {"school": data.school_slugs, "cycle": data.cycle_years}
    with pm.Model(coords=coords) as model:
        # Cycle-to-cycle intercept random walk (non-centered)
        sigma_drift = pm.HalfNormal("sigma_drift", sigma=0.15)
        alpha_0_raw = pm.Normal("alpha_0_raw", mu=0.0, sigma=1.0, shape=(S,))
        alpha_0 = pt.as_tensor_variable(data.prior_alpha_anchor, dtype="float64") + 2.0 * alpha_0_raw
        if T > 1:
            alpha_step_raw = pm.Normal("alpha_step_raw", mu=0.0, sigma=1.0, shape=(S, T - 1))
            alpha_steps = pt.cumsum(sigma_drift * alpha_step_raw, axis=1)
            alpha_mat = pt.concatenate([alpha_0[:, None], alpha_0[:, None] + alpha_steps], axis=1)
        else:
            alpha_mat = alpha_0[:, None]
        alpha = pm.Deterministic("alpha", alpha_mat, dims=("school", "cycle"))

        # Positive academic slopes (hierarchical non-centered LogNormal)
        mu_log_beta_gpa = pm.Normal("mu_log_beta_gpa", mu=math.log(0.90), sigma=0.35)
        tau_log_beta_gpa = pm.HalfNormal("tau_log_beta_gpa", sigma=0.25)
        beta_gpa_raw = pm.Normal("beta_gpa_raw", mu=0.0, sigma=1.0, shape=(S,))
        beta_gpa = pm.Deterministic(
            "beta_gpa",
            pt.exp(mu_log_beta_gpa + tau_log_beta_gpa * beta_gpa_raw),
            dims=("school",),
        )

        mu_log_beta_test = pm.Normal("mu_log_beta_test", mu=math.log(0.75), sigma=0.35)
        tau_log_beta_test = pm.HalfNormal("tau_log_beta_test", sigma=0.25)
        beta_test_raw = pm.Normal("beta_test_raw", mu=0.0, sigma=1.0, shape=(S,))
        beta_test = pm.Deterministic(
            "beta_test",
            pt.exp(mu_log_beta_test + tau_log_beta_test * beta_test_raw),
            dims=("school",),
        )

        # Round offsets (0 for schools not offering ED/EA)
        mu_gamma_ea = pm.Normal("mu_gamma_ea", mu=0.15, sigma=0.35)
        tau_gamma_ea = pm.HalfNormal("tau_gamma_ea", sigma=0.25)
        gamma_ea_raw = pm.Normal("gamma_ea_raw", mu=0.0, sigma=1.0, shape=(S,))
        gamma_ea = pm.Deterministic(
            "gamma_ea",
            pt.as_tensor_variable(offers_ea_f, dtype="float64")
            * (mu_gamma_ea + tau_gamma_ea * gamma_ea_raw),
            dims=("school",),
        )

        mu_gamma_ed = pm.Normal("mu_gamma_ed", mu=0.55, sigma=0.40)
        tau_gamma_ed = pm.HalfNormal("tau_gamma_ed", sigma=0.30)
        gamma_ed_raw = pm.Normal("gamma_ed_raw", mu=0.0, sigma=1.0, shape=(S,))
        gamma_ed = pm.Deterministic(
            "gamma_ed",
            pt.as_tensor_variable(offers_ed_f, dtype="float64")
            * (mu_gamma_ed + tau_gamma_ed * gamma_ed_raw),
            dims=("school",),
        )

        # Residency offsets (anchored to 0 for in-state publics and all non-public schools)
        mu_rho_oos = pm.Normal("mu_rho_oos", mu=-0.45, sigma=0.45)
        tau_rho_oos = pm.HalfNormal("tau_rho_oos", sigma=0.35)
        rho_oos_raw = pm.Normal("rho_oos_raw", mu=0.0, sigma=1.0, shape=(S,))
        rho_oos = pm.Deterministic(
            "rho_oos",
            pt.as_tensor_variable(is_public_f, dtype="float64")
            * (mu_rho_oos + tau_rho_oos * rho_oos_raw),
            dims=("school",),
        )

        mu_rho_intl = pm.Normal("mu_rho_intl", mu=-0.55, sigma=0.45)
        tau_rho_intl = pm.HalfNormal("tau_rho_intl", sigma=0.35)
        rho_intl_raw = pm.Normal("rho_intl_raw", mu=0.0, sigma=1.0, shape=(S,))
        rho_intl = pm.Deterministic(
            "rho_intl",
            pt.as_tensor_variable(is_public_f, dtype="float64")
            * (mu_rho_intl + tau_rho_intl * rho_intl_raw),
            dims=("school",),
        )

        # Non-submitter effect (hierarchical around mu_miss with width tau_miss_scale)
        mu_miss = pm.Normal("mu_miss", mu=-0.15, sigma=0.25)
        delta_miss_raw = pm.Normal("delta_miss_raw", mu=0.0, sigma=1.0, shape=(S, T))
        delta_miss = pm.Deterministic(
            "delta_miss",
            mu_miss + config.tau_miss_scale * delta_miss_raw,
            dims=("school", "cycle"),
        )

        # Holistic residual SD (weakly modulated by non-numeric C7 score)
        c7_shift = 0.20 * (data.c7_holistic_score - 0.5)
        sigma_h_raw = pm.Normal("sigma_h_raw", mu=0.0, sigma=1.0, shape=(S,))
        sigma_h = pm.Deterministic(
            "sigma_h",
            pt.exp(
                math.log(config.sigma_h_base)
                + pt.as_tensor_variable(c7_shift, dtype="float64")
                + 0.18 * sigma_h_raw
            ),
            dims=("school",),
        )

        # Strategic test-optional score submission parameters
        kappa0 = pm.Normal("kappa0", mu=0.35, sigma=0.60)
        kappa1 = pm.TruncatedNormal(
            "kappa1",
            mu=config.kappa1_prior_mean,
            sigma=config.kappa1_prior_sd,
            lower=0.05,
        )

        # Applicant pool locations and mildly varying spreads
        mu_gpa_raw = pm.Normal("mu_gpa_raw", mu=0.0, sigma=1.0, shape=(S,))
        mu_gpa = pm.Deterministic("mu_gpa", 0.55 + 0.50 * mu_gpa_raw, dims=("school",))

        mu_test_raw = pm.Normal("mu_test_raw", mu=0.0, sigma=1.0, shape=(S,))
        mu_test = pm.Deterministic(
            "mu_test",
            pt.as_tensor_variable(data.prior_mu_test_anchor, dtype="float64") + 0.55 * mu_test_raw,
            dims=("school",),
        )

        sigma_pool_gpa_raw = pm.Normal("sigma_pool_gpa_raw", mu=0.0, sigma=1.0, shape=(S,))
        sigma_pool_gpa = pt.exp(math.log(0.60) + 0.18 * sigma_pool_gpa_raw)

        sigma_pool_test_raw = pm.Normal("sigma_pool_test_raw", mu=0.0, sigma=1.0, shape=(S,))
        sigma_pool_test = pt.exp(math.log(0.60) + 0.22 * sigma_pool_test_raw)

        # C11 GPA basis shifts (applied only to truncated_4.0 / weighted_recalculated)
        mu_trunc_gpa = pm.HalfNormal("mu_trunc_gpa", sigma=0.35)
        mu_weighted_gpa = pm.HalfNormal("mu_weighted_gpa", sigma=0.80)

        # Overdispersion and yield-distortion scale parameters
        log_nu = pm.Normal("log_nu", mu=math.log(2000.0), sigma=0.70)
        nu = pt.exp(log_nu)
        yield_disp = pm.LogNormal(
            "yield_disp",
            mu=math.log(config.yield_disp_scale),
            sigma=0.20,
        )

        # Vectorized quadrature grid over (S, T, K)
        z_gpa_stk = pt.broadcast_to(
            mu_gpa[:, None, None] + sigma_pool_gpa[:, None, None] * z1_t[None, None, :],
            (S, T, z1_q.size),
        )
        z_test_stk = pt.broadcast_to(
            mu_test[:, None, None] + sigma_pool_test[:, None, None] * z2_t[None, None, :],
            (S, T, z2_q.size),
        )

        denom_stk = pt.sqrt(1.0 + sigma_h[:, None, None] ** 2)
        test_used_t = pt.as_tensor_variable(test_used, dtype="float64")
        miss_active_t = pt.as_tensor_variable(miss_active, dtype="float64")
        is_req_t = pt.as_tensor_variable(is_required, dtype="float64")
        is_opt_t = pt.as_tensor_variable(is_optional, dtype="float64")
        q_bench_t = pt.as_tensor_variable(data.q_bench, dtype="float64")

        p_sub_opt = pm.math.sigmoid(kappa0 + kappa1 * (z_test_stk - q_bench_t[:, :, None]))
        p_sub_stk = is_req_t[:, :, None] + is_opt_t[:, :, None] * p_sub_opt

        base_eta = alpha[:, :, None] + beta_gpa[:, None, None] * z_gpa_stk
        test_term = test_used_t[:, :, None] * beta_test[:, None, None] * z_test_stk
        miss_term = (
            test_used_t[:, :, None] * beta_test[:, None, None] * mu_test[:, None, None]
            + miss_active_t[:, :, None] * delta_miss[:, :, None]
        )
        n_cells = S * T
        n_quad_pts = z1_q.size

        base_eta_flat = pt.reshape(base_eta, (n_cells, n_quad_pts))
        test_term_flat = pt.reshape(test_term, (n_cells, n_quad_pts))
        miss_term_flat = pt.reshape(miss_term, (n_cells, 1))
        denom_flat = pt.reshape(pt.broadcast_to(denom_stk, (S, T, n_quad_pts)), (n_cells, n_quad_pts))
        p_sub_flat = pt.reshape(p_sub_stk, (n_cells, n_quad_pts))

        # Single-pass compact BetaBinomial likelihood across all disjoint round & residency counts
        if n_bb > 0 and n_eval > 0:
            zero_s = pt.zeros((S,), dtype="float64")
            round_offsets_mat = pt.stack([zero_s, gamma_ed, gamma_ea], axis=0)  # (3, S)
            res_offsets_mat = pt.stack([zero_s, rho_oos, rho_intl], axis=0)  # (3, S)
            eval_school_idx = eval_cells_arr // T
            eval_offset = (
                round_offsets_mat[eval_rounds_arr, eval_school_idx]
                + res_offsets_mat[eval_res_arr, eval_school_idx]
            )
            eta_m1_eval = base_eta_flat[eval_cells_arr] + eval_offset[:, None] + test_term_flat[eval_cells_arr]
            eta_m0_eval = base_eta_flat[eval_cells_arr] + eval_offset[:, None] + miss_term_flat[eval_cells_arr]
            p_m1_eval = _probit(eta_m1_eval / denom_flat[eval_cells_arr])
            p_m0_eval = _probit(eta_m0_eval / denom_flat[eval_cells_arr])
            p_sub_eval = p_sub_flat[eval_cells_arr]
            eval_rates = pt.sum(w_q_t[None, :] * (p_sub_eval * p_m1_eval + (1.0 - p_sub_eval) * p_m0_eval), axis=-1)

            mix_mat_t = pt.as_tensor_variable(mix_mat_np, dtype="float64")
            bb_probs = pt.clip(pt.dot(mix_mat_t, eval_rates), 1e-5, 1.0 - 1e-5)
            bb_dist = pm.BetaBinomial.dist(
                n=bb_n_arr,
                alpha=bb_probs * nu,
                beta=(1.0 - bb_probs) * nu,
            )
            bb_w_t = pt.as_tensor_variable(bb_w_arr, dtype="float64")
            pm.Potential("admit_counts_lik", pt.sum(bb_w_t * pm.logp(bb_dist, bb_k_arr)))

        # Single-pass pooled node weights for enrolled/admitted score & GPA marginals
        ed_share_t = pt.as_tensor_variable(ed_share, dtype="float64")
        ea_share_t = pt.as_tensor_variable(ea_share, dtype="float64")
        w_oos_t = pt.as_tensor_variable(w_oos, dtype="float64")
        w_intl_t = pt.as_tensor_variable(w_intl, dtype="float64")
        marginal_cells = np.unique(np.concatenate([sat25_idx, sat50_idx, sat75_idx, sub_idx, c11_idx]))
        if marginal_cells.size > 0:
            avg_offset = pt.reshape(
                ed_share_t * gamma_ed[:, None]
                + ea_share_t * gamma_ea[:, None]
                + w_oos_t * rho_oos[:, None]
                + w_intl_t * rho_intl[:, None],
                (n_cells,),
            )
            avg_offset_sel = avg_offset[marginal_cells]
            eta_m1_avg = base_eta_flat[marginal_cells] + avg_offset_sel[:, None] + test_term_flat[marginal_cells]
            eta_m0_avg = base_eta_flat[marginal_cells] + avg_offset_sel[:, None] + miss_term_flat[marginal_cells]
            p_m1_avg = _probit(eta_m1_avg / denom_flat[marginal_cells])
            p_m0_avg = _probit(eta_m0_avg / denom_flat[marginal_cells])
            p_sub_marg = p_sub_flat[marginal_cells]
            p_node_avg = p_sub_marg * p_m1_avg + (1.0 - p_sub_marg) * p_m0_avg
            w_all_marg = w_q_t[None, :] * p_node_avg

            cell_pos = {int(c): i for i, c in enumerate(marginal_cells.tolist())}

            # Smooth conditional enrolled SAT quantile CDF likelihood (m=1 submitters)
            if sat25_idx.size > 0 or sat50_idx.size > 0 or sat75_idx.size > 0:
                h_sat = 0.09
                w_sub_marg = w_q_t[None, :] * p_sub_marg * p_m1_avg
                w_sub_norm = w_sub_marg / (pt.sum(w_sub_marg, axis=-1, keepdims=True) + 1e-12)
                z_test_marg = pt.reshape(z_test_stk, (n_cells, n_quad_pts))[marginal_cells]

                for label, idx, q_obs_arr, target_q in (
                    ("sat_p25_cdf", sat25_idx, data.sat_p25_obs, 0.25),
                    ("sat_p50_cdf", sat50_idx, data.sat_p50_obs, 0.50),
                    ("sat_p75_cdf", sat75_idx, data.sat_p75_obs, 0.75),
                ):
                    if idx.size == 0:
                        continue
                    pos = np.asarray([cell_pos[int(c)] for c in idx], dtype="int64")
                    q_vals = pt.as_tensor_variable(q_obs_arr.ravel()[idx], dtype="float64")
                    cdf_pred = pt.sum(
                        w_sub_norm[pos] * _probit((q_vals[:, None] - z_test_marg[pos]) / h_sat),
                        axis=-1,
                    )
                    pm.Normal(
                        label,
                        mu=cdf_pred,
                        sigma=yield_disp,
                        observed=np.full(idx.size, target_q, dtype="float64"),
                    )

            # Submitted-score fraction likelihood for optional / flexible schools
            if sub_idx.size > 0:
                sub_pos = np.asarray([cell_pos[int(c)] for c in sub_idx], dtype="int64")
                p_sub_given_admit = pt.sum(w_all_marg[sub_pos] * p_sub_marg[sub_pos], axis=-1) / (
                    pt.sum(w_all_marg[sub_pos], axis=-1) + 1e-12
                )
                policy_flat = data.policy_code.ravel()[sub_idx]
                sigma_sub = np.where(policy_flat == POLICY_TO_CODE["flexible"], 0.12, 0.08)
                pm.Normal(
                    "pct_submitting_obs",
                    mu=p_sub_given_admit,
                    sigma=sigma_sub,
                    observed=data.pct_sub_obs.ravel()[sub_idx],
                )

            # Smooth enrolled GPA band likelihood (CDS C11) with basis handling
            if c11_idx.size > 0:
                h_gpa = 0.22
                c11_pos = np.asarray([cell_pos[int(c)] for c in c11_idx], dtype="int64")
                basis_sel = data.gpa_basis_code.ravel()[c11_idx]
                is_trunc = pt.as_tensor_variable((basis_sel == GPA_BASIS_TO_CODE["truncated_4.0"]).astype("float64"))
                is_weighted = pt.as_tensor_variable((basis_sel == GPA_BASIS_TO_CODE["weighted_recalculated"]).astype("float64"))
                shift_sel = is_trunc * mu_trunc_gpa + is_weighted * mu_weighted_gpa

                z_gpa_flat = pt.reshape(z_gpa_stk, (n_cells, n_quad_pts))
                z_gpa_sel = z_gpa_flat[c11_idx] + shift_sel[:, None]
                w_enr_sel = w_all_marg[c11_pos]
                w_enr_norm = w_enr_sel / (pt.sum(w_enr_sel, axis=-1, keepdims=True) + 1e-12)

                cuts_t = pt.as_tensor_variable(np.asarray(_GPA_CUTPOINTS_STD, dtype="float64"))
                cdf_cuts = _probit((cuts_t[None, None, :] - z_gpa_sel[:, :, None]) / h_gpa)
                band_node_probs = pt.concatenate(
                    [
                        1.0 - cdf_cuts[:, :, 0:1],
                        cdf_cuts[:, :, 0:1] - cdf_cuts[:, :, 1:2],
                        cdf_cuts[:, :, 1:2] - cdf_cuts[:, :, 2:3],
                        cdf_cuts[:, :, 2:3] - cdf_cuts[:, :, 3:4],
                        cdf_cuts[:, :, 3:4] - cdf_cuts[:, :, 4:5],
                        cdf_cuts[:, :, 4:5] - cdf_cuts[:, :, 5:6],
                        cdf_cuts[:, :, 5:6],
                    ],
                    axis=-1,
                )
                band_probs = pt.sum(w_enr_norm[:, :, None] * band_node_probs, axis=1)
                band_probs = band_probs + 1e-4
                band_probs = band_probs / pt.sum(band_probs, axis=-1, keepdims=True)

                conc_t = pt.as_tensor_variable(c11_conc, dtype="float64")
                pm.DirichletMultinomial(
                    "c11_gpa_bands",
                    n=c11_n_obs,
                    a=conc_t[:, None] * band_probs,
                    observed=c11_counts,
                )

    return model


def _extract_worst_stat(obj: Any, reducer: str) -> tuple[float, str | None]:
    """Extract worst finite scalar and its variable name across ArviZ 1.4 outputs."""
    worst_val = float("nan")
    worst_var: str | None = None
    if hasattr(obj, "data_vars"):
        items = [(str(var), np.asarray(obj[var], dtype="float64").ravel()) for var in obj.data_vars]
    elif hasattr(obj, "values"):
        items = [("value", np.asarray(obj.values, dtype="float64").ravel())]
    else:
        items = [("value", np.asarray(obj, dtype="float64").ravel())]

    for var_name, flat in items:
        finite = flat[np.isfinite(flat)]
        if finite.size == 0:
            continue
        candidate = float(np.max(finite) if reducer == "max" else np.min(finite))
        if not math.isfinite(worst_val) or (
            (reducer == "max" and candidate > worst_val)
            or (reducer == "min" and candidate < worst_val)
        ):
            worst_val = candidate
            worst_var = var_name
    return worst_val, worst_var


def _extract_scalar_stat(obj: Any, reducer: str) -> float:
    """Extract a finite scalar across ArviZ 1.4 DataTree/Dataset outputs."""
    val, _ = _extract_worst_stat(obj, reducer)
    return val


def sample_model(model: pm.Model, config: ModelConfig) -> tuple[Any, dict[str, Any]]:
    """Run NUTS sampling and return ``(DataTree, diagnostics)`` using ArviZ 1.4 APIs."""
    start = time.perf_counter()
    with model:
        dt = pm.sample(
            draws=config.draws,
            tune=config.tune,
            chains=config.chains,
            cores=1,
            target_accept=config.target_accept,
            random_seed=config.random_seed,
            progressbar=False,
        )
    elapsed = time.perf_counter() - start

    # Scan ALL posterior variables (canonical + auxiliary) so mixing issues in nuisance
    # parameters (log_nu, yield_disp, mu_trunc_gpa, mu_weighted_gpa, sigma_pool_*, etc.)
    # are always surfaced; constant-zero masked slices yield NaN and are skipped.
    all_vars = list(dt["posterior"].data_vars)
    rhat_obj = az.rhat(dt, var_names=all_vars)
    ess_obj = az.ess(dt, method="bulk", var_names=all_vars)
    bfmi_raw = az.bfmi(dt)

    diverging = np.asarray(dt["sample_stats"]["diverging"])
    n_divergences = int(np.sum(diverging))
    max_rhat, worst_rhat_var = _extract_worst_stat(rhat_obj, "max")
    min_ess_bulk, worst_ess_var = _extract_worst_stat(ess_obj, "min")
    min_bfmi = _extract_scalar_stat(bfmi_raw, "min")

    diagnostics: dict[str, Any] = {
        "config_name": config.name,
        "max_rhat": max_rhat,
        "worst_rhat_var": worst_rhat_var,
        "min_ess_bulk": min_ess_bulk,
        "worst_ess_var": worst_ess_var,
        "n_divergences": n_divergences,
        "min_bfmi": min_bfmi,
        "elapsed_seconds": float(elapsed),
    }
    return dt, diagnostics
