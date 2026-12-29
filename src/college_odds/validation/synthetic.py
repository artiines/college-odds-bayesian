"""Synthetic ground-truth recovery validation for the hierarchical latent-index model.

Generates a realistic 15-school x 3-cycle applicant-level cohort under the exact
probit + holistic-noise + strategic test-optional submission DGP, aggregates it into
CDS-like marginals with realistic missingness and mixed GPA reporting bases, refits
the PyMC model, and quantifies bias, MAE, RMSE, and credible-interval coverage.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr

from college_odds.data.schemas import SchoolRegistryEntry
from college_odds.model.latent_index import (
    CANONICAL_POSTERIOR_VARS,
    GPA_BAND_KEYS,
    POLICY_TO_CODE,
    PreparedModelData,
    _GPA_CUTPOINTS_STD,
    build_pymc_model,
    prepare_model_data,
    sample_model,
)
from college_odds.model.priors import ModelConfig
from college_odds.model.transforms import (
    REFERENCE_SAT_MEAN,
    REFERENCE_SAT_SD,
    make_bivariate_quadrature,
    standardize_sat,
)

TRACKED_RECOVERY_VARS: tuple[str, ...] = (
    "alpha",
    "beta_gpa",
    "beta_test",
    "gamma_ed",
    "rho_oos",
    "mu_test",
    "kappa1",
)

_DEFAULT_CYCLE_YEARS: tuple[str, ...] = ("2023-24", "2024-25", "2025-26")

_C7_PRESETS: tuple[dict[str, str], ...] = (
    {
        "c7_essay": "very_important",
        "c7_recommendations": "very_important",
        "c7_extracurriculars": "very_important",
        "c7_character": "very_important",
    },
    {
        "c7_essay": "very_important",
        "c7_recommendations": "important",
        "c7_extracurriculars": "important",
        "c7_character": "important",
    },
    {
        "c7_essay": "important",
        "c7_recommendations": "important",
        "c7_extracurriculars": "considered",
        "c7_character": "considered",
    },
    {
        "c7_essay": "unknown",
        "c7_recommendations": "unknown",
        "c7_extracurriculars": "unknown",
        "c7_character": "unknown",
    },
)


@dataclass(frozen=True)
class _SchoolBlueprint:
    slug: str
    name: str
    state: str
    control: str  # "private" | "public"
    archetype: str
    offers_ed: bool
    offers_ea: bool
    ea_reported: bool
    policies: tuple[str, str, str]
    gpa_basis: str
    missing_c11_cycles: tuple[int, ...] = ()
    missing_ed_cycles: tuple[int, ...] = ()
    missing_res_cycles: tuple[int, ...] = ()
    missing_act_pct_cycles: tuple[int, ...] = ()
    target_adm_rate: float = 0.14
    mu_test_true: float = 1.80
    mu_gpa_true: float = 0.65
    c7_preset_idx: int = 0


_SCHOOL_BLUEPRINTS: tuple[_SchoolBlueprint, ...] = (
    _SchoolBlueprint(
        slug="req-priv-ed-1",
        name="Synthetic Req Private 1",
        state="MA",
        control="private",
        archetype="test_required_private",
        offers_ed=True,
        offers_ea=False,
        ea_reported=False,
        policies=("required", "required", "required"),
        gpa_basis="unweighted_4.0",
        target_adm_rate=0.07,
        mu_test_true=1.55,
        mu_gpa_true=0.78,
        c7_preset_idx=0,
    ),
    _SchoolBlueprint(
        slug="req-priv-ed-2",
        name="Synthetic Req Private 2",
        state="NJ",
        control="private",
        archetype="test_required_private",
        offers_ed=True,
        offers_ea=False,
        ea_reported=False,
        policies=("required", "required", "required"),
        gpa_basis="truncated_4.0",
        target_adm_rate=0.09,
        mu_test_true=1.48,
        mu_gpa_true=0.72,
        c7_preset_idx=0,
    ),
    _SchoolBlueprint(
        slug="req-priv-ea-unrep",
        name="Synthetic Req Private EA Unrep",
        state="DC",
        control="private",
        archetype="test_required_ea_unreported",
        offers_ed=False,
        offers_ea=True,
        ea_reported=False,
        policies=("required", "required", "required"),
        gpa_basis="unknown",
        missing_c11_cycles=(0, 1, 2),
        target_adm_rate=0.11,
        mu_test_true=1.42,
        mu_gpa_true=0.68,
        c7_preset_idx=1,
    ),
    _SchoolBlueprint(
        slug="sw-priv-1",
        name="Synthetic Switcher Private 1",
        state="RI",
        control="private",
        archetype="policy_switcher_private",
        offers_ed=True,
        offers_ea=False,
        ea_reported=False,
        policies=("optional", "optional", "required"),
        gpa_basis="unweighted_4.0",
        target_adm_rate=0.08,
        mu_test_true=1.50,
        mu_gpa_true=0.74,
        c7_preset_idx=0,
    ),
    _SchoolBlueprint(
        slug="sw-priv-2",
        name="Synthetic Switcher Private 2",
        state="CT",
        control="private",
        archetype="policy_switcher_ea_unreported",
        offers_ed=False,
        offers_ea=True,
        ea_reported=False,
        policies=("optional", "required", "required"),
        gpa_basis="truncated_4.0",
        target_adm_rate=0.06,
        mu_test_true=1.58,
        mu_gpa_true=0.80,
        c7_preset_idx=0,
    ),
    _SchoolBlueprint(
        slug="opt-priv-ed-1",
        name="Synthetic Opt Private 1",
        state="NY",
        control="private",
        archetype="test_optional_ed_private",
        offers_ed=True,
        offers_ea=False,
        ea_reported=False,
        policies=("optional", "optional", "optional"),
        gpa_basis="unweighted_4.0",
        target_adm_rate=0.12,
        mu_test_true=1.38,
        mu_gpa_true=0.66,
        c7_preset_idx=1,
    ),
    _SchoolBlueprint(
        slug="opt-priv-ed-2",
        name="Synthetic Opt Private 2",
        state="PA",
        control="private",
        archetype="test_optional_ed_private",
        offers_ed=True,
        offers_ea=False,
        ea_reported=False,
        policies=("optional", "optional", "optional"),
        gpa_basis="weighted_recalculated",
        target_adm_rate=0.15,
        mu_test_true=1.30,
        mu_gpa_true=0.60,
        c7_preset_idx=1,
    ),
    _SchoolBlueprint(
        slug="opt-priv-ed-ea",
        name="Synthetic Opt Private ED EA",
        state="IL",
        control="private",
        archetype="test_optional_ed_ea_private",
        offers_ed=True,
        offers_ea=True,
        ea_reported=True,
        policies=("optional", "optional", "optional"),
        gpa_basis="truncated_4.0",
        target_adm_rate=0.10,
        mu_test_true=1.44,
        mu_gpa_true=0.70,
        c7_preset_idx=0,
    ),
    _SchoolBlueprint(
        slug="opt-priv-miss-c11",
        name="Synthetic Opt Private No C11",
        state="MO",
        control="private",
        archetype="test_optional_ed_private",
        offers_ed=True,
        offers_ea=False,
        ea_reported=False,
        policies=("optional", "optional", "optional"),
        gpa_basis="unknown",
        missing_c11_cycles=(0, 1, 2),
        target_adm_rate=0.16,
        mu_test_true=1.26,
        mu_gpa_true=0.58,
        c7_preset_idx=1,
    ),
    _SchoolBlueprint(
        slug="opt-priv-partial-act",
        name="Synthetic Opt Private Partial ACT",
        state="NC",
        control="private",
        archetype="test_optional_ed_private",
        offers_ed=True,
        offers_ea=False,
        ea_reported=False,
        policies=("optional", "optional", "optional"),
        gpa_basis="weighted_recalculated",
        missing_c11_cycles=(0,),
        missing_act_pct_cycles=(2,),
        target_adm_rate=0.13,
        mu_test_true=1.34,
        mu_gpa_true=0.62,
        c7_preset_idx=2,
    ),
    _SchoolBlueprint(
        slug="blind-pub-1",
        name="Synthetic Blind Public 1",
        state="CA",
        control="public",
        archetype="test_blind_uc",
        offers_ed=False,
        offers_ea=False,
        ea_reported=False,
        policies=("blind", "blind", "blind"),
        gpa_basis="unweighted_4.0",
        missing_res_cycles=(2,),
        target_adm_rate=0.17,
        mu_test_true=1.24,
        mu_gpa_true=0.68,
        c7_preset_idx=3,
    ),
    _SchoolBlueprint(
        slug="blind-pub-2",
        name="Synthetic Blind Public 2",
        state="CA",
        control="public",
        archetype="test_blind_uc",
        offers_ed=False,
        offers_ea=False,
        ea_reported=False,
        policies=("blind", "blind", "blind"),
        gpa_basis="unknown",
        missing_c11_cycles=(0, 1, 2),
        target_adm_rate=0.22,
        mu_test_true=1.14,
        mu_gpa_true=0.56,
        c7_preset_idx=3,
    ),
    _SchoolBlueprint(
        slug="opt-pub-dual",
        name="Synthetic Opt Public Dual Split",
        state="VA",
        control="public",
        archetype="public_flagship",
        offers_ed=True,
        offers_ea=True,
        ea_reported=True,
        policies=("optional", "optional", "optional"),
        gpa_basis="weighted_recalculated",
        missing_ed_cycles=(0,),
        target_adm_rate=0.20,
        mu_test_true=1.22,
        mu_gpa_true=0.64,
        c7_preset_idx=2,
    ),
    _SchoolBlueprint(
        slug="req-pub-ea",
        name="Synthetic Req Public EA",
        state="GA",
        control="public",
        archetype="public_flagship",
        offers_ed=False,
        offers_ea=True,
        ea_reported=True,
        policies=("required", "required", "required"),
        gpa_basis="truncated_4.0",
        missing_res_cycles=(0,),
        target_adm_rate=0.19,
        mu_test_true=1.28,
        mu_gpa_true=0.66,
        c7_preset_idx=2,
    ),
    _SchoolBlueprint(
        slug="opt-pub-unrep-ea",
        name="Synthetic Opt Public Unrep EA",
        state="MI",
        control="public",
        archetype="public_flagship",
        offers_ed=False,
        offers_ea=True,
        ea_reported=False,
        policies=("optional", "optional", "optional"),
        gpa_basis="unweighted_4.0",
        missing_c11_cycles=(1,),
        target_adm_rate=0.25,
        mu_test_true=1.12,
        mu_gpa_true=0.58,
        c7_preset_idx=2,
    ),
)

_C7_SCORE_MAP: dict[str, float] = {
    "very_important": 1.0,
    "important": 0.70,
    "considered": 0.35,
    "not_considered": 0.0,
}


def _cycle_years_for_n(n_cycles: int) -> list[str]:
    if n_cycles <= len(_DEFAULT_CYCLE_YEARS):
        return list(_DEFAULT_CYCLE_YEARS[:n_cycles])
    years = list(_DEFAULT_CYCLE_YEARS)
    start_year = 2026
    while len(years) < n_cycles:
        years.append(f"{start_year}-{str(start_year + 1)[-2:]}")
        start_year += 1
    return years


def _blueprints_for_n(n_schools: int) -> list[_SchoolBlueprint]:
    if n_schools <= len(_SCHOOL_BLUEPRINTS):
        return list(_SCHOOL_BLUEPRINTS[:n_schools])
    out: list[_SchoolBlueprint] = list(_SCHOOL_BLUEPRINTS)
    idx = 0
    while len(out) < n_schools:
        base = _SCHOOL_BLUEPRINTS[idx % len(_SCHOOL_BLUEPRINTS)]
        out.append(
            _SchoolBlueprint(
                slug=f"{base.slug}-x{len(out)}",
                name=f"{base.name} Extra {len(out)}",
                state=base.state,
                control=base.control,
                archetype=base.archetype,
                offers_ed=base.offers_ed,
                offers_ea=base.offers_ea,
                ea_reported=base.ea_reported,
                policies=base.policies,
                gpa_basis=base.gpa_basis,
                missing_c11_cycles=base.missing_c11_cycles,
                missing_ed_cycles=base.missing_ed_cycles,
                missing_res_cycles=base.missing_res_cycles,
                missing_act_pct_cycles=base.missing_act_pct_cycles,
                target_adm_rate=base.target_adm_rate,
                mu_test_true=base.mu_test_true,
                mu_gpa_true=base.mu_gpa_true,
                c7_preset_idx=base.c7_preset_idx,
            )
        )
        idx += 1
    return out


def _policy_for_cycle(bp: _SchoolBlueprint, t: int, n_cycles: int) -> str:
    if t < len(bp.policies):
        return bp.policies[t]
    return bp.policies[-1] if n_cycles > 0 else "optional"


def _c7_holistic_mean(preset: dict[str, str]) -> float:
    scores = [_C7_SCORE_MAP[v] for v in preset.values() if v in _C7_SCORE_MAP]
    if len(scores) < 3:
        return 0.5
    return float(np.mean(scores))


def _solve_alpha0(
    target_rate: float,
    beta_gpa: float,
    beta_test: float,
    gamma_ed: float,
    gamma_ea: float,
    rho_oos: float,
    rho_intl: float,
    delta_miss0: float,
    sigma_h: float,
    mu_gpa: float,
    mu_test: float,
    sigma_pool_gpa: float,
    sigma_pool_test: float,
    rho_pool: float,
    policy0: str,
    ed_prob: float,
    ea_prob: float,
    oos_prob: float,
    intl_prob: float,
    kappa0: float,
    kappa1: float,
) -> float:
    """Bisect alpha_0 so the quadrature-expected cycle-0 admit rate matches target_rate."""
    z1, z2, log_w = make_bivariate_quadrature(rho_pool, n_per_axis=11)
    w = np.exp(log_w)
    zg = mu_gpa + sigma_pool_gpa * z1
    zt = mu_test + sigma_pool_test * z2
    denom = math.sqrt(1.0 + sigma_h * sigma_h)
    avg_round = ed_prob * gamma_ed + ea_prob * gamma_ea
    avg_res = oos_prob * rho_oos + intl_prob * rho_intl
    q0 = mu_test + 0.35

    if policy0 == "required":
        p_sub = np.ones_like(zt)
        test_active = 1.0
        miss_active = 0.0
    elif policy0 == "blind":
        p_sub = np.zeros_like(zt)
        test_active = 0.0
        miss_active = 0.0
    else:
        p_sub = expit(kappa0 + kappa1 * (zt - q0))
        test_active = 1.0
        miss_active = 1.0

    def _expected_rate(a: float) -> float:
        base = a + beta_gpa * zg + avg_round + avg_res
        p1 = ndtr((base + test_active * beta_test * zt) / denom)
        p0 = ndtr((base + test_active * beta_test * mu_test + miss_active * delta_miss0) / denom)
        return float(np.sum(w * (p_sub * p1 + (1.0 - p_sub) * p0)))

    lo, hi = -10.0, 5.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _expected_rate(mid) < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bin_gpa_to_bands(z_gpa_values: np.ndarray) -> dict[str, float]:
    """Bin standardized GPA values onto the 7 contiguous CDS C11 bands."""
    if z_gpa_values.size == 0:
        return {}
    # _GPA_CUTPOINTS_STD is descending: [3.995, 3.745, 3.495, 3.245, 2.995, 2.495] in z units.
    cuts = np.asarray(_GPA_CUTPOINTS_STD, dtype=float)
    counts = np.zeros(len(GPA_BAND_KEYS), dtype=float)
    counts[0] = np.sum(z_gpa_values >= cuts[0])
    for idx in range(1, len(cuts)):
        counts[idx] = np.sum((z_gpa_values < cuts[idx - 1]) & (z_gpa_values >= cuts[idx]))
    counts[-1] = np.sum(z_gpa_values < cuts[-1])
    total = float(counts.sum())
    if total <= 0.0:
        return {}
    props = counts / total
    return {key: round(float(props[i]), 6) for i, key in enumerate(GPA_BAND_KEYS)}


def _round_sat_10(z_vals: np.ndarray) -> np.ndarray:
    """Map standardized SAT z-scores to realistic clamped College Board 10-pt scores."""
    raw = REFERENCE_SAT_MEAN + REFERENCE_SAT_SD * z_vals
    return np.clip(np.round(raw / 10.0) * 10.0, 400.0, 1600.0)


def _round_nested(val: Any, digits: int = 5) -> Any:
    if isinstance(val, dict):
        return {k: _round_nested(v, digits) for k, v in val.items()}
    if isinstance(val, list):
        return [_round_nested(v, digits) for v in val]
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return round(fval, digits) if math.isfinite(fval) else None
    return val


def simulate_synthetic_records(
    n_schools: int = 15,
    n_cycles: int = 3,
    n_applicants_per_school: int = 12000,
    seed: int = 123,
) -> tuple[PreparedModelData, dict[str, np.ndarray], dict[str, Any]]:
    """Simulate individual applicants, aggregate into CDS tables, and prepare PyMC data.

    Returns ``(prepared_data, truth_dict, sim_stats)`` where ``truth_dict`` holds all
    14 canonical variables and ``sim_stats`` carries cell-level selection checks and
    auxiliary simulation metadata.
    """
    if n_schools < 1 or n_cycles < 1 or n_applicants_per_school < 200:
        raise ValueError("Require n_schools >= 1, n_cycles >= 1, n_applicants_per_school >= 200")

    rng = np.random.default_rng(seed)
    blueprints = _blueprints_for_n(n_schools)
    cycle_years = _cycle_years_for_n(n_cycles)
    S, T = n_schools, n_cycles

    rho_pool = 0.55
    sigma_drift_true = 0.06
    kappa0_true = 0.35
    kappa1_true = 1.60
    mu_miss_true = -0.15
    mu_trunc_gpa_true = 0.18
    mu_weighted_gpa_true = 0.45

    is_public = np.array([bp.control == "public" for bp in blueprints], dtype=bool)
    offers_ed = np.array([bp.offers_ed for bp in blueprints], dtype=bool)
    offers_ea = np.array([bp.offers_ea for bp in blueprints], dtype=bool)

    c7_presets = [_C7_PRESETS[bp.c7_preset_idx] for bp in blueprints]
    c7_scores = np.array([_c7_holistic_mean(p) for p in c7_presets], dtype=float)

    beta_gpa_true = np.exp(math.log(0.90) + rng.normal(0.0, 0.16, size=S))
    beta_test_true = np.exp(math.log(0.75) + rng.normal(0.0, 0.16, size=S))
    gamma_ea_true = offers_ea.astype(float) * rng.normal(0.18, 0.10, size=S)
    gamma_ed_true = offers_ed.astype(float) * rng.normal(0.55, 0.12, size=S)
    rho_oos_true = is_public.astype(float) * rng.normal(-0.45, 0.15, size=S)
    rho_intl_true = is_public.astype(float) * rng.normal(-0.55, 0.16, size=S)
    delta_miss_true = mu_miss_true + rng.normal(0.0, 0.16, size=(S, T))
    sigma_h_true = np.exp(
        math.log(0.75) + 0.20 * (c7_scores - 0.5) + rng.normal(0.0, 0.08, size=S)
    )
    mu_gpa_true = np.array([bp.mu_gpa_true for bp in blueprints], dtype=float) + rng.normal(
        0.0, 0.04, size=S
    )
    mu_test_true = np.array([bp.mu_test_true for bp in blueprints], dtype=float) + rng.normal(
        0.0, 0.04, size=S
    )
    sigma_pool_gpa_true = np.exp(math.log(0.60) + rng.normal(0.0, 0.08, size=S))
    sigma_pool_test_true = np.exp(math.log(0.60) + rng.normal(0.0, 0.08, size=S))

    alpha_true = np.zeros((S, T), dtype=float)

    registry: list[SchoolRegistryEntry] = []
    school_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    cell_summaries: list[dict[str, Any]] = []

    sqrt_one_minus_rho2 = math.sqrt(1.0 - rho_pool * rho_pool)

    for s, bp in enumerate(blueprints):
        unitid = 900001 + s
        last_policy = _policy_for_cycle(bp, T - 1, T)
        registry.append(
            SchoolRegistryEntry(
                slug=bp.slug,
                name=bp.name,
                unitid=unitid,
                state=bp.state,
                control=bp.control,  # type: ignore[arg-type]
                archetype=bp.archetype,
                offers_ed=bp.offers_ed,
                offers_ea=bp.offers_ea,
                is_restrictive_ea=bool(bp.offers_ea and not bp.offers_ed and bp.control == "private"),
                announced_2026_27_test_policy=last_policy,  # type: ignore[arg-type]
            )
        )

        # Realistic round & residency applicant shares
        if bp.offers_ed and bp.offers_ea:
            ed_prob, ea_prob = 0.14, 0.42
        elif bp.offers_ed:
            ed_prob, ea_prob = 0.18, 0.0
        elif bp.offers_ea:
            ed_prob, ea_prob = 0.0, 0.45
        else:
            ed_prob, ea_prob = 0.0, 0.0

        if is_public[s]:
            in_prob, oos_prob, intl_prob = 0.56, 0.32, 0.12
        else:
            in_prob, oos_prob, intl_prob = 1.0, 0.0, 0.0

        policy0 = _policy_for_cycle(bp, 0, T)
        alpha_true[s, 0] = _solve_alpha0(
            target_rate=bp.target_adm_rate,
            beta_gpa=float(beta_gpa_true[s]),
            beta_test=float(beta_test_true[s]),
            gamma_ed=float(gamma_ed_true[s]),
            gamma_ea=float(gamma_ea_true[s]),
            rho_oos=float(rho_oos_true[s]),
            rho_intl=float(rho_intl_true[s]),
            delta_miss0=float(delta_miss_true[s, 0]),
            sigma_h=float(sigma_h_true[s]),
            mu_gpa=float(mu_gpa_true[s]),
            mu_test=float(mu_test_true[s]),
            sigma_pool_gpa=float(sigma_pool_gpa_true[s]),
            sigma_pool_test=float(sigma_pool_test_true[s]),
            rho_pool=rho_pool,
            policy0=policy0,
            ed_prob=ed_prob,
            ea_prob=ea_prob,
            oos_prob=oos_prob,
            intl_prob=intl_prob,
            kappa0=kappa0_true,
            kappa1=kappa1_true,
        )
        for t in range(1, T):
            alpha_true[s, t] = alpha_true[s, t - 1] + float(rng.normal(0.0, sigma_drift_true))

        sc_adm_ref: float | None = None
        sc_sat_ref: float | None = None
        prev_q_bench = float(mu_test_true[s] + 0.35)

        for t, cycle_year in enumerate(cycle_years):
            policy = _policy_for_cycle(bp, t, T)
            n_app = n_applicants_per_school

            u1 = rng.standard_normal(n_app)
            u2 = rng.standard_normal(n_app)
            z_gpa = mu_gpa_true[s] + sigma_pool_gpa_true[s] * u1
            z_test = mu_test_true[s] + sigma_pool_test_true[s] * (
                rho_pool * u1 + sqrt_one_minus_rho2 * u2
            )

            # Application round: 0=RD, 1=ED, 2=EA
            u_round = rng.random(n_app)
            round_code = np.zeros(n_app, dtype=np.int64)
            if ed_prob > 0.0:
                round_code[u_round < ed_prob] = 1
            if ea_prob > 0.0:
                round_code[(u_round >= ed_prob) & (u_round < ed_prob + ea_prob)] = 2

            # Residency: 0=in_state/none, 1=out_of_state, 2=international
            if is_public[s]:
                u_res = rng.random(n_app)
                res_code = np.zeros(n_app, dtype=np.int64)
                res_code[(u_res >= in_prob) & (u_res < in_prob + oos_prob)] = 1
                res_code[u_res >= in_prob + oos_prob] = 2
            else:
                res_code = np.zeros(n_app, dtype=np.int64)

            round_off = np.where(
                round_code == 1,
                gamma_ed_true[s],
                np.where(round_code == 2, gamma_ea_true[s], 0.0),
            )
            res_off = np.where(
                res_code == 1,
                rho_oos_true[s],
                np.where(res_code == 2, rho_intl_true[s], 0.0),
            )

            # Score submission indicator m
            if policy == "required":
                m = np.ones(n_app, dtype=bool)
                test_used = 1.0
                miss_active = 0.0
                q_s = prev_q_bench
            elif policy == "blind":
                m = np.zeros(n_app, dtype=bool)
                test_used = 0.0
                miss_active = 0.0
                q_s = 0.0
            else:
                # 2-step fixed point aligns q_s to the school's observed enrolled SAT median.
                test_used = 1.0
                miss_active = 1.0
                q_s = prev_q_bench
                denom = math.sqrt(1.0 + sigma_h_true[s] ** 2)
                for _ in range(2):
                    p_sub_fp = expit(kappa0_true + kappa1_true * (z_test - q_s))
                    eta_m1_fp = (
                        alpha_true[s, t]
                        + beta_gpa_true[s] * z_gpa
                        + round_off
                        + res_off
                        + beta_test_true[s] * z_test
                    )
                    w_sub_fp = p_sub_fp * ndtr(eta_m1_fp / denom)
                    order = np.argsort(z_test)
                    cw = np.cumsum(w_sub_fp[order])
                    if cw[-1] > 0.0:
                        q_s = float(z_test[order[np.searchsorted(cw, 0.5 * cw[-1])]])
                p_sub = expit(kappa0_true + kappa1_true * (z_test - q_s))
                m = rng.random(n_app) < p_sub

            # Exact probit + holistic residual admissions outcome.
            # Non-submitters at test-optional schools are anchored to the school's mean
            # applicant test contribution (beta_test * mu_test) plus residual delta_miss,
            # so delta_miss ~ -0.15 represents a mild omission discount rather than SAT 1018.
            eta = (
                alpha_true[s, t]
                + beta_gpa_true[s] * z_gpa
                + round_off
                + res_off
                + np.where(
                    m,
                    test_used * beta_test_true[s] * z_test,
                    test_used * beta_test_true[s] * mu_test_true[s] + miss_active * delta_miss_true[s, t],
                )
            )
            eps_tot = rng.normal(0.0, math.sqrt(1.0 + sigma_h_true[s] ** 2), size=n_app)
            admitted_mask = (eta + eps_tot) > 0.0
            n_adm = int(admitted_mask.sum())

            # Mild enrolled-vs-admitted yield drift (cross-admit SAT selectivity + ED boost)
            adm_idx = np.flatnonzero(admitted_mask)
            if adm_idx.size > 0:
                yield_logit = (
                    -0.15
                    + 1.60 * (round_code[adm_idx] == 1).astype(float)
                    - 0.12 * (z_test[adm_idx] - (q_s if policy != "blind" else mu_test_true[s]))
                    - 0.05 * (z_gpa[adm_idx] - mu_gpa_true[s])
                )
                enrolled_local = rng.random(adm_idx.size) < expit(yield_logit)
                if not enrolled_local.any():
                    enrolled_local[0] = True
                enr_idx = adm_idx[enrolled_local]
            else:
                enr_idx = np.zeros(0, dtype=np.int64)
            n_enr = int(enr_idx.size)

            # Admitted selection statistics (individual-level truth check)
            adm_m = m[adm_idx] if adm_idx.size > 0 else np.zeros(0, dtype=bool)
            adm_sat_all = _round_sat_10(z_test[adm_idx]) if adm_idx.size > 0 else np.zeros(0)
            adm_sat_sub = adm_sat_all[adm_m]
            enr_m = m[enr_idx] if enr_idx.size > 0 else np.zeros(0, dtype=bool)
            enr_sat_all = _round_sat_10(z_test[enr_idx]) if enr_idx.size > 0 else np.zeros(0)
            enr_sat_sub = enr_sat_all[enr_m]

            cell_summaries.append(
                {
                    "slug": bp.slug,
                    "cycle_year": cycle_year,
                    "test_policy": policy,
                    "n_applied": n_app,
                    "n_admitted": n_adm,
                    "n_enrolled": n_enr,
                    "n_submitted": int(m.sum()),
                    "n_admitted_submitters": int(adm_m.sum()),
                    "n_enrolled_submitters": int(enr_m.sum()),
                    "mean_sat_admitted_all": float(np.mean(adm_sat_all)) if adm_sat_all.size else float("nan"),
                    "mean_sat_admitted_submitters": float(np.mean(adm_sat_sub)) if adm_sat_sub.size else float("nan"),
                    "mean_sat_enrolled_submitters": float(np.mean(enr_sat_sub)) if enr_sat_sub.size else float("nan"),
                    "q_s_true": float(q_s),
                }
            )

            # CDS SAT quantiles & submitter shares
            if policy == "blind" or enr_sat_sub.size < 10:
                sat_p25 = sat_p50 = sat_p75 = np.nan
                pct_sat = 0.0 if policy == "blind" else np.nan
                pct_act = 0.0 if policy == "blind" else np.nan
            else:
                q25, q50, q75 = np.percentile(enr_sat_sub, [25.0, 50.0, 75.0])
                sat_p25 = float(np.clip(np.round(q25 / 10.0) * 10.0, 400.0, 1600.0))
                sat_p50 = float(np.clip(np.round(q50 / 10.0) * 10.0, sat_p25, 1600.0))
                sat_p75 = float(np.clip(np.round(q75 / 10.0) * 10.0, sat_p50, 1600.0))
                prev_q_bench = standardize_sat(sat_p50)
                if policy == "required":
                    pct_sat, pct_act = 0.72, 0.28
                else:
                    total_sub = float(np.clip(np.mean(enr_m), 0.01, 0.99))
                    sat_frac = float(rng.uniform(0.62, 0.78))
                    pct_sat = round(total_sub * sat_frac, 4)
                    pct_act = (
                        np.nan
                        if t in bp.missing_act_pct_cycles
                        else round(total_sub * (1.0 - sat_frac), 4)
                    )

            if t == 0:
                sc_adm_ref = float(
                    np.clip((n_adm / n_app) + rng.normal(0.0, 0.01), 0.01, 0.99)
                )
                sc_sat_ref = float(sat_p50) if math.isfinite(sat_p50) else np.nan

            # Early-round reported counts
            if bp.offers_ed and t not in bp.missing_ed_cycles:
                ed_mask = round_code == 1
                ed_app: float = float(ed_mask.sum())
                ed_adm: float = float((ed_mask & admitted_mask).sum())
            else:
                ed_app = np.nan
                ed_adm = np.nan

            if bp.offers_ea and bp.ea_reported:
                ea_mask = round_code == 2
                ea_app: float = float(ea_mask.sum())
                ea_adm: float = float((ea_mask & admitted_mask).sum())
            else:
                ea_app = np.nan
                ea_adm = np.nan

            # Residency reported counts (publics only, minus injected missing cells)
            if is_public[s] and t not in bp.missing_res_cycles:
                r0_mask = res_code == 0
                r1_mask = res_code == 1
                r2_mask = res_code == 2
                res_in_app: float = float(r0_mask.sum())
                res_in_adm: float = float((r0_mask & admitted_mask).sum())
                res_oos_app: float = float(r1_mask.sum())
                res_oos_adm: float = float((r1_mask & admitted_mask).sum())
                res_intl_app: float = float(r2_mask.sum())
                res_intl_adm: float = float((r2_mask & admitted_mask).sum())
            else:
                res_in_app = res_in_adm = np.nan
                res_oos_app = res_oos_adm = np.nan
                res_intl_app = res_intl_adm = np.nan

            # Enrolled GPA bands (C11) with basis shifts and injected masking
            if t in bp.missing_c11_cycles or bp.gpa_basis == "unknown":
                # Keep one unknown-basis school with populated bands to confirm strict masking.
                if bp.gpa_basis == "unknown" and s % 2 == 0 and enr_idx.size > 0:
                    gpa_bands_json: str | None = json.dumps(_bin_gpa_to_bands(z_gpa[enr_idx]))
                    pct_rep_gpa: float = 0.88
                else:
                    gpa_bands_json = None
                    pct_rep_gpa = np.nan
                c11_masked = True
            else:
                shift = 0.0
                if bp.gpa_basis == "truncated_4.0":
                    shift = mu_trunc_gpa_true
                elif bp.gpa_basis == "weighted_recalculated":
                    shift = mu_weighted_gpa_true
                gpa_bands_json = json.dumps(_bin_gpa_to_bands(z_gpa[enr_idx] + shift))
                pct_rep_gpa = 0.86
                c11_masked = False

            row: dict[str, Any] = {
                "slug": bp.slug,
                "name": bp.name,
                "unitid": unitid,
                "state": bp.state,
                "control": bp.control,
                "offers_ed": bp.offers_ed,
                "offers_ea": bp.offers_ea,
                "residency_applies": bool(is_public[s]),
                "cycle_year": cycle_year,
                "published": True,
                "applied": n_app,
                "admitted": n_adm,
                "enrolled": n_enr,
                "ed_applied": ed_app,
                "ed_admitted": ed_adm,
                "ea_applied": ea_app,
                "ea_admitted": ea_adm,
                "residency_in_state_applied": res_in_app,
                "residency_in_state_admitted": res_in_adm,
                "residency_out_of_state_applied": res_oos_app,
                "residency_out_of_state_admitted": res_oos_adm,
                "residency_international_applied": res_intl_app,
                "residency_international_admitted": res_intl_adm,
                "sat_p25": sat_p25,
                "sat_p50": sat_p50,
                "sat_p75": sat_p75,
                "act_p25": np.nan,
                "act_p50": np.nan,
                "act_p75": np.nan,
                "pct_submitting_sat": pct_sat,
                "pct_submitting_act": pct_act,
                "gpa_bands_json": gpa_bands_json,
                "pct_reporting_gpa": pct_rep_gpa,
                "gpa_basis": bp.gpa_basis,
                "c11_masked": c11_masked,
                "test_policy": policy,
                "scorecard_adm_rate": sc_adm_ref,
                "scorecard_sat_50": sc_sat_ref,
            }
            row.update(c7_presets[s])
            school_rows.append(row)

        context_rows.append(
            {
                "UNITID": unitid,
                "ADM_RATE": sc_adm_ref,
                "SAT_AVG": sc_sat_ref,
                "sat_total_50": sc_sat_ref,
            }
        )

    school_cycles_df = pd.DataFrame(school_rows)
    national_context_df = pd.DataFrame(context_rows)
    data = prepare_model_data(school_cycles_df, national_context_df, registry)

    truth: dict[str, np.ndarray] = {
        "alpha": alpha_true,
        "beta_gpa": beta_gpa_true,
        "beta_test": beta_test_true,
        "gamma_ea": gamma_ea_true,
        "gamma_ed": gamma_ed_true,
        "rho_oos": rho_oos_true,
        "rho_intl": rho_intl_true,
        "delta_miss": delta_miss_true,
        "sigma_h": sigma_h_true,
        "sigma_drift": np.array(sigma_drift_true, dtype=float),
        "kappa0": np.array(kappa0_true, dtype=float),
        "kappa1": np.array(kappa1_true, dtype=float),
        "mu_gpa": mu_gpa_true,
        "mu_test": mu_test_true,
    }

    opt_gaps = [
        r["mean_sat_admitted_submitters"] - r["mean_sat_admitted_all"]
        for r in cell_summaries
        if r["test_policy"] == "optional" and math.isfinite(r["mean_sat_admitted_submitters"])
    ]
    yield_gaps = [
        r["mean_sat_enrolled_submitters"] - r["mean_sat_admitted_submitters"]
        for r in cell_summaries
        if r["test_policy"] != "blind" and math.isfinite(r["mean_sat_enrolled_submitters"])
    ]
    sim_stats: dict[str, Any] = {
        "cell_summaries": cell_summaries,
        "auxiliary_truth": {
            "rho_pool": rho_pool,
            "mu_miss": mu_miss_true,
            "mu_trunc_gpa": mu_trunc_gpa_true,
            "mu_weighted_gpa": mu_weighted_gpa_true,
        },
        "mean_optional_sat_selection_gap": float(np.mean(opt_gaps)) if opt_gaps else 0.0,
        "mean_yield_sat_drift": float(np.mean(yield_gaps)) if yield_gaps else 0.0,
        "policy_counts": {
            pol: int(np.sum(data.policy_code == code))
            for pol, code in POLICY_TO_CODE.items()
            if int(np.sum(data.policy_code == code)) > 0
        },
        "c11_observed_cells": int(np.sum(data.gpa_band_mask)),
        "c11_total_cells": int(data.gpa_band_mask.size),
        "res_observed_public_cells": int(np.sum(data.res_in_obs_mask[data.is_public])),
        "res_total_public_cells": int(np.sum(data.is_public) * data.T),
        "pct_sub_observed_cells": int(np.sum(data.pct_sub_mask)),
    }
    return data, truth, sim_stats


def simulate_synthetic_cohort(
    n_schools: int = 15,
    n_cycles: int = 3,
    n_applicants_per_school: int = 12000,
    seed: int = 123,
) -> tuple[PreparedModelData, dict[str, np.ndarray]]:
    """Simulate a synthetic cohort and return ``(PreparedModelData, truth_dict)``."""
    data, truth, _ = simulate_synthetic_records(
        n_schools=n_schools,
        n_cycles=n_cycles,
        n_applicants_per_school=n_applicants_per_school,
        seed=seed,
    )
    return data, truth


def _summarize_errors(
    err: np.ndarray,
    in_50: np.ndarray,
    in_90: np.ndarray,
) -> dict[str, float | int]:
    if err.size == 0:
        return {
            "bias": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "coverage_50": float("nan"),
            "coverage_90": float("nan"),
            "n_params": 0,
        }
    return {
        "bias": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "coverage_50": float(np.mean(in_50)),
        "coverage_90": float(np.mean(in_90)),
        "n_params": int(err.size),
    }


def compute_recovery_metrics(
    posterior_draws: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    param_names: tuple[str, ...] = TRACKED_RECOVERY_VARS,
    active_only: bool = False,
) -> dict[str, Any]:
    """Compute bias, MAE, RMSE, and 50%/90% CI coverage for tracked parameters."""
    per_parameter: dict[str, dict[str, float | int]] = {}
    all_err: list[np.ndarray] = []
    all_in_50: list[np.ndarray] = []
    all_in_90: list[np.ndarray] = []

    for name in param_names:
        if name not in posterior_draws:
            raise KeyError(f"Missing parameter {name!r} in posterior_draws")
        if name not in truth:
            raise KeyError(f"Missing parameter {name!r} in truth")

        draws = np.asarray(posterior_draws[name], dtype=float)
        true_arr = np.asarray(truth[name], dtype=float)
        if draws.ndim < 1:
            raise ValueError(f"posterior_draws[{name!r}] must have at least 1 draw dimension")
        if draws.shape[1:] != true_arr.shape:
            raise ValueError(
                f"Shape mismatch for {name!r}: draws {draws.shape[1:]} vs truth {true_arr.shape}"
            )

        mean_est = np.mean(draws, axis=0)
        q05, q25, q75, q95 = np.quantile(draws, [0.05, 0.25, 0.75, 0.95], axis=0)
        err = (mean_est - true_arr).ravel()
        in_50 = ((true_arr >= q25) & (true_arr <= q75)).ravel()
        in_90 = ((true_arr >= q05) & (true_arr <= q95)).ravel()

        if active_only:
            active_mask = (np.std(draws, axis=0) > 1e-12).ravel()
            err = err[active_mask]
            in_50 = in_50[active_mask]
            in_90 = in_90[active_mask]

        per_parameter[name] = _summarize_errors(err, in_50, in_90)
        if err.size > 0:
            all_err.append(err)
            all_in_50.append(in_50)
            all_in_90.append(in_90)

    overall = (
        _summarize_errors(
            np.concatenate(all_err),
            np.concatenate(all_in_50),
            np.concatenate(all_in_90),
        )
        if all_err
        else _summarize_errors(
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=bool),
        )
    )
    return {"per_parameter": per_parameter, "overall": overall}


def _extract_posterior_draws(dt: Any) -> dict[str, np.ndarray]:
    """Stack (chain, draw) from PyMC 6.5.1 xarray DataTree posterior into NumPy arrays."""
    posterior = dt["posterior"]
    draws_dict: dict[str, np.ndarray] = {}
    for var_name in CANONICAL_POSTERIOR_VARS:
        raw = np.asarray(posterior[var_name].values, dtype=float)
        draws_dict[var_name] = raw.reshape((-1,) + raw.shape[2:])
    return draws_dict


def _build_parameter_summaries(
    posterior_draws: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    data: PreparedModelData,
) -> dict[str, list[dict[str, Any]]]:
    """Build compact true-vs-estimated summary tuples for web plotting."""
    summaries: dict[str, list[dict[str, Any]]] = {}
    for var_name in CANONICAL_POSTERIOR_VARS:
        draws = posterior_draws[var_name]
        true_arr = truth[var_name]
        mean = np.mean(draws, axis=0)
        sd = np.std(draws, axis=0)
        q05, q25, q50, q75, q95 = np.quantile(draws, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
        entries: list[dict[str, Any]] = []

        if true_arr.ndim == 0:
            t_val = float(true_arr)
            entries.append(
                {
                    "label": var_name,
                    "school": None,
                    "cycle": None,
                    "active": bool(float(sd) > 1e-12),
                    "truth": t_val,
                    "mean": float(mean),
                    "sd": float(sd),
                    "q05": float(q05),
                    "q25": float(q25),
                    "q50": float(q50),
                    "q75": float(q75),
                    "q95": float(q95),
                    "covered_50": bool(float(q25) <= t_val <= float(q75)),
                    "covered_90": bool(float(q05) <= t_val <= float(q95)),
                }
            )
        elif true_arr.ndim == 1:
            for s in range(data.S):
                t_val = float(true_arr[s])
                entries.append(
                    {
                        "label": f"{var_name}[{data.school_slugs[s]}]",
                        "school": data.school_slugs[s],
                        "cycle": None,
                        "active": bool(float(sd[s]) > 1e-12),
                        "truth": t_val,
                        "mean": float(mean[s]),
                        "sd": float(sd[s]),
                        "q05": float(q05[s]),
                        "q25": float(q25[s]),
                        "q50": float(q50[s]),
                        "q75": float(q75[s]),
                        "q95": float(q95[s]),
                        "covered_50": bool(float(q25[s]) <= t_val <= float(q75[s])),
                        "covered_90": bool(float(q05[s]) <= t_val <= float(q95[s])),
                    }
                )
        else:
            for s in range(data.S):
                for t in range(data.T):
                    t_val = float(true_arr[s, t])
                    entries.append(
                        {
                            "label": f"{var_name}[{data.school_slugs[s]},{data.cycle_years[t]}]",
                            "school": data.school_slugs[s],
                            "cycle": data.cycle_years[t],
                            "active": bool(float(sd[s, t]) > 1e-12),
                            "truth": t_val,
                            "mean": float(mean[s, t]),
                            "sd": float(sd[s, t]),
                            "q05": float(q05[s, t]),
                            "q25": float(q25[s, t]),
                            "q50": float(q50[s, t]),
                            "q75": float(q75[s, t]),
                            "q95": float(q95[s, t]),
                            "covered_50": bool(float(q25[s, t]) <= t_val <= float(q75[s, t])),
                            "covered_90": bool(float(q05[s, t]) <= t_val <= float(q95[s, t])),
                        }
                    )
        summaries[var_name] = entries
    return summaries


def run_synthetic_recovery(
    config: ModelConfig | None = None,
    output_path: Path = Path("artifacts/validation_synthetic.json"),
    n_schools: int = 15,
    n_cycles: int = 3,
    n_applicants_per_school: int = 12000,
    seed: int = 123,
) -> dict[str, Any]:
    """Fit the PyMC model on synthetic ground-truth data and write recovery JSON."""
    if config is None:
        config = ModelConfig(
            name="synthetic_recovery",
            n_quad=11,
            draws=400,
            tune=400,
            chains=2,
            target_accept=0.95,
            random_seed=seed,
        )

    data, truth, sim_stats = simulate_synthetic_records(
        n_schools=n_schools,
        n_cycles=n_cycles,
        n_applicants_per_school=n_applicants_per_school,
        seed=seed,
    )
    print(
        f"Simulated {data.S} schools x {data.T} cycles x {n_applicants_per_school} applicants "
        f"(seed={seed}, opt SAT selection gap={sim_stats['mean_optional_sat_selection_gap']:.1f} pts, "
        f"yield drift={sim_stats['mean_yield_sat_drift']:.1f} pts). "
        f"Sampling n_quad={config.n_quad}, draws={config.draws}, tune={config.tune}, chains={config.chains}...",
        flush=True,
    )
    model = build_pymc_model(data, config)
    dt, diagnostics = sample_model(model, config)
    posterior_draws = _extract_posterior_draws(dt)

    metrics = compute_recovery_metrics(posterior_draws, truth, TRACKED_RECOVERY_VARS, active_only=False)
    metrics_active = compute_recovery_metrics(posterior_draws, truth, TRACKED_RECOVERY_VARS, active_only=True)
    all_metrics = compute_recovery_metrics(posterior_draws, truth, CANONICAL_POSTERIOR_VARS, active_only=False)
    all_metrics_active = compute_recovery_metrics(posterior_draws, truth, CANONICAL_POSTERIOR_VARS, active_only=True)
    summaries = _build_parameter_summaries(posterior_draws, truth, data)

    payload: dict[str, Any] = _round_nested(
        {
            "metadata": {
                "seed": seed,
                "n_schools": data.S,
                "n_cycles": data.T,
                "n_applicants_per_school": n_applicants_per_school,
                "school_slugs": data.school_slugs,
                "cycle_years": data.cycle_years,
                "config": {
                    "name": config.name,
                    "n_quad": config.n_quad,
                    "draws": config.draws,
                    "tune": config.tune,
                    "chains": config.chains,
                    "target_accept": config.target_accept,
                    "rho_pool": config.rho_pool,
                    "kappa1_prior_mean": config.kappa1_prior_mean,
                    "kappa1_prior_sd": config.kappa1_prior_sd,
                    "tau_miss_scale": config.tau_miss_scale,
                    "yield_disp_scale": config.yield_disp_scale,
                    "sigma_h_base": config.sigma_h_base,
                    "random_seed": config.random_seed,
                },
            },
            "diagnostics": diagnostics,
            "data_summary": {
                "auxiliary_truth": sim_stats["auxiliary_truth"],
                "mean_optional_sat_selection_gap": sim_stats["mean_optional_sat_selection_gap"],
                "mean_yield_sat_drift": sim_stats["mean_yield_sat_drift"],
                "policy_counts": sim_stats["policy_counts"],
                "c11_observed_cells": sim_stats["c11_observed_cells"],
                "c11_total_cells": sim_stats["c11_total_cells"],
                "res_observed_public_cells": sim_stats["res_observed_public_cells"],
                "res_total_public_cells": sim_stats["res_total_public_cells"],
                "pct_sub_observed_cells": sim_stats["pct_sub_observed_cells"],
            },
            "metrics": metrics,
            "metrics_active_only": metrics_active,
            "all_canonical_metrics": all_metrics,
            "all_canonical_metrics_active_only": all_metrics_active,
            "parameter_summaries": summaries,
        },
        digits=5,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    ov = payload["metrics_active_only"]["overall"]
    print(
        f"Done in {diagnostics['elapsed_seconds']:.1f}s | "
        f"max_rhat={diagnostics['max_rhat']:.4f} ({diagnostics['worst_rhat_var']}) | "
        f"min_ess_bulk={diagnostics['min_ess_bulk']:.1f} ({diagnostics['worst_ess_var']}) | "
        f"div={diagnostics['n_divergences']} | min_bfmi={diagnostics['min_bfmi']:.3f} | "
        f"active tracked cov90={ov['coverage_90']:.3f} cov50={ov['coverage_50']:.3f} (n={ov['n_params']})",
        flush=True,
    )
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synthetic ground-truth recovery validation.")
    parser.add_argument("--draws", type=int, default=400)
    parser.add_argument("--tune", type=int, default=400)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--n-quad", type=int, default=11)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n-applicants", type=int, default=12000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/validation_synthetic.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = ModelConfig(
        name="synthetic_recovery",
        n_quad=args.n_quad,
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        target_accept=args.target_accept,
        random_seed=args.seed,
    )
    run_synthetic_recovery(
        config=cfg,
        output_path=args.output,
        n_applicants_per_school=args.n_applicants,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
