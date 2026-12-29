"""Vectorized NumPy posterior evaluator matching the PyMC latent-index model verbatim."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from scipy.special import ndtr

from college_odds.model.transforms import (
    act_to_sat,
    clamp_act,
    clamp_gpa,
    clamp_sat,
    standardize_gpa,
    standardize_sat,
)

Z_DRIFT_SEED: int = 2026
REACH_THRESHOLD: float = 0.20
TARGET_THRESHOLD: float = 0.65
SIGMA_H_MIN: float = 0.25
SIGMA_H_MAX: float = 3.0

_VALID_ROUNDS: tuple[str, ...] = ("RD", "EA_or_REA", "ED")
_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)


@dataclass
class ApplicantProfile:
    """User-supplied applicant inputs for client/server posterior evaluation."""

    gpa: float
    sat: float | None = None
    act: float | None = None
    round: Literal["RD", "EA_or_REA", "ED"] = "RD"
    home_state: str = "CA"
    is_international: bool = False
    cycle: str = "latest"
    sigma_h_multiplier: float = 1.0


@dataclass
class PosteriorSummary:
    """Posterior predictive admission probability summary for one school."""

    slug: str
    name: str
    cycle_used: str
    is_forecast: bool
    p_q05: float
    p_q25: float
    p_q50: float
    p_q75: float
    p_q95: float
    p_reach: float
    p_target: float
    p_safety: float
    residency_used: Literal["in_state", "out_of_state", "international", "neutral_private"]
    ea_pooled_unreported: bool
    round_supported: bool
    test_policy: str
    score_submitted: bool
    badges: list[str]


def deterministic_z_drift(n_draws: int, seed: int = Z_DRIFT_SEED) -> np.ndarray:
    """Return fixed standard-normal drift draws shared between Python and JS."""
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws!r}")
    return np.random.default_rng(seed).standard_normal(n_draws)


def _require_finite_number(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return numeric


def _clamp_sigma_multiplier(value: Any) -> float:
    numeric = _require_finite_number(value, "sigma_h_multiplier")
    return min(SIGMA_H_MAX, max(SIGMA_H_MIN, numeric))


def _resolve_standardized_score(
    sat: float | None,
    act: float | None,
) -> tuple[bool, float | None]:
    if sat is not None:
        sat_clamped = clamp_sat(_require_finite_number(sat, "sat"))
        return True, standardize_sat(sat_clamped)
    if act is not None:
        act_clamped = clamp_act(_require_finite_number(act, "act"))
        return True, standardize_sat(act_to_sat(act_clamped))
    return False, None


def _resolve_cycle_context(
    school_meta: dict[str, Any],
    requested_cycle: str,
    n_cycles: int,
) -> tuple[str, bool, int, dict[str, Any], list[str]]:
    """Resolve target cycle index, forecast flag, and per-cycle metadata."""
    cycles_map: dict[str, dict[str, Any]] = school_meta.get("cycles") or {}
    cycle_years: list[str] = list(
        school_meta.get("cycle_years")
        or sorted(cycles_map.keys())
        or ["2023-24", "2024-25", "2025-26"][:n_cycles]
    )
    if len(cycle_years) != n_cycles:
        raise ValueError(
            f"school_meta cycle_years length ({len(cycle_years)}) != draws T ({n_cycles})"
        )

    latest_cycle = school_meta.get("latest_verified_cycle")
    if latest_cycle not in cycle_years:
        published_years = [y for y in cycle_years if cycles_map.get(y, {}).get("published", True)]
        latest_cycle = published_years[-1] if published_years else cycle_years[-1]

    badges: list[str] = []
    if requested_cycle == "2026-27_forecast":
        t_idx = cycle_years.index(latest_cycle)
        base_meta = dict(cycles_map.get(latest_cycle, {}))
        announced = school_meta.get("announced_2026_27_test_policy")
        if announced:
            base_meta["test_policy"] = announced
        elif "test_policy" not in base_meta:
            base_meta["test_policy"] = school_meta.get("test_policy", "optional")
        if "ea_reporting_status" not in base_meta:
            base_meta["ea_reporting_status"] = school_meta.get("ea_reporting_status", "not_offered")
        badges.append("forecast_2026_27")
        return "2026-27_forecast", True, t_idx, base_meta, badges

    if requested_cycle == "latest":
        t_idx = cycle_years.index(latest_cycle)
        c_meta = dict(cycles_map.get(latest_cycle, {}))
        if not c_meta:
            c_meta = {
                "test_policy": school_meta.get("test_policy", "optional"),
                "ea_reporting_status": school_meta.get("ea_reporting_status", "not_offered"),
                "published": True,
            }
        return latest_cycle, False, t_idx, c_meta, badges

    if requested_cycle not in cycle_years:
        raise ValueError(
            f"Unknown cycle {requested_cycle!r}; expected 'latest', '2026-27_forecast', or one of {cycle_years}"
        )

    c_meta = dict(cycles_map.get(requested_cycle, {}))
    if c_meta and not c_meta.get("published", True):
        t_idx = cycle_years.index(latest_cycle)
        fallback_meta = dict(cycles_map.get(latest_cycle, {}))
        badges.append("cycle_fallback_latest")
        return latest_cycle, False, t_idx, fallback_meta, badges

    t_idx = cycle_years.index(requested_cycle)
    if not c_meta:
        c_meta = {
            "test_policy": school_meta.get("test_policy", "optional"),
            "ea_reporting_status": school_meta.get("ea_reporting_status", "not_offered"),
            "published": True,
        }
    return requested_cycle, False, t_idx, c_meta, badges


def _summarize_probabilities(probs: np.ndarray) -> tuple[list[float], float, float, float]:
    p_clean = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    qs = np.quantile(p_clean, _QUANTILES)
    qs = np.clip(np.maximum.accumulate(qs), 0.0, 1.0)

    p_reach = float(np.mean(p_clean < REACH_THRESHOLD))
    p_target = float(np.mean((p_clean >= REACH_THRESHOLD) & (p_clean <= TARGET_THRESHOLD)))
    p_safety = max(0.0, 1.0 - p_reach - p_target)
    return [float(x) for x in qs], p_reach, p_target, p_safety


def _evaluate_school_draws(
    draws: dict[str, np.ndarray],
    school_idx: int,
    school_meta: dict[str, Any],
    profile: ApplicantProfile,
    z_drift: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute draw-level probability vector and resolved metadata for one school."""
    alpha_arr = np.asarray(draws["alpha"], dtype=float)
    D, S, T = alpha_arr.shape
    if not (0 <= school_idx < S):
        raise IndexError(f"school_idx {school_idx} out of range for S={S}")

    if profile.round not in _VALID_ROUNDS:
        raise ValueError(f"round must be one of {_VALID_ROUNDS}, got {profile.round!r}")

    gpa_clamped = clamp_gpa(_require_finite_number(profile.gpa, "gpa"))
    z_gpa = standardize_gpa(gpa_clamped)
    has_score, z_test = _resolve_standardized_score(profile.sat, profile.act)
    sigma_mult = _clamp_sigma_multiplier(profile.sigma_h_multiplier)

    cycle_used, is_forecast, t_idx, cycle_meta, badges = _resolve_cycle_context(
        school_meta, profile.cycle, T
    )

    test_policy = str(cycle_meta.get("test_policy", "optional")).strip().lower()
    ea_status = str(cycle_meta.get("ea_reporting_status", "not_offered")).strip().lower()

    alpha_t = alpha_arr[:, school_idx, t_idx]
    delta_miss_t = np.asarray(draws["delta_miss"], dtype=float)[:, school_idx, t_idx]
    if is_forecast:
        drift_z = (
            deterministic_z_drift(D)
            if z_drift is None
            else np.asarray(z_drift, dtype=float)
        )
        if drift_z.shape != (D,):
            raise ValueError(f"z_drift shape {drift_z.shape} != ({D},)")
        alpha_t = alpha_t + np.asarray(draws["sigma_drift"], dtype=float) * drift_z

    # Round offset
    offers_ed = bool(school_meta.get("offers_ed", False))
    offers_ea = bool(school_meta.get("offers_ea", False))
    ea_pooled_unreported = False
    round_supported = True
    round_offset: np.ndarray | float = 0.0

    if profile.round == "ED":
        if offers_ed:
            round_offset = np.asarray(draws["gamma_ed"], dtype=float)[:, school_idx]
        else:
            round_supported = False
            badges.append("ed_not_offered")
    elif profile.round == "EA_or_REA":
        if offers_ea:
            round_offset = np.asarray(draws["gamma_ea"], dtype=float)[:, school_idx]
            if ea_status == "pooled_unreported":
                ea_pooled_unreported = True
                badges.append("ea_pooled_unreported")
        else:
            round_supported = False
            badges.append("ea_not_offered")

    # Residency offset
    home_state = str(profile.home_state or "").strip().upper()
    school_state = str(school_meta.get("state", "")).strip().upper()
    control = str(school_meta.get("control", "private")).strip().lower()
    res_offset: np.ndarray | float = 0.0

    if profile.is_international:
        residency_used: Literal["in_state", "out_of_state", "international", "neutral_private"] = "international"
        res_offset = np.asarray(draws["rho_intl"], dtype=float)[:, school_idx]
    elif control == "public":
        if home_state == school_state:
            residency_used = "in_state"
        else:
            residency_used = "out_of_state"
            res_offset = np.asarray(draws["rho_oos"], dtype=float)[:, school_idx]
    else:
        residency_used = "neutral_private"

    offset = round_offset + res_offset
    beta_gpa = np.asarray(draws["beta_gpa"], dtype=float)[:, school_idx]
    beta_test = np.asarray(draws["beta_test"], dtype=float)[:, school_idx]
    mu_test = np.asarray(draws["mu_test"], dtype=float)[:, school_idx]
    sigma_h_eff = np.asarray(draws["sigma_h"], dtype=float)[:, school_idx] * sigma_mult
    denom = np.sqrt(1.0 + sigma_h_eff * sigma_h_eff)

    # Exact match to latent_index.py:
    # test_used = 0 for blind (else 1); miss_active = 1 for optional/flexible (else 0).
    test_used = 0.0 if test_policy == "blind" else 1.0
    miss_active = 1.0 if test_policy in ("optional", "flexible") else 0.0

    base_eta = alpha_t + beta_gpa * z_gpa + offset
    if test_policy == "blind":
        score_submitted = False
        if has_score:
            badges.append("score_ignored_test_blind")
        eta = base_eta
    elif test_policy == "required":
        if has_score and z_test is not None:
            score_submitted = True
            eta = base_eta + test_used * beta_test * z_test
        else:
            score_submitted = False
            badges.append("test_required_missing_score")
            eta = base_eta + test_used * beta_test * mu_test
    elif test_policy in ("optional", "flexible"):
        if has_score and z_test is not None:
            score_submitted = True
            eta = base_eta + test_used * beta_test * z_test
        else:
            score_submitted = False
            eta = base_eta + test_used * beta_test * mu_test + miss_active * delta_miss_t
    else:
        raise ValueError(f"Unsupported test_policy {test_policy!r} for {school_meta.get('slug')}")

    probs = np.clip(ndtr(eta / denom), 0.0, 1.0)
    info = {
        "cycle_used": cycle_used,
        "is_forecast": is_forecast,
        "residency_used": residency_used,
        "ea_pooled_unreported": ea_pooled_unreported,
        "round_supported": round_supported,
        "test_policy": test_policy,
        "score_submitted": score_submitted,
        "badges": badges,
    }
    return probs, info


def evaluate_school(
    draws: dict[str, np.ndarray],
    school_idx: int,
    school_meta: dict[str, Any],
    profile: ApplicantProfile,
    z_drift: np.ndarray | None = None,
) -> PosteriorSummary:
    """Evaluate posterior admission probability distribution for one school."""
    probs, info = _evaluate_school_draws(draws, school_idx, school_meta, profile, z_drift=z_drift)
    qs, p_reach, p_target, p_safety = _summarize_probabilities(probs)
    return PosteriorSummary(
        slug=str(school_meta["slug"]),
        name=str(school_meta.get("name", school_meta["slug"])),
        cycle_used=info["cycle_used"],
        is_forecast=info["is_forecast"],
        p_q05=qs[0],
        p_q25=qs[1],
        p_q50=qs[2],
        p_q75=qs[3],
        p_q95=qs[4],
        p_reach=p_reach,
        p_target=p_target,
        p_safety=p_safety,
        residency_used=info["residency_used"],
        ea_pooled_unreported=info["ea_pooled_unreported"],
        round_supported=info["round_supported"],
        test_policy=info["test_policy"],
        score_submitted=info["score_submitted"],
        badges=info["badges"],
    )


def evaluate_profile(
    draws: dict[str, np.ndarray],
    school_meta: list[dict[str, Any]],
    profile: ApplicantProfile,
    z_drift: np.ndarray | None = None,
) -> list[PosteriorSummary]:
    """Evaluate posterior admission summaries across all schools in ``school_meta``."""
    D = int(np.asarray(draws["alpha"]).shape[0])
    drift_z = deterministic_z_drift(D) if z_drift is None else np.asarray(z_drift, dtype=float)
    return [
        evaluate_school(draws, idx, meta, profile, z_drift=drift_z)
        for idx, meta in enumerate(school_meta)
    ]


def _disabled_counterfactual(reason: str, caveat: str) -> dict[str, Any]:
    return {
        "enabled": False,
        "reason": reason,
        "diff_q05": None,
        "diff_q25": None,
        "diff_q50": None,
        "diff_q75": None,
        "diff_q95": None,
        "p_positive": None,
        "caveat": caveat,
    }


def _summarize_diff(diff: np.ndarray, caveat: str) -> dict[str, Any]:
    qs = np.quantile(diff, _QUANTILES)
    qs = np.maximum.accumulate(qs)
    return {
        "enabled": True,
        "reason": None,
        "diff_q05": float(qs[0]),
        "diff_q25": float(qs[1]),
        "diff_q50": float(qs[2]),
        "diff_q75": float(qs[3]),
        "diff_q95": float(qs[4]),
        "p_positive": float(np.mean(diff > 0.0)),
        "caveat": caveat,
    }


def evaluate_counterfactuals(
    draws: dict[str, np.ndarray],
    school_idx: int,
    school_meta: dict[str, Any],
    profile: ApplicantProfile,
    z_drift: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute observational ED-vs-RD and Submit-vs-Omit posterior differences."""
    D = int(np.asarray(draws["alpha"]).shape[0])
    drift_z = deterministic_z_drift(D) if z_drift is None else np.asarray(z_drift, dtype=float)

    ed_caveat = (
        "Observational CDS difference only: reflects applicant pool composition, "
        "recruited/hooked applicants, and binding-commitment selection, not a causal ED effect."
    )
    sub_caveat = (
        "Observational comparison only: non-submitter offset delta_miss absorbs unobserved "
        "application differences and cannot be interpreted as a causal effect of omitting scores."
    )

    # 1. ED vs RD
    if not bool(school_meta.get("offers_ed", False)):
        ed_vs_rd = _disabled_counterfactual(
            "This institution does not offer Early Decision.",
            ed_caveat,
        )
    else:
        p_ed, _ = _evaluate_school_draws(
            draws, school_idx, school_meta, replace(profile, round="ED"), z_drift=drift_z
        )
        p_rd, _ = _evaluate_school_draws(
            draws, school_idx, school_meta, replace(profile, round="RD"), z_drift=drift_z
        )
        ed_vs_rd = _summarize_diff(p_ed - p_rd, ed_caveat)

    # 2. Submit vs Omit (respecting resolved cycle policy including 2026-27 forecast!)
    _, info_base = _evaluate_school_draws(
        draws, school_idx, school_meta, profile, z_drift=drift_z
    )
    policy = info_base["test_policy"]
    has_score, _ = _resolve_standardized_score(profile.sat, profile.act)

    if policy == "blind":
        submit_vs_omit = _disabled_counterfactual(
            "Test-blind policy: standardized scores are ignored in review.",
            sub_caveat,
        )
    elif policy == "required":
        submit_vs_omit = _disabled_counterfactual(
            "Test-required policy: omitting standardized scores is not permitted.",
            sub_caveat,
        )
    elif not has_score:
        submit_vs_omit = _disabled_counterfactual(
            "Enter an SAT or ACT score to compare submitting vs. omitting.",
            sub_caveat,
        )
    else:
        p_sub, _ = _evaluate_school_draws(
            draws, school_idx, school_meta, profile, z_drift=drift_z
        )
        p_omit, _ = _evaluate_school_draws(
            draws,
            school_idx,
            school_meta,
            replace(profile, sat=None, act=None),
            z_drift=drift_z,
        )
        submit_vs_omit = _summarize_diff(p_sub - p_omit, sub_caveat)

    return {
        "ed_vs_rd": ed_vs_rd,
        "submit_vs_omit": submit_vs_omit,
    }
