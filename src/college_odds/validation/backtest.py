"""Leave-one-year-out temporal backtest (train {2023-24, 2024-25}, hold out 2025-26)."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr

from college_odds.data.schemas import SchoolRegistryEntry
from college_odds.inference.exporter import extract_posterior_draws
from college_odds.model.latent_index import (
    POLICY_TO_CODE,
    PreparedModelData,
    _is_valid_number,
    _resolve_policy_col,
    _resolve_slug_col,
    _row_std_sat_quantile,
    _valid_pair,
    build_betabinomial_table,
    build_pymc_model,
    prepare_model_data,
    sample_model,
)
from college_odds.model.priors import ModelConfig
from college_odds.model.transforms import (
    REFERENCE_SAT_MEAN,
    REFERENCE_SAT_SD,
    clamp_sat,
    make_bivariate_quadrature,
)
from college_odds.validation.ppc import (
    H_SAT,
    _DEFAULT_SIGMA_POOL_GPA,
    _DEFAULT_SIGMA_POOL_TEST,
    invert_smoothed_cdf_batch,
    summarize_draw_vector,
    summarize_metric_entries,
)

SamplerFn = Callable[
    [PreparedModelData, ModelConfig],
    tuple[dict[str, np.ndarray], dict[str, Any]],
]


def _default_sampler(
    train_data: PreparedModelData,
    config: ModelConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    model = build_pymc_model(train_data, config)
    dt, diagnostics = sample_model(model, config)
    draws = extract_posterior_draws(dt)
    return draws, diagnostics


def _latest_train_res_shares(
    w_in: np.ndarray,
    w_oos: np.ndarray,
    w_intl: np.ndarray,
    train_data: PreparedModelData,
    s: int,
) -> tuple[float, float, float]:
    """Return latest observed training residency shares for school s, else (1, 0, 0)."""
    for t in range(train_data.T - 1, -1, -1):
        if (
            train_data.is_public[s]
            and train_data.res_in_obs_mask[s, t]
            and train_data.res_oos_obs_mask[s, t]
            and train_data.res_intl_obs_mask[s, t]
        ):
            return float(w_in[s, t]), float(w_oos[s, t]), float(w_intl[s, t])
    return 1.0, 0.0, 0.0


def run_loo_year_backtest(
    school_cycles_df: pd.DataFrame,
    national_context_df: pd.DataFrame,
    registry: list[SchoolRegistryEntry],
    config: ModelConfig,
    *,
    holdout_year: str = "2025-26",
    sampler_fn: SamplerFn | None = None,
) -> dict[str, Any]:
    """Train on cycles prior to ``holdout_year`` and forecast ``holdout_year`` marginals.

    Uses ``alpha_pred = alpha_last + sigma_drift * z_drift`` under each school's
    announced ``holdout_year`` testing policy while keeping ``q_bench`` strictly from
    the last training cycle to prevent holdout leakage.
    """
    slug_col = _resolve_slug_col(school_cycles_df)
    policy_col = _resolve_policy_col(school_cycles_df)

    train_df = school_cycles_df[
        school_cycles_df["cycle_year"].astype(str) != holdout_year
    ].copy()
    holdout_df = school_cycles_df[
        school_cycles_df["cycle_year"].astype(str) == holdout_year
    ].copy()
    if train_df.empty:
        raise ValueError(f"No training rows remain after holding out {holdout_year!r}")

    train_data = prepare_model_data(train_df, national_context_df, registry)
    fit_fn = _default_sampler if sampler_fn is None else sampler_fn
    draws, train_diagnostics = fit_fn(train_data, config)

    alpha_arr = np.asarray(draws["alpha"], dtype=float)
    D, S, T = alpha_arr.shape
    if (S, T) != (train_data.S, train_data.T):
        raise ValueError(
            f"Backtest sampler returned shape {(S, T)}, expected {(train_data.S, train_data.T)}"
        )

    beta_gpa_arr = np.asarray(draws["beta_gpa"], dtype=float)
    beta_test_arr = np.asarray(draws["beta_test"], dtype=float)
    gamma_ea_arr = np.asarray(draws["gamma_ea"], dtype=float)
    gamma_ed_arr = np.asarray(draws["gamma_ed"], dtype=float)
    rho_oos_arr = np.asarray(draws["rho_oos"], dtype=float)
    rho_intl_arr = np.asarray(draws["rho_intl"], dtype=float)
    delta_miss_arr = np.asarray(draws["delta_miss"], dtype=float)
    sigma_h_arr = np.asarray(draws["sigma_h"], dtype=float)
    sigma_drift_arr = np.asarray(draws["sigma_drift"], dtype=float)
    kappa0_arr = np.asarray(draws["kappa0"], dtype=float)
    kappa1_arr = np.asarray(draws["kappa1"], dtype=float)
    mu_gpa_arr = np.asarray(draws["mu_gpa"], dtype=float)
    mu_test_arr = np.asarray(draws["mu_test"], dtype=float)

    sigma_pool_gpa = np.asarray(
        draws.get("sigma_pool_gpa", np.full((D, S), _DEFAULT_SIGMA_POOL_GPA)), dtype=float
    )
    sigma_pool_test = np.asarray(
        draws.get("sigma_pool_test", np.full((D, S), _DEFAULT_SIGMA_POOL_TEST)), dtype=float
    )

    z1_q, z2_q, log_w_q = make_bivariate_quadrature(config.rho_pool, config.n_quad)
    w_q = np.exp(log_w_q)

    bb_table = build_betabinomial_table(train_data)
    w_oos = bb_table["w_oos"]
    w_intl = bb_table["w_intl"]
    w_in = np.clip(1.0 - w_oos - w_intl, 0.0, 1.0)
    ed_share = bb_table["ed_share"]
    ea_share = bb_table["ea_share"]
    rd_share = np.clip(1.0 - ed_share - ea_share, 0.0, 1.0)

    drift_seed = int(config.random_seed) + 1000
    z_drift = np.random.default_rng(drift_seed).standard_normal(D)
    t_last = train_data.T - 1

    holdout_by_slug = {
        str(row[slug_col]): row for _, row in holdout_df.iterrows()
    }
    code_to_policy = {code: name for name, code in POLICY_TO_CODE.items()}

    skipped_schools: list[dict[str, str]] = []
    policy_switching_slugs: list[str] = []
    per_school_admit: list[dict[str, Any]] = []
    per_school_sat: list[dict[str, Any]] = []

    for s, slug in enumerate(train_data.school_slugs):
        h_row = holdout_by_slug.get(slug)
        if h_row is None:
            skipped_schools.append({"slug": slug, "reason": f"missing_{holdout_year}_row"})
            continue
        if not bool(h_row.get("published", False)):
            skipped_schools.append({"slug": slug, "reason": f"unpublished_{holdout_year}"})
            continue
        ok_tot, app_i, adm_i = _valid_pair(h_row.get("applied"), h_row.get("admitted"))
        if not ok_tot:
            skipped_schools.append({"slug": slug, "reason": f"invalid_counts_{holdout_year}"})
            continue

        train_last_policy = code_to_policy[int(train_data.policy_code[s, t_last])]
        holdout_policy = str(h_row[policy_col]).strip().lower()
        if holdout_policy not in POLICY_TO_CODE:
            raise ValueError(f"Unknown holdout test_policy {holdout_policy!r} for {slug}")
        policy_switched = holdout_policy != train_last_policy
        if policy_switched:
            policy_switching_slugs.append(slug)

        is_req = 1.0 if holdout_policy == "required" else 0.0
        is_opt = 1.0 if holdout_policy in ("optional", "flexible") else 0.0
        test_used = 0.0 if holdout_policy == "blind" else 1.0
        miss_active = is_opt

        alpha_pred = alpha_arr[:, s, t_last] + sigma_drift_arr * z_drift
        z_gpa_dk = mu_gpa_arr[:, s : s + 1] + sigma_pool_gpa[:, s : s + 1] * z1_q[None, :]
        z_test_dk = mu_test_arr[:, s : s + 1] + sigma_pool_test[:, s : s + 1] * z2_q[None, :]
        denom_dk = np.sqrt(1.0 + sigma_h_arr[:, s : s + 1] ** 2)

        q_bench_last = float(train_data.q_bench[s, t_last])
        p_sub_opt = expit(
            kappa0_arr[:, None] + kappa1_arr[:, None] * (z_test_dk - q_bench_last)
        )
        p_sub_dk = is_req + is_opt * p_sub_opt

        base_eta = alpha_pred[:, None] + beta_gpa_arr[:, s : s + 1] * z_gpa_dk
        test_term = test_used * beta_test_arr[:, s : s + 1] * z_test_dk
        miss_term = (
            test_used * beta_test_arr[:, s : s + 1] * mu_test_arr[:, s : s + 1]
            + miss_active * delta_miss_arr[:, s, t_last : t_last + 1]
        )

        # Use latest training-cycle round & residency shares (zero holdout leakage)
        r_shares = (
            float(rd_share[s, t_last]),
            float(ed_share[s, t_last]),
            float(ea_share[s, t_last]),
        )
        res_shares = _latest_train_res_shares(w_in, w_oos, w_intl, train_data, s)
        round_offs = (np.zeros(D, dtype=float), gamma_ed_arr[:, s], gamma_ea_arr[:, s])
        res_offs = (np.zeros(D, dtype=float), rho_oos_arr[:, s], rho_intl_arr[:, s])

        pred_rate = np.zeros(D, dtype=float)
        for r_idx, r_w in enumerate(r_shares):
            for res_idx, res_w in enumerate(res_shares):
                if r_w <= 0.0 or res_w <= 0.0:
                    continue
                offset_d = round_offs[r_idx] + res_offs[res_idx]
                p_m1 = ndtr((base_eta + offset_d[:, None] + test_term) / denom_dk)
                p_m0 = ndtr((base_eta + offset_d[:, None] + miss_term) / denom_dk)
                rate_d = np.sum(
                    w_q[None, :] * (p_sub_dk * p_m1 + (1.0 - p_sub_dk) * p_m0),
                    axis=1,
                )
                pred_rate += (r_w * res_w) * np.clip(rate_d, 1e-5, 1.0 - 1e-5)

        obs_rate = float(adm_i) / float(app_i)
        per_school_admit.append(
            summarize_draw_vector(
                pred_rate,
                obs_rate,
                metric="holdout_admit_rate",
                family="holdout_admit_rate",
                school=slug,
                cycle=holdout_year,
                units="rate",
                extra={
                    "train_last_policy": train_last_policy,
                    "holdout_policy": holdout_policy,
                    "policy_switched": policy_switched,
                    "applied": app_i,
                    "admitted": adm_i,
                },
            )
        )

        # Forecast SAT quartiles where reported in holdout_year (non-blind schools only)
        if holdout_policy != "blind":
            avg_offset = (
                r_shares[1] * gamma_ed_arr[:, s]
                + r_shares[2] * gamma_ea_arr[:, s]
                + res_shares[1] * rho_oos_arr[:, s]
                + res_shares[2] * rho_intl_arr[:, s]
            )
            p_m1_avg = ndtr((base_eta + avg_offset[:, None] + test_term) / denom_dk)
            w_sub = w_q[None, :] * p_sub_dk * p_m1_avg
            w_sub_norm = w_sub / (np.sum(w_sub, axis=1, keepdims=True) + 1e-12)

            for pct, tau, fam in ((25, 0.25, "sat_p25"), (50, 0.50, "sat_p50"), (75, 0.75, "sat_p75")):
                obs_z = _row_std_sat_quantile(h_row, pct)
                if obs_z is None:
                    continue
                z_pred = invert_smoothed_cdf_batch(w_sub_norm, z_test_dk, tau=tau, h=H_SAT)
                sat_pred = np.clip(
                    REFERENCE_SAT_MEAN + REFERENCE_SAT_SD * z_pred, 400.0, 1600.0
                )
                sat_obs = clamp_sat(REFERENCE_SAT_MEAN + REFERENCE_SAT_SD * obs_z)
                per_school_sat.append(
                    summarize_draw_vector(
                        sat_pred,
                        sat_obs,
                        metric=fam,
                        family=fam,
                        school=slug,
                        cycle=holdout_year,
                        units="sat_points",
                        extra={
                            "train_last_policy": train_last_policy,
                            "holdout_policy": holdout_policy,
                            "policy_switched": policy_switched,
                            "used_act_concordance": not _is_valid_number(h_row.get(f"sat_p{pct}")),
                        },
                    )
                )

    stable_admit = [r for r in per_school_admit if not r["policy_switched"]]
    switch_admit = [r for r in per_school_admit if r["policy_switched"]]

    sat_metrics = {
        fam: summarize_metric_entries(
            [r for r in per_school_sat if r["family"] == fam], units="sat_points"
        )
        for fam in ("sat_p25", "sat_p50", "sat_p75")
    }
    sat_metrics["all_quartiles"] = summarize_metric_entries(per_school_sat, units="sat_points")

    return {
        "holdout_year": holdout_year,
        "train_years": list(train_data.cycle_years),
        "policy_assumption": "announced_holdout_policy (q_bench and applicant shares frozen at last training cycle)",
        "drift_seed": drift_seed,
        "n_draws": int(D),
        "config": {
            "name": config.name,
            "n_quad": int(config.n_quad),
            "draws": int(config.draws),
            "tune": int(config.tune),
            "chains": int(config.chains),
            "target_accept": float(config.target_accept),
            "rho_pool": float(config.rho_pool),
            "random_seed": int(config.random_seed),
        },
        "train_diagnostics": train_diagnostics,
        "skipped_school_slugs": [s["slug"] for s in skipped_schools],
        "skipped_schools": skipped_schools,
        "policy_switching_school_slugs": policy_switching_slugs,
        "metrics": {
            "admit_rate": {
                "all_schools": summarize_metric_entries(per_school_admit, units="rate"),
                "stable_policy_schools": summarize_metric_entries(stable_admit, units="rate"),
                "policy_switching_schools": summarize_metric_entries(switch_admit, units="rate"),
            },
            "sat_quartiles": sat_metrics,
        },
        "per_school_admit_rate": per_school_admit,
        "per_school_sat_quartiles": per_school_sat,
    }
