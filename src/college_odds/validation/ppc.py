"""Posterior predictive checks (PPCs) on observed Common Data Set (CDS) marginals.

Computes predicted distributions directly from posterior draws using deterministic
bivariate Gauss-Hermite quadrature matching ``latent_index.py`` verbatim (because
``admit_counts_lik`` is a ``pm.Potential`` and cannot be sampled by
``pm.sample_posterior_predictive``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit, ndtr

from college_odds.model.latent_index import (
    GPA_BAND_KEYS,
    GPA_BASIS_TO_CODE,
    POLICY_TO_CODE,
    PreparedModelData,
    _GPA_CUTPOINTS_STD,
    build_betabinomial_table,
)
from college_odds.model.priors import ModelConfig
from college_odds.model.transforms import (
    REFERENCE_SAT_MEAN,
    REFERENCE_SAT_SD,
    clamp_sat,
    make_bivariate_quadrature,
)

H_SAT: float = 0.09
H_GPA: float = 0.22
_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)
_DEFAULT_SIGMA_POOL_GPA: float = 0.60
_DEFAULT_SIGMA_POOL_TEST: float = 0.60
_DEFAULT_MU_TRUNC_GPA: float = 0.35 * math.sqrt(2.0 / math.pi)
_DEFAULT_MU_WEIGHTED_GPA: float = 0.80 * math.sqrt(2.0 / math.pi)


def invert_smoothed_cdf_batch(
    weights_norm: np.ndarray,
    z_nodes: np.ndarray,
    tau: float,
    h: float = H_SAT,
    low: float = -4.0,
    high: float = 4.0,
    n_iter: int = 32,
) -> np.ndarray:
    """Invert Gaussian-kernel-smoothed CDF ``sum_k w_k Phi((z - z_k) / h) == tau``.

    Operates vectorized across leading batch dimensions ``(..., K)``.
    """
    lo = np.full(weights_norm.shape[:-1], low, dtype=float)
    hi = np.full(weights_norm.shape[:-1], high, dtype=float)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        cdf = np.sum(weights_norm * ndtr((mid[..., None] - z_nodes) / h), axis=-1)
        lo = np.where(cdf < tau, mid, lo)
        hi = np.where(cdf < tau, hi, mid)
    return 0.5 * (lo + hi)


def summarize_draw_vector(
    samples: np.ndarray,
    observed: float,
    *,
    metric: str,
    family: str,
    school: str,
    cycle: str,
    units: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize posterior predictive draws against one scalar observed target."""
    qs = np.quantile(np.asarray(samples, dtype=float), _QUANTILES)
    qs = np.maximum.accumulate(qs)
    q05, q25, q50, q75, q95 = (float(x) for x in qs)
    obs = float(observed)
    residual = q50 - obs
    entry: dict[str, Any] = {
        "metric": metric,
        "family": family,
        "school": school,
        "cycle": cycle,
        "observed": obs,
        "q05": q05,
        "q25": q25,
        "q50": q50,
        "q75": q75,
        "q95": q95,
        "residual": residual,
        "abs_error": abs(residual),
        "covered_50": bool(q25 <= obs <= q75),
        "covered_90": bool(q05 <= obs <= q95),
        "units": units,
    }
    if extra:
        entry.update(extra)
    return entry


def summarize_metric_entries(
    entries: list[dict[str, Any]],
    units: str,
) -> dict[str, Any]:
    """Compute MAE, RMSE, bias, and 50%/90% coverage across prediction entries."""
    if not entries:
        return {
            "n_obs": 0,
            "bias": None,
            "mae": None,
            "rmse": None,
            "coverage_50": None,
            "coverage_90": None,
            "units": units,
        }
    residuals = np.array([float(e["residual"]) for e in entries], dtype=float)
    cov50 = np.array([bool(e["covered_50"]) for e in entries], dtype=float)
    cov90 = np.array([bool(e["covered_90"]) for e in entries], dtype=float)
    return {
        "n_obs": int(residuals.size),
        "bias": float(np.mean(residuals)),
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals * residuals))),
        "coverage_50": float(np.mean(cov50)),
        "coverage_90": float(np.mean(cov90)),
        "units": units,
    }


def _extract_optional_aux(
    draws: dict[str, np.ndarray],
    key: str,
    default_val: float,
    D: int,
    S: int | None,
    defaults_used: dict[str, float],
) -> np.ndarray:
    if key in draws:
        arr = np.asarray(draws[key], dtype=float)
        return arr
    defaults_used[key] = float(default_val)
    if S is None:
        return np.full((D,), float(default_val), dtype=float)
    return np.full((D, S), float(default_val), dtype=float)


def compute_cds_ppcs(
    draws: dict[str, np.ndarray],
    data: PreparedModelData,
    config: ModelConfig,
) -> dict[str, Any]:
    """Compute posterior predictive checks across all observed CDS marginals in ``data``."""
    alpha_arr = np.asarray(draws["alpha"], dtype=float)
    D, S, T = alpha_arr.shape
    if (S, T) != (data.S, data.T):
        raise ValueError(f"draws shape {(S, T)} does not match data shape {(data.S, data.T)}")

    beta_gpa_arr = np.asarray(draws["beta_gpa"], dtype=float)
    beta_test_arr = np.asarray(draws["beta_test"], dtype=float)
    gamma_ea_arr = np.asarray(draws["gamma_ea"], dtype=float)
    gamma_ed_arr = np.asarray(draws["gamma_ed"], dtype=float)
    rho_oos_arr = np.asarray(draws["rho_oos"], dtype=float)
    rho_intl_arr = np.asarray(draws["rho_intl"], dtype=float)
    delta_miss_arr = np.asarray(draws["delta_miss"], dtype=float)
    sigma_h_arr = np.asarray(draws["sigma_h"], dtype=float)
    kappa0_arr = np.asarray(draws["kappa0"], dtype=float)
    kappa1_arr = np.asarray(draws["kappa1"], dtype=float)
    mu_gpa_arr = np.asarray(draws["mu_gpa"], dtype=float)
    mu_test_arr = np.asarray(draws["mu_test"], dtype=float)

    defaults_used: dict[str, float] = {}
    sigma_pool_gpa = _extract_optional_aux(
        draws, "sigma_pool_gpa", _DEFAULT_SIGMA_POOL_GPA, D, S, defaults_used
    )
    sigma_pool_test = _extract_optional_aux(
        draws, "sigma_pool_test", _DEFAULT_SIGMA_POOL_TEST, D, S, defaults_used
    )
    mu_trunc_gpa = _extract_optional_aux(
        draws, "mu_trunc_gpa", _DEFAULT_MU_TRUNC_GPA, D, None, defaults_used
    )
    mu_weighted_gpa = _extract_optional_aux(
        draws, "mu_weighted_gpa", _DEFAULT_MU_WEIGHTED_GPA, D, None, defaults_used
    )

    z1_q, z2_q, log_w_q = make_bivariate_quadrature(config.rho_pool, config.n_quad)
    w_q = np.exp(log_w_q)  # (K,)

    bb_table = build_betabinomial_table(data)
    w_oos = bb_table["w_oos"]
    w_intl = bb_table["w_intl"]
    w_in = np.clip(1.0 - w_oos - w_intl, 0.0, 1.0)
    ed_share = bb_table["ed_share"]
    ea_share = bb_table["ea_share"]
    rd_share = np.clip(1.0 - ed_share - ea_share, 0.0, 1.0)

    cuts = np.asarray(_GPA_CUTPOINTS_STD, dtype=float)  # (6,)

    families: dict[str, list[dict[str, Any]]] = {
        "overall_admit_rate": [],
        "ed_admit_rate": [],
        "ea_admit_rate": [],
        "residency_in_state_admit_rate": [],
        "residency_out_of_state_admit_rate": [],
        "residency_international_admit_rate": [],
        "pct_submitting": [],
        "sat_p25": [],
        "sat_p50": [],
        "sat_p75": [],
        "c11_gpa_bands": [],
    }

    for s in range(S):
        slug = data.school_slugs[s]
        z_gpa_dk = mu_gpa_arr[:, s : s + 1] + sigma_pool_gpa[:, s : s + 1] * z1_q[None, :]
        z_test_dk = mu_test_arr[:, s : s + 1] + sigma_pool_test[:, s : s + 1] * z2_q[None, :]
        denom_dk = np.sqrt(1.0 + sigma_h_arr[:, s : s + 1] ** 2)

        b_gpa = beta_gpa_arr[:, s : s + 1]
        b_test = beta_test_arr[:, s : s + 1]
        g_ed = gamma_ed_arr[:, s]
        g_ea = gamma_ea_arr[:, s]
        r_oos = rho_oos_arr[:, s]
        r_intl = rho_intl_arr[:, s]
        mu_t = mu_test_arr[:, s : s + 1]

        round_offs = (np.zeros(D, dtype=float), g_ed, g_ea)
        res_offs = (np.zeros(D, dtype=float), r_oos, r_intl)

        for t in range(T):
            cycle = data.cycle_years[t]
            p_code = int(data.policy_code[s, t])
            is_req = 1.0 if p_code == POLICY_TO_CODE["required"] else 0.0
            is_opt = (
                1.0
                if p_code in (POLICY_TO_CODE["optional"], POLICY_TO_CODE["flexible"])
                else 0.0
            )
            test_used = 0.0 if p_code == POLICY_TO_CODE["blind"] else 1.0
            miss_active = is_opt

            p_sub_opt = expit(
                kappa0_arr[:, None]
                + kappa1_arr[:, None] * (z_test_dk - float(data.q_bench[s, t]))
            )
            p_sub_dk = is_req + is_opt * p_sub_opt

            base_eta = alpha_arr[:, s, t : t + 1] + b_gpa * z_gpa_dk
            test_term = test_used * b_test * z_test_dk
            miss_term = (
                test_used * b_test * mu_t
                + miss_active * delta_miss_arr[:, s, t : t + 1]
            )

            need_combo = bool(
                data.obs_mask[s, t]
                or data.ed_obs_mask[s, t]
                or data.ea_obs_mask[s, t]
                or data.res_in_obs_mask[s, t]
                or data.res_oos_obs_mask[s, t]
                or data.res_intl_obs_mask[s, t]
            )
            if need_combo:
                r_shares = (
                    float(rd_share[s, t]),
                    float(ed_share[s, t]),
                    float(ea_share[s, t]),
                )
                res_shares = (
                    float(w_in[s, t]),
                    float(w_oos[s, t]),
                    float(w_intl[s, t]),
                )
                combo_rates: dict[tuple[int, int], np.ndarray] = {}
                for r_idx, r_w in enumerate(r_shares):
                    for res_idx, res_w in enumerate(res_shares):
                        # Evaluate combo if needed by overall, round, or residency targets.
                        needed_by_overall = bool(data.obs_mask[s, t]) and r_w > 0.0 and res_w > 0.0
                        needed_by_ed = bool(data.ed_obs_mask[s, t]) and r_idx == 1 and res_w > 0.0
                        needed_by_ea = bool(data.ea_obs_mask[s, t]) and r_idx == 2 and res_w > 0.0
                        needed_by_res_in = bool(data.res_in_obs_mask[s, t]) and res_idx == 0 and r_w > 0.0
                        needed_by_res_oos = bool(data.res_oos_obs_mask[s, t]) and res_idx == 1 and r_w > 0.0
                        needed_by_res_intl = bool(data.res_intl_obs_mask[s, t]) and res_idx == 2 and r_w > 0.0
                        if not (
                            needed_by_overall
                            or needed_by_ed
                            or needed_by_ea
                            or needed_by_res_in
                            or needed_by_res_oos
                            or needed_by_res_intl
                        ):
                            continue
                        offset_d = round_offs[r_idx] + res_offs[res_idx]
                        p_m1 = ndtr((base_eta + offset_d[:, None] + test_term) / denom_dk)
                        p_m0 = ndtr((base_eta + offset_d[:, None] + miss_term) / denom_dk)
                        rate_d = np.sum(
                            w_q[None, :] * (p_sub_dk * p_m1 + (1.0 - p_sub_dk) * p_m0),
                            axis=1,
                        )
                        combo_rates[(r_idx, res_idx)] = np.clip(rate_d, 1e-5, 1.0 - 1e-5)

                if data.obs_mask[s, t]:
                    pred = np.zeros(D, dtype=float)
                    for r_idx, r_w in enumerate(r_shares):
                        for res_idx, res_w in enumerate(res_shares):
                            if r_w > 0.0 and res_w > 0.0:
                                pred += (r_w * res_w) * combo_rates[(r_idx, res_idx)]
                    obs = float(data.admitted[s, t]) / float(data.applied[s, t])
                    families["overall_admit_rate"].append(
                        summarize_draw_vector(
                            pred,
                            obs,
                            metric="overall_admit_rate",
                            family="overall_admit_rate",
                            school=slug,
                            cycle=cycle,
                            units="rate",
                        )
                    )

                for flag, app_arr, adm_arr, r_idx, fam in (
                    (data.ed_obs_mask[s, t], data.ed_applied[s, t], data.ed_admitted[s, t], 1, "ed_admit_rate"),
                    (data.ea_obs_mask[s, t], data.ea_applied[s, t], data.ea_admitted[s, t], 2, "ea_admit_rate"),
                ):
                    if flag:
                        pred = np.zeros(D, dtype=float)
                        for res_idx, res_w in enumerate(res_shares):
                            if res_w > 0.0:
                                pred += res_w * combo_rates[(r_idx, res_idx)]
                        obs = float(adm_arr) / float(app_arr)
                        families[fam].append(
                            summarize_draw_vector(
                                pred, obs, metric=fam, family=fam, school=slug, cycle=cycle, units="rate"
                            )
                        )

                for flag, app_arr, adm_arr, res_idx, fam in (
                    (
                        data.res_in_obs_mask[s, t],
                        data.res_in_applied[s, t],
                        data.res_in_admitted[s, t],
                        0,
                        "residency_in_state_admit_rate",
                    ),
                    (
                        data.res_oos_obs_mask[s, t],
                        data.res_oos_applied[s, t],
                        data.res_oos_admitted[s, t],
                        1,
                        "residency_out_of_state_admit_rate",
                    ),
                    (
                        data.res_intl_obs_mask[s, t],
                        data.res_intl_applied[s, t],
                        data.res_intl_admitted[s, t],
                        2,
                        "residency_international_admit_rate",
                    ),
                ):
                    if flag:
                        pred = np.zeros(D, dtype=float)
                        for r_idx, r_w in enumerate(r_shares):
                            if r_w > 0.0:
                                pred += r_w * combo_rates[(r_idx, res_idx)]
                        obs = float(adm_arr) / float(app_arr)
                        families[fam].append(
                            summarize_draw_vector(
                                pred, obs, metric=fam, family=fam, school=slug, cycle=cycle, units="rate"
                            )
                        )

            need_marg = bool(
                data.sat_p25_mask[s, t]
                or data.sat_p50_mask[s, t]
                or data.sat_p75_mask[s, t]
                or data.pct_sub_mask[s, t]
                or data.gpa_band_mask[s, t]
            )
            if not need_marg:
                continue

            avg_offset = (
                float(ed_share[s, t]) * g_ed
                + float(ea_share[s, t]) * g_ea
                + float(w_oos[s, t]) * r_oos
                + float(w_intl[s, t]) * r_intl
            )
            p_m1_avg = ndtr((base_eta + avg_offset[:, None] + test_term) / denom_dk)
            p_m0_avg = ndtr((base_eta + avg_offset[:, None] + miss_term) / denom_dk)
            w_all = w_q[None, :] * (p_sub_dk * p_m1_avg + (1.0 - p_sub_dk) * p_m0_avg)
            w_sub = w_q[None, :] * p_sub_dk * p_m1_avg

            if data.pct_sub_mask[s, t]:
                # Exact Bayes rule: P(M=1 | A=1)
                p_sub_given_admit = np.sum(w_sub, axis=1) / (np.sum(w_all, axis=1) + 1e-12)
                families["pct_submitting"].append(
                    summarize_draw_vector(
                        p_sub_given_admit,
                        float(data.pct_sub_obs[s, t]),
                        metric="pct_submitting",
                        family="pct_submitting",
                        school=slug,
                        cycle=cycle,
                        units="rate",
                    )
                )

            if data.sat_p25_mask[s, t] or data.sat_p50_mask[s, t] or data.sat_p75_mask[s, t]:
                w_sub_norm = w_sub / (np.sum(w_sub, axis=1, keepdims=True) + 1e-12)
                for flag, obs_z, tau, fam in (
                    (data.sat_p25_mask[s, t], float(data.sat_p25_obs[s, t]), 0.25, "sat_p25"),
                    (data.sat_p50_mask[s, t], float(data.sat_p50_obs[s, t]), 0.50, "sat_p50"),
                    (data.sat_p75_mask[s, t], float(data.sat_p75_obs[s, t]), 0.75, "sat_p75"),
                ):
                    if not flag:
                        continue
                    z_pred = invert_smoothed_cdf_batch(w_sub_norm, z_test_dk, tau=tau, h=H_SAT)
                    sat_pred = np.clip(
                        REFERENCE_SAT_MEAN + REFERENCE_SAT_SD * z_pred, 400.0, 1600.0
                    )
                    sat_obs = clamp_sat(REFERENCE_SAT_MEAN + REFERENCE_SAT_SD * obs_z)
                    cdf_at_obs = np.sum(
                        w_sub_norm * ndtr((obs_z - z_test_dk) / H_SAT), axis=1
                    )
                    families[fam].append(
                        summarize_draw_vector(
                            sat_pred,
                            sat_obs,
                            metric=fam,
                            family=fam,
                            school=slug,
                            cycle=cycle,
                            units="sat_points",
                            extra={
                                "cdf_pred_q50": float(np.median(cdf_at_obs)),
                                "cdf_target": tau,
                            },
                        )
                    )

            if data.gpa_band_mask[s, t]:
                b_code = int(data.gpa_basis_code[s, t])
                if b_code == GPA_BASIS_TO_CODE["truncated_4.0"]:
                    shift = mu_trunc_gpa[:, None]
                elif b_code == GPA_BASIS_TO_CODE["weighted_recalculated"]:
                    shift = mu_weighted_gpa[:, None]
                else:
                    shift = 0.0

                z_gpa_shifted = z_gpa_dk + shift
                w_enr_norm = w_all / (np.sum(w_all, axis=1, keepdims=True) + 1e-12)
                cdf_cuts = ndtr((cuts[None, None, :] - z_gpa_shifted[:, :, None]) / H_GPA)
                band_node = np.concatenate(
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
                band_probs = np.sum(w_enr_norm[:, :, None] * band_node, axis=1) + 1e-4
                band_probs /= np.sum(band_probs, axis=-1, keepdims=True)
                for b_idx, b_key in enumerate(GPA_BAND_KEYS):
                    families["c11_gpa_bands"].append(
                        summarize_draw_vector(
                            band_probs[:, b_idx],
                            float(data.gpa_band_props[s, t, b_idx]),
                            metric=f"c11:{b_key}",
                            family="c11_gpa_bands",
                            school=slug,
                            cycle=cycle,
                            units="rate",
                            extra={"gpa_band": b_key, "gpa_basis_code": b_code},
                        )
                    )

    metrics: dict[str, Any] = {}
    for fam, entries in families.items():
        units = "sat_points" if fam in ("sat_p25", "sat_p50", "sat_p75") else "rate"
        metrics[fam] = summarize_metric_entries(entries, units=units)

    rate_families = (
        "overall_admit_rate",
        "ed_admit_rate",
        "ea_admit_rate",
        "residency_in_state_admit_rate",
        "residency_out_of_state_admit_rate",
        "residency_international_admit_rate",
        "pct_submitting",
        "c11_gpa_bands",
    )
    sat_families = ("sat_p25", "sat_p50", "sat_p75")

    all_rate_entries = [e for fam in rate_families for e in families[fam]]
    all_sat_entries = [e for fam in sat_families for e in families[fam]]

    worst_residuals = sorted(all_rate_entries, key=lambda e: e["abs_error"], reverse=True)
    worst_sat_residuals = sorted(all_sat_entries, key=lambda e: e["abs_error"], reverse=True)

    return {
        "metadata": {
            "n_draws": int(D),
            "n_schools": int(S),
            "n_cycles": int(T),
            "rho_pool": float(config.rho_pool),
            "n_quad": int(config.n_quad),
            "h_sat": H_SAT,
            "h_gpa": H_GPA,
            "eta_m0_formula": "alpha + beta_gpa * z_gpa + offset + test_used * beta_test * mu_test + miss_active * delta_miss",
            "pct_submitting_formula": "exact Bayes P(M=1|A=1) = sum(w_q * p_sub * p_m1) / sum(w_q * (p_sub * p_m1 + (1 - p_sub) * p_m0))",
            "auxiliary_defaults_used": defaults_used,
            "prediction_method": "direct quadrature from posterior draws (admit_counts_lik is a pm.Potential)",
        },
        "metrics": metrics,
        "observations": families,
        "worst_residuals": worst_residuals,
        "worst_sat_residuals": worst_sat_residuals,
    }
