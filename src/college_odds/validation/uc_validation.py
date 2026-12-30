"""External calibration against official UCOP weighted-capped GPA-band admit rates.

Important data constraint (Task 3):
Official UCOP ``Froshdashboard`` exports publish marginal ``residency="all"`` weighted-
capped UC GPA-band counts (excluding ``Unknown - Missing`` GPA rows), NOT 2D residency x
GPA cross-tabs. Accordingly, model predictions are residency-weighted marginal admit
probabilities computed from each campus's CDS observed applicant residency shares across
``rigor_boost`` values.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ndtr

from college_odds.data.schemas import UCGpaBandRow
from college_odds.model.transforms import (
    bridge_unweighted_to_uc_gpa,
    clamp_gpa,
    standardize_gpa,
)
from college_odds.validation.ppc import summarize_draw_vector, summarize_metric_entries

UC_GPA_CAP: float = 4.30
_RESIDENCY_KEYS: tuple[str, str, str] = ("in_state", "out_of_state", "international")


def _extract_residency_shares(
    meta: dict[str, Any],
    cycle_year: str,
) -> tuple[tuple[float, float, float], str]:
    """Return ``((w_in, w_oos, w_intl), source_label)`` from CDS school metadata."""
    cycles_map = meta.get("cycles") or {}
    c_meta = cycles_map.get(cycle_year) or {}

    def _from_dict(d: dict[str, Any] | None) -> tuple[float, float, float] | None:
        if not isinstance(d, dict):
            return None
        vals = [d.get(k) for k in _RESIDENCY_KEYS]
        if any(v is None for v in vals):
            return None
        arr = np.array([float(v) for v in vals], dtype=float)
        if not np.all(np.isfinite(arr)) or float(arr.sum()) <= 0.0:
            return None
        arr /= float(arr.sum())
        return float(arr[0]), float(arr[1]), float(arr[2])

    def _from_counts(counts: dict[str, Any] | None) -> tuple[float, float, float] | None:
        if not isinstance(counts, dict):
            return None
        apps = []
        for k in _RESIDENCY_KEYS:
            pair = counts.get(k)
            if not isinstance(pair, dict) or pair.get("applied") is None:
                return None
            apps.append(float(pair["applied"]))
        arr = np.array(apps, dtype=float)
        if not np.all(np.isfinite(arr)) or float(arr.sum()) <= 0.0:
            return None
        arr /= float(arr.sum())
        return float(arr[0]), float(arr[1]), float(arr[2])

    latest_cy = meta.get("latest_verified_cycle")
    fallback_label = f"cds_{latest_cy}_shares" if latest_cy else "cds_latest_shares"
    for label, candidate in (
        (f"cds_{cycle_year}_shares", _from_dict(c_meta.get("residency_shares"))),
        (f"cds_{cycle_year}_counts", _from_counts(c_meta.get("residency_counts"))),
        (fallback_label, _from_dict(meta.get("residency_shares"))),
    ):
        if candidate is not None:
            return candidate, label
    if latest_cy and latest_cy in cycles_map:
        candidate = _from_counts(cycles_map[latest_cy].get("residency_counts"))
        if candidate is not None:
            return candidate, f"cds_{latest_cy}_counts"

    return (1.0, 0.0, 0.0), "fallback_unweighted_in_state"


def _map_uc_band_to_unweighted(
    band_low: float,
    band_high: float,
    rigor_boost: float,
    cap: float,
    u_grid: np.ndarray,
    uc_grid: np.ndarray,
) -> dict[str, float]:
    """Invert ``bridge_unweighted_to_uc_gpa`` over ``[2.00, 4.00]`` for a UC GPA band."""
    mask = (uc_grid >= band_low - 1e-9) & (uc_grid <= band_high + 1e-9)
    if np.any(mask):
        u_low = float(u_grid[mask][0])
        u_high = float(u_grid[mask][-1])
    else:
        u_low = clamp_gpa(min(cap, band_low) - rigor_boost)
        u_high = clamp_gpa(min(cap, band_high) - rigor_boost)
    u_mid = 0.5 * (u_low + u_high)
    return {
        "unweighted_gpa_low": u_low,
        "unweighted_gpa_high": u_high,
        "unweighted_gpa_mid": u_mid,
        "bridged_uc_gpa_low": bridge_unweighted_to_uc_gpa(u_low, rigor_boost=rigor_boost, cap=cap),
        "bridged_uc_gpa_high": bridge_unweighted_to_uc_gpa(u_high, rigor_boost=rigor_boost, cap=cap),
        "bridged_uc_gpa_mid": bridge_unweighted_to_uc_gpa(u_mid, rigor_boost=rigor_boost, cap=cap),
    }


def _compute_ucop_vs_cds_coverage(
    uc_rows: list[UCGpaBandRow],
    meta_by_slug: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    totals: dict[tuple[str, str], list[int]] = {}
    for row in uc_rows:
        key = (row.campus_slug, row.cycle_year)
        if key not in totals:
            totals[key] = [0, 0]
        totals[key][0] += int(row.applicants)
        totals[key][1] += int(row.admits)

    coverage: list[dict[str, Any]] = []
    for (slug, cy), (uc_app, uc_adm) in sorted(totals.items()):
        c_meta = (meta_by_slug.get(slug, {}).get("cycles") or {}).get(cy) or {}
        cds_app = c_meta.get("applied")
        cds_adm = c_meta.get("admitted")
        coverage.append(
            {
                "campus_slug": slug,
                "cycle_year": cy,
                "ucop_applicants": uc_app,
                "cds_applicants": int(cds_app) if cds_app is not None else None,
                "applicants_pct_diff_vs_cds": (
                    float((uc_app - float(cds_app)) / float(cds_app))
                    if cds_app
                    else None
                ),
                "ucop_admits": uc_adm,
                "cds_admits": int(cds_adm) if cds_adm is not None else None,
                "admits_pct_diff_vs_cds": (
                    float((uc_adm - float(cds_adm)) / float(cds_adm))
                    if cds_adm
                    else None
                ),
            }
        )
    return coverage


def evaluate_uc_validation(
    draws: dict[str, np.ndarray],
    school_meta: list[dict[str, Any]],
    uc_rows: list[UCGpaBandRow],
    rigor_boosts: tuple[float, ...] = (0.20, 0.30, 0.40),
    *,
    uc_gpa_cap: float = UC_GPA_CAP,
) -> dict[str, Any]:
    """Compare posterior residency-weighted admit curves against UCOP marginal GPA bands."""
    if not rigor_boosts:
        raise ValueError("rigor_boosts must be non-empty")

    alpha_arr = np.asarray(draws["alpha"], dtype=float)
    beta_gpa_arr = np.asarray(draws["beta_gpa"], dtype=float)
    rho_oos_arr = np.asarray(draws["rho_oos"], dtype=float)
    rho_intl_arr = np.asarray(draws["rho_intl"], dtype=float)
    sigma_h_arr = np.asarray(draws["sigma_h"], dtype=float)

    slug_to_idx = {str(m["slug"]): idx for idx, m in enumerate(school_meta)}
    meta_by_slug = {str(m["slug"]): m for m in school_meta}

    u_grid = np.linspace(2.00, 4.00, 401)
    uc_grids = {
        rb: np.array(
            [bridge_unweighted_to_uc_gpa(float(u), rigor_boost=rb, cap=uc_gpa_cap) for u in u_grid],
            dtype=float,
        )
        for rb in rigor_boosts
    }

    rows_out: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    rows_by_boost: dict[str, list[dict[str, Any]]] = {f"{rb:.2f}": [] for rb in rigor_boosts}

    for row in uc_rows:
        if row.campus_slug not in slug_to_idx:
            skipped_rows.append(
                {"campus_slug": row.campus_slug, "cycle_year": row.cycle_year, "reason": "unknown_campus"}
            )
            continue
        if row.applicants <= 0:
            skipped_rows.append(
                {"campus_slug": row.campus_slug, "cycle_year": row.cycle_year, "reason": "zero_applicants"}
            )
            continue

        s_idx = slug_to_idx[row.campus_slug]
        meta = school_meta[s_idx]
        cycle_years = list(meta.get("cycle_years") or sorted((meta.get("cycles") or {}).keys()))
        if row.cycle_year not in cycle_years:
            skipped_rows.append(
                {"campus_slug": row.campus_slug, "cycle_year": row.cycle_year, "reason": "missing_cycle"}
            )
            continue
        t_idx = cycle_years.index(row.cycle_year)

        (w_in, w_oos, w_intl), share_src = _extract_residency_shares(meta, row.cycle_year)
        alpha_d = alpha_arr[:, s_idx, t_idx]
        beta_gpa_d = beta_gpa_arr[:, s_idx]
        rho_oos_d = rho_oos_arr[:, s_idx]
        rho_intl_d = rho_intl_arr[:, s_idx]
        denom_d = np.sqrt(1.0 + sigma_h_arr[:, s_idx] ** 2)

        obs_rate = float(row.admits) / float(row.applicants)
        band_label = f"{row.gpa_band_low:.2f}-{row.gpa_band_high:.2f}"

        for rb in rigor_boosts:
            rb_key = f"{rb:.2f}"
            mapped = _map_uc_band_to_unweighted(
                row.gpa_band_low,
                row.gpa_band_high,
                rigor_boost=rb,
                cap=uc_gpa_cap,
                u_grid=u_grid,
                uc_grid=uc_grids[rb],
            )
            z_gpa = standardize_gpa(mapped["unweighted_gpa_mid"])
            base_eta = alpha_d + beta_gpa_d * z_gpa
            # Test-blind UC campuses: test_used = 0, miss_active = 0; marginalize over CDS residency shares.
            p_pred = (
                w_in * ndtr(base_eta / denom_d)
                + w_oos * ndtr((base_eta + rho_oos_d) / denom_d)
                + w_intl * ndtr((base_eta + rho_intl_d) / denom_d)
            )
            entry = summarize_draw_vector(
                p_pred,
                obs_rate,
                metric=f"uc_gpa_band:{band_label}",
                family=f"uc_rigor_{rb_key}",
                school=row.campus_slug,
                cycle=row.cycle_year,
                units="rate",
                extra={
                    "campus_slug": row.campus_slug,
                    "cycle_year": row.cycle_year,
                    "residency": row.residency,
                    "gpa_band": band_label,
                    "gpa_band_low": float(row.gpa_band_low),
                    "gpa_band_high": float(row.gpa_band_high),
                    "applicants": int(row.applicants),
                    "admits": int(row.admits),
                    "rigor_boost": float(rb),
                    "residency_shares_used": {
                        "in_state": round(w_in, 6),
                        "out_of_state": round(w_oos, 6),
                        "international": round(w_intl, 6),
                    },
                    "residency_share_source": share_src,
                    **mapped,
                },
            )
            rows_out.append(entry)
            rows_by_boost[rb_key].append(entry)

    summary_by_boost: dict[str, dict[str, Any]] = {}
    for rb in rigor_boosts:
        rb_key = f"{rb:.2f}"
        entries = rows_by_boost[rb_key]
        base = summarize_metric_entries(entries, units="rate")
        if entries:
            weights = np.array([float(e["applicants"]) for e in entries], dtype=float)
            abs_errs = np.array([float(e["abs_error"]) for e in entries], dtype=float)
            cov90 = np.array([bool(e["covered_90"]) for e in entries], dtype=float)
            base["applicant_weighted_mae"] = float(np.sum(weights * abs_errs) / np.sum(weights))
            base["applicant_weighted_coverage_90"] = float(np.sum(weights * cov90) / np.sum(weights))
        else:
            base["applicant_weighted_mae"] = None
            base["applicant_weighted_coverage_90"] = None
        summary_by_boost[rb_key] = base

    valid_boost_keys = [k for k, v in summary_by_boost.items() if v["mae"] is not None]
    if valid_boost_keys:
        best_rb_key = min(
            valid_boost_keys,
            key=lambda k: float(summary_by_boost[k]["mae"]),
        )
        best_rigor_boost: float | None = float(best_rb_key)
    else:
        best_rigor_boost = None

    return {
        "metadata": {
            "residency_note": (
                "Official UCOP Froshdashboard exports publish marginal residency='all' "
                "weighted-capped UC GPA-band counts (Unknown - Missing GPA rows excluded), "
                "NOT 2D residency x GPA cross-tabs. Model predictions are residency-weighted "
                "marginal probabilities using each campus's CDS applicant residency shares."
            ),
            "gpa_scale_note": (
                "Official UCOP '4.00 and above' band is encoded as 4.00-4.40; "
                f"bridge_unweighted_to_uc_gpa maps unweighted [2.00, 4.00] GPAs with cap={uc_gpa_cap:.2f}."
            ),
            "uc_gpa_cap": float(uc_gpa_cap),
            "rigor_boosts": [float(rb) for rb in rigor_boosts],
            "n_input_rows": len(uc_rows),
            "n_evaluated_band_rows": len(rows_by_boost[best_rb_key]),
            "n_skipped_rows": len(skipped_rows),
            "ucop_vs_cds_coverage": _compute_ucop_vs_cds_coverage(uc_rows, meta_by_slug),
        },
        "best_rigor_boost": best_rigor_boost,
        "summary_by_rigor_boost": summary_by_boost,
        "rows": rows_out,
        "skipped_rows": skipped_rows,
    }
