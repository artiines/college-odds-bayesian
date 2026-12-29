"""Compact web JSON exporter, school metadata builder, and parity fixture generator."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from college_odds.data.cds_loader import CYCLE_ORDER
from college_odds.data.schemas import SchoolRegistryEntry
from college_odds.inference.evaluator import (
    REACH_THRESHOLD,
    SIGMA_H_MAX,
    SIGMA_H_MIN,
    TARGET_THRESHOLD,
    Z_DRIFT_SEED,
    ApplicantProfile,
    deterministic_z_drift,
    evaluate_counterfactuals,
    evaluate_school,
)
from college_odds.model.latent_index import CANONICAL_POSTERIOR_VARS, PreparedModelData
from college_odds.model.priors import get_oat_configs
from college_odds.model.transforms import (
    ACT_TO_SAT_TABLE,
    REFERENCE_GPA_MEAN,
    REFERENCE_GPA_SD,
    REFERENCE_SAT_MEAN,
    REFERENCE_SAT_SD,
)


def _clean_json_scalar(val: Any) -> Any:
    """Convert pandas/NumPy scalars and NaN/NA into clean JSON-serializable Python values."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return None if not math.isfinite(fval) else fval
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, str):
        return val
    return val


def _clean_nested(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_nested(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_nested(v) for v in obj]
    return _clean_json_scalar(obj)


def _write_compact_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_clean_nested(payload), separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )


def extract_posterior_draws(dt_or_draws: Any) -> dict[str, np.ndarray]:
    """Extract canonical posterior arrays ``(draws, ...)`` from a DataTree or dict."""
    if isinstance(dt_or_draws, dict) and "posterior" not in dt_or_draws:
        return {
            var: np.asarray(dt_or_draws[var], dtype=float)
            for var in CANONICAL_POSTERIOR_VARS
        }

    posterior = dt_or_draws["posterior"]
    draws_dict: dict[str, np.ndarray] = {}
    for var_name in CANONICAL_POSTERIOR_VARS:
        raw = np.asarray(posterior[var_name].values, dtype=float)
        draws_dict[var_name] = raw.reshape((-1,) + raw.shape[2:])
    return draws_dict


def thin_draws(draws: dict[str, np.ndarray], n_draws_web: int) -> dict[str, np.ndarray]:
    """Deterministically thin draw dimension to at most ``n_draws_web`` samples."""
    if n_draws_web <= 0:
        raise ValueError(f"n_draws_web must be positive, got {n_draws_web!r}")
    first_arr = next(iter(draws.values()))
    total_draws = int(first_arr.shape[0])
    if total_draws <= n_draws_web:
        return {k: np.asarray(v, dtype=float) for k, v in draws.items()}
    indices = np.linspace(0, total_draws - 1, num=n_draws_web, dtype=int)
    return {k: np.asarray(v, dtype=float)[indices] for k, v in draws.items()}


def _quantize_array_for_json(arr: np.ndarray, decimals: int) -> list[Any]:
    rounded = np.round(np.asarray(arr, dtype=float), decimals)
    # Normalize -0.0 -> 0.0 and store exact zeros as int 0 to shrink JSON/gzip size
    rounded[rounded == 0.0] = 0.0

    def _convert(x: Any) -> Any:
        if isinstance(x, list):
            return [_convert(item) for item in x]
        f = float(x)
        if f == 0.0:
            return 0
        return f

    return _convert(rounded.tolist())


def quantize_draws_for_json(
    draws: dict[str, np.ndarray],
    decimals: int = 4,
) -> dict[str, Any]:
    """Quantize canonical draw arrays into compact JSON-ready nested lists."""
    return {
        var_name: _quantize_array_for_json(draws[var_name], decimals=decimals)
        for var_name in CANONICAL_POSTERIOR_VARS
    }


def build_school_metadata(
    school_cycles_df: pd.DataFrame,
    registry: list[SchoolRegistryEntry],
) -> list[dict[str, Any]]:
    """Build ordered school metadata dicts for ``evaluator.py`` and ``schools.json``."""
    slug_col = "slug" if "slug" in school_cycles_df.columns else "school_slug"
    grouped = {str(slug): grp for slug, grp in school_cycles_df.groupby(slug_col, sort=False)}
    c7_cols = [c for c in school_cycles_df.columns if c.startswith("c7_")]

    meta_list: list[dict[str, Any]] = []
    for entry in registry:
        grp = grouped.get(entry.slug)
        if grp is None or grp.empty:
            continue

        sorted_grp = grp.sort_values(
            by="cycle_year",
            key=lambda s: s.map(lambda y: CYCLE_ORDER.get(str(y), 999)),
        )
        cycle_years = [str(y) for y in sorted_grp["cycle_year"].tolist()]
        cycles_dict: dict[str, dict[str, Any]] = {}
        published_years: list[str] = []
        latest_residency_shares: dict[str, float] | None = None
        latest_c7: dict[str, str] = {}

        for _, row in sorted_grp.iterrows():
            cy = str(row["cycle_year"])
            published = bool(row.get("published", False))
            if published:
                published_years.append(cy)

            raw_gpa_bands = row.get("gpa_bands_json")
            gpa_bands: dict[str, float] | None = None
            if raw_gpa_bands is not None and not pd.isna(raw_gpa_bands):
                try:
                    gpa_bands = json.loads(str(raw_gpa_bands))
                except (TypeError, ValueError, json.JSONDecodeError):
                    gpa_bands = None

            res_counts: dict[str, dict[str, int | None]] = {}
            res_app_totals: dict[str, int] = {}
            for rkey in ("in_state", "out_of_state", "international"):
                r_app = _clean_json_scalar(row.get(f"residency_{rkey}_applied"))
                r_adm = _clean_json_scalar(row.get(f"residency_{rkey}_admitted"))
                if r_app is not None or r_adm is not None:
                    res_counts[rkey] = {"applied": r_app, "admitted": r_adm}
                if r_app is not None and int(r_app) > 0:
                    res_app_totals[rkey] = int(r_app)

            cycle_res_shares: dict[str, float] | None = None
            if len(res_app_totals) == 3:
                tot_res_app = sum(res_app_totals.values())
                if tot_res_app > 0:
                    cycle_res_shares = {
                        rkey: round(res_app_totals[rkey] / tot_res_app, 6)
                        for rkey in ("in_state", "out_of_state", "international")
                    }
                    latest_residency_shares = cycle_res_shares

            c7_row = {
                col.removeprefix("c7_"): str(row[col])
                for col in c7_cols
                if pd.notna(row.get(col))
            }
            if published and c7_row:
                latest_c7 = c7_row

            cycles_dict[cy] = {
                "published": published,
                "test_policy": str(row["test_policy"]),
                "ea_reporting_status": str(row.get("ea_reporting_status", "not_offered")),
                "gpa_basis": str(row.get("gpa_basis", "unknown")),
                "gpa_basis_note": _clean_json_scalar(row.get("gpa_basis_note")) or "",
                "c11_masked": bool(row.get("c11_masked", True)),
                "applied": _clean_json_scalar(row.get("applied")),
                "admitted": _clean_json_scalar(row.get("admitted")),
                "enrolled": _clean_json_scalar(row.get("enrolled")),
                "admit_rate": _clean_json_scalar(row.get("admit_rate")),
                "ed_applied": _clean_json_scalar(row.get("ed_applied")),
                "ed_admitted": _clean_json_scalar(row.get("ed_admitted")),
                "ea_applied": _clean_json_scalar(row.get("ea_applied")),
                "ea_admitted": _clean_json_scalar(row.get("ea_admitted")),
                "sat_p25": _clean_json_scalar(row.get("sat_p25")),
                "sat_p50": _clean_json_scalar(row.get("sat_p50")),
                "sat_p75": _clean_json_scalar(row.get("sat_p75")),
                "act_p25": _clean_json_scalar(row.get("act_p25")),
                "act_p50": _clean_json_scalar(row.get("act_p50")),
                "act_p75": _clean_json_scalar(row.get("act_p75")),
                "pct_submitting_sat": _clean_json_scalar(row.get("pct_submitting_sat")),
                "pct_submitting_act": _clean_json_scalar(row.get("pct_submitting_act")),
                "gpa_bands": gpa_bands,
                "pct_reporting_gpa": _clean_json_scalar(row.get("pct_reporting_gpa")),
                "residency_counts": res_counts if res_counts else None,
                "residency_shares": cycle_res_shares,
                "scorecard_adm_rate": _clean_json_scalar(row.get("scorecard_adm_rate")),
                "scorecard_sat_25": _clean_json_scalar(row.get("scorecard_sat_25")),
                "scorecard_sat_50": _clean_json_scalar(row.get("scorecard_sat_50")),
                "scorecard_sat_75": _clean_json_scalar(row.get("scorecard_sat_75")),
                "scorecard_cds_lag_note": _clean_json_scalar(row.get("scorecard_cds_lag_note")) or "",
                "source_url": _clean_json_scalar(row.get("source_url")) or "",
                "source_type": _clean_json_scalar(row.get("source_type")) or "",
                "verified_date": _clean_json_scalar(row.get("verified_date")) or "",
            }

        latest_verified = published_years[-1] if published_years else cycle_years[-1]
        meta_list.append(
            {
                "slug": entry.slug,
                "name": entry.name,
                "unitid": int(entry.unitid),
                "state": entry.state,
                "control": entry.control,
                "archetype": entry.archetype,
                "offers_ed": bool(entry.offers_ed),
                "offers_ea": bool(entry.offers_ea),
                "is_restrictive_ea": bool(entry.is_restrictive_ea),
                "announced_2026_27_test_policy": entry.announced_2026_27_test_policy,
                "latest_verified_cycle": latest_verified,
                "cycle_years": cycle_years,
                "c7": latest_c7,
                "residency_shares": latest_residency_shares,
                "cycles": cycles_dict,
            }
        )
    return meta_list


def _pick_school_index(
    school_meta: list[dict[str, Any]],
    predicate: Any,
    fallback: int = 0,
) -> int:
    for idx, meta in enumerate(school_meta):
        if predicate(meta):
            return idx
    return fallback


def generate_parity_fixtures(
    draws_quantized: dict[str, np.ndarray],
    school_meta: list[dict[str, Any]],
    z_drift: np.ndarray,
) -> dict[str, Any]:
    """Generate diverse Python-evaluated parity fixtures for browser JS verification."""
    def _latest_policy(m: dict[str, Any]) -> str:
        cy = m["latest_verified_cycle"]
        return str(m["cycles"][cy]["test_policy"])

    def _latest_ea_status(m: dict[str, Any]) -> str:
        cy = m["latest_verified_cycle"]
        return str(m["cycles"][cy]["ea_reporting_status"])

    idx_req = _pick_school_index(school_meta, lambda m: _latest_policy(m) == "required")
    idx_opt_ed = _pick_school_index(
        school_meta, lambda m: _latest_policy(m) == "optional" and m["offers_ed"]
    )
    idx_flex = _pick_school_index(
        school_meta, lambda m: _latest_policy(m) == "flexible", fallback=idx_opt_ed
    )
    idx_blind = _pick_school_index(school_meta, lambda m: _latest_policy(m) == "blind")
    idx_unrep_ea = _pick_school_index(
        school_meta, lambda m: m["offers_ea"] and _latest_ea_status(m) == "pooled_unreported"
    )
    idx_opt_unrep_ea = _pick_school_index(
        school_meta,
        lambda m: (
            _latest_policy(m) == "optional"
            and m["offers_ea"]
            and _latest_ea_status(m) == "pooled_unreported"
        ),
        fallback=idx_unrep_ea,
    )
    idx_rep_ea = _pick_school_index(
        school_meta,
        lambda m: m["offers_ea"] and _latest_ea_status(m) == "reported",
        fallback=idx_unrep_ea,
    )
    idx_lac = _pick_school_index(
        school_meta, lambda m: m.get("archetype") == "top_lac_ed", fallback=idx_opt_ed
    )
    idx_pub = _pick_school_index(
        school_meta,
        lambda m: m["control"] == "public" and _latest_policy(m) != "blind",
        fallback=idx_blind,
    )
    idx_switcher = _pick_school_index(
        school_meta,
        lambda m: (
            m.get("announced_2026_27_test_policy") is not None
            and m["announced_2026_27_test_policy"] != _latest_policy(m)
        ),
        fallback=idx_opt_ed,
    )
    pub_state = str(school_meta[idx_pub]["state"])
    oos_state = "TX" if pub_state != "TX" else "NY"

    cases: list[tuple[str, int, ApplicantProfile]] = [
        (
            "required_with_sat",
            idx_req,
            ApplicantProfile(gpa=3.92, sat=1540.0, round="RD", home_state="MA"),
        ),
        (
            "required_missing_score",
            idx_req,
            ApplicantProfile(gpa=3.92, sat=None, act=None, round="RD", home_state="MA"),
        ),
        (
            "optional_ed_submit_sat",
            idx_opt_ed,
            ApplicantProfile(gpa=3.85, sat=1490.0, round="ED", home_state="NY"),
        ),
        (
            "optional_rd_omit_score",
            idx_opt_ed,
            ApplicantProfile(gpa=3.85, sat=None, act=None, round="RD", home_state="NY"),
        ),
        (
            "flexible_submit_sat",
            idx_flex,
            ApplicantProfile(gpa=3.86, sat=1500.0, round="RD", home_state="NY"),
        ),
        (
            "flexible_omit_score",
            idx_flex,
            ApplicantProfile(gpa=3.86, sat=None, act=None, round="RD", home_state="NY"),
        ),
        (
            "optional_act_concordance",
            idx_opt_ed,
            ApplicantProfile(gpa=3.78, sat=None, act=33.0, round="RD", home_state="CA"),
        ),
        (
            "unreported_ea_pooled",
            idx_unrep_ea,
            ApplicantProfile(gpa=3.90, sat=1510.0, round="EA_or_REA", home_state="CA"),
        ),
        (
            "optional_unreported_ea_pooled",
            idx_opt_unrep_ea,
            ApplicantProfile(gpa=3.90, sat=1510.0, round="EA_or_REA", home_state="CA"),
        ),
        (
            "reported_ea_public",
            idx_rep_ea,
            ApplicantProfile(gpa=3.85, sat=1460.0, round="EA_or_REA", home_state="VA"),
        ),
        (
            "top_lac_ed",
            idx_lac,
            ApplicantProfile(gpa=3.92, sat=1510.0, round="ED", home_state="MA"),
        ),
        (
            "blind_uc_ignores_high_sat",
            idx_blind,
            ApplicantProfile(gpa=3.95, sat=1590.0, round="RD", home_state="CA"),
        ),
        (
            "blind_uc_ed_unsupported",
            idx_blind,
            ApplicantProfile(gpa=3.95, sat=None, round="ED", home_state="CA"),
        ),
        (
            "public_in_state",
            idx_pub,
            ApplicantProfile(gpa=3.80, sat=1440.0, round="RD", home_state=pub_state),
        ),
        (
            "public_out_of_state",
            idx_pub,
            ApplicantProfile(gpa=3.80, sat=1440.0, round="RD", home_state=oos_state),
        ),
        (
            "public_international",
            idx_pub,
            ApplicantProfile(
                gpa=3.80, sat=1440.0, round="RD", home_state="CA", is_international=True
            ),
        ),
        (
            "sigma_h_tight_0_5x",
            idx_opt_ed,
            ApplicantProfile(
                gpa=3.95, sat=1550.0, round="RD", home_state="CA", sigma_h_multiplier=0.5
            ),
        ),
        (
            "sigma_h_wide_1_5x",
            idx_opt_ed,
            ApplicantProfile(
                gpa=3.95, sat=1550.0, round="RD", home_state="CA", sigma_h_multiplier=1.5
            ),
        ),
        (
            "forecast_2026_27_policy_switch",
            idx_switcher,
            ApplicantProfile(
                gpa=3.88, sat=1500.0, round="RD", home_state="CA", cycle="2026-27_forecast"
            ),
        ),
        (
            "extreme_clamped_inputs",
            idx_opt_ed,
            ApplicantProfile(gpa=4.5, sat=None, act=40.0, round="RD", home_state="CA"),
        ),
        (
            "extreme_low_clamped_sat",
            idx_opt_ed,
            ApplicantProfile(gpa=0.0, sat=200.0, round="RD", home_state="CA"),
        ),
        (
            "extreme_low_clamped_act",
            idx_opt_ed,
            ApplicantProfile(gpa=1.5, sat=None, act=8.0, round="RD", home_state="CA"),
        ),
    ]

    fixtures: list[dict[str, Any]] = []
    for name, s_idx, profile in cases:
        summary = evaluate_school(
            draws_quantized, s_idx, school_meta[s_idx], profile, z_drift=z_drift
        )
        counterfactuals = evaluate_counterfactuals(
            draws_quantized, s_idx, school_meta[s_idx], profile, z_drift=z_drift
        )
        fixtures.append(
            {
                "name": name,
                "school_idx": s_idx,
                "school_slug": school_meta[s_idx]["slug"],
                "profile": asdict(profile),
                "expected": asdict(summary),
                "counterfactuals": counterfactuals,
            }
        )

    return {"n_fixtures": len(fixtures), "fixtures": fixtures}


def export_web_artifacts(
    idata_by_config: dict[str, Any],
    data: PreparedModelData,
    school_meta: list[dict[str, Any]],
    out_dir: Path,
    n_draws_web: int = 400,
    decimals: int = 4,
) -> dict[str, Any]:
    """Export compact web JSON payloads and verify total gzipped size < 2 MB."""
    if "baseline" not in idata_by_config:
        raise KeyError("idata_by_config must include 'baseline'")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic z_drift shared identically between Python parity fixtures & JS constants.json
    z_drift_raw = deterministic_z_drift(n_draws_web, seed=Z_DRIFT_SEED)
    z_drift_export = np.round(z_drift_raw, decimals)
    z_drift_export[z_drift_export == 0.0] = 0.0

    oat_meta_by_name = {cfg.name: cfg for cfg in get_oat_configs()}
    oat_configs_export: list[dict[str, Any]] = []
    draws_baseline_np: dict[str, np.ndarray] | None = None

    for config_name, idata in idata_by_config.items():
        full_draws = extract_posterior_draws(idata)
        thinned = thin_draws(full_draws, n_draws_web=n_draws_web)
        quantized_json = quantize_draws_for_json(thinned, decimals=decimals)

        filename = (
            "draws_baseline.json"
            if config_name == "baseline"
            else f"draws_oat_{config_name}.json"
        )
        _write_compact_json(out_dir / filename, quantized_json)

        if config_name == "baseline":
            draws_baseline_np = {
                k: np.asarray(v, dtype=float) for k, v in quantized_json.items()
            }

        cfg_obj = oat_meta_by_name.get(config_name)
        oat_configs_export.append(
            {
                "name": config_name,
                "label": cfg_obj.label if cfg_obj is not None else config_name,
                "axis": cfg_obj.axis if cfg_obj is not None else config_name,
                "value": cfg_obj.value if cfg_obj is not None else 0.0,
                "baseline_value": cfg_obj.baseline_value if cfg_obj is not None else 0.0,
                "description": cfg_obj.description if cfg_obj is not None else "",
                "file": filename,
            }
        )

    constants_payload = {
        "reference_gpa_mean": REFERENCE_GPA_MEAN,
        "reference_gpa_sd": REFERENCE_GPA_SD,
        "reference_sat_mean": REFERENCE_SAT_MEAN,
        "reference_sat_sd": REFERENCE_SAT_SD,
        "act_to_sat_table": {str(k): int(v) for k, v in ACT_TO_SAT_TABLE.items()},
        "reach_threshold": REACH_THRESHOLD,
        "target_threshold": TARGET_THRESHOLD,
        "sigma_h_min": SIGMA_H_MIN,
        "sigma_h_max": SIGMA_H_MAX,
        "z_drift_seed": Z_DRIFT_SEED,
        "n_draws_web": int(n_draws_web),
        "school_slugs": list(data.school_slugs),
        "cycle_years": list(data.cycle_years),
        "oat_configs": oat_configs_export,
        "z_drift": z_drift_export.tolist(),
    }
    _write_compact_json(out_dir / "constants.json", constants_payload)
    _write_compact_json(out_dir / "schools.json", school_meta)

    assert draws_baseline_np is not None
    actual_d = int(draws_baseline_np["alpha"].shape[0])
    z_drift_for_parity = z_drift_export[:actual_d]
    parity_payload = generate_parity_fixtures(
        draws_quantized=draws_baseline_np,
        school_meta=school_meta,
        z_drift=z_drift_for_parity,
    )
    _write_compact_json(out_dir / "parity_fixtures.json", parity_payload)

    file_stats: dict[str, dict[str, int]] = {}
    total_raw = 0
    total_gz = 0
    for json_path in sorted(out_dir.glob("*.json")):
        raw_bytes = json_path.read_bytes()
        gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
        file_stats[json_path.name] = {
            "raw_bytes": len(raw_bytes),
            "gzip_bytes": len(gz_bytes),
        }
        total_raw += len(raw_bytes)
        total_gz += len(gz_bytes)

    if total_gz >= 2 * 1024 * 1024:
        raise ValueError(
            f"Total gzipped web JSON payload ({total_gz} bytes) exceeds 2 MB limit"
        )

    return {
        "out_dir": str(out_dir),
        "n_draws_web": actual_d,
        "decimals": decimals,
        "total_raw_bytes": total_raw,
        "total_gzip_bytes": total_gz,
        "files": file_stats,
    }
