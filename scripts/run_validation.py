"""Run all validation suites (PPCs, LOO 2025-26 backtest, UC calibration) and emit JSON."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from college_odds.data.cds_loader import load_registry
from college_odds.data.uc_loader import load_uc_validation
from college_odds.inference.exporter import build_school_metadata
from college_odds.model.latent_index import CANONICAL_POSTERIOR_VARS, prepare_model_data
from college_odds.model.priors import ModelConfig
from college_odds.validation.backtest import run_loo_year_backtest
from college_odds.validation.ppc import compute_cds_ppcs
from college_odds.validation.uc_validation import evaluate_uc_validation

MAX_WEB_DATA_GZIP_BYTES: int = 2 * 1024 * 1024


def _round_compact(obj: Any, digits: int = 4) -> Any:
    if isinstance(obj, dict):
        return {str(k): _round_compact(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_compact(v, digits) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return round(f, digits)
    return obj


def _load_baseline_draws(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as npz:
        return {k: np.asarray(npz[k], dtype=float) for k in CANONICAL_POSTERIOR_VARS}


def _baseline_config_from_diagnostics(diag_path: Path) -> ModelConfig:
    if not diag_path.exists():
        return ModelConfig(name="baseline", n_quad=11, target_accept=0.95)
    raw = json.loads(diag_path.read_text(encoding="utf-8"))
    cfg = raw.get("config") or {}
    return ModelConfig(
        name="baseline",
        rho_pool=float(cfg.get("rho_pool", 0.55)),
        kappa1_prior_mean=float(cfg.get("kappa1_prior_mean", 1.6)),
        tau_miss_scale=float(cfg.get("tau_miss_scale", 0.25)),
        yield_disp_scale=float(cfg.get("yield_disp_scale", 0.15)),
        n_quad=int(cfg.get("n_quad", 11)),
        draws=int(cfg.get("draws", 700)),
        tune=int(cfg.get("tune", 800)),
        chains=int(cfg.get("chains", 2)),
        target_accept=float(cfg.get("target_accept", 0.95)),
        random_seed=int(cfg.get("random_seed", 42)),
    )


def _compact_entry(entry: dict[str, Any], keep_keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: entry[k] for k in keep_keys if k in entry}


def _build_compact_web_payload(
    synthetic: dict[str, Any] | None,
    ppc: dict[str, Any],
    backtest: dict[str, Any],
    uc_val: dict[str, Any],
    diagnostics_baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    compact_synth: dict[str, Any] | None = None
    if synthetic is not None:
        compact_synth = {
            "metadata": {
                "seed": synthetic["metadata"]["seed"],
                "n_schools": synthetic["metadata"]["n_schools"],
                "n_cycles": synthetic["metadata"]["n_cycles"],
                "n_applicants_per_school": synthetic["metadata"]["n_applicants_per_school"],
                "config": synthetic["metadata"]["config"],
            },
            "diagnostics": synthetic["diagnostics"],
            "data_summary": synthetic["data_summary"],
            "metrics": synthetic["metrics"],
            "metrics_active_only": synthetic["metrics_active_only"],
            "all_canonical_metrics_active_only": synthetic.get(
                "all_canonical_metrics_active_only"
            ),
        }

    ppc_keep = (
        "metric",
        "school",
        "cycle",
        "observed",
        "q05",
        "q25",
        "q50",
        "q75",
        "q95",
        "residual",
        "abs_error",
        "covered_90",
    )
    ppc_compact = {
        "metadata": ppc["metadata"],
        "metrics": ppc["metrics"],
        "worst_residuals": [
            _compact_entry(e, ppc_keep) for e in ppc["worst_residuals"][:25]
        ],
        "worst_sat_residuals": [
            _compact_entry(e, ppc_keep) for e in ppc["worst_sat_residuals"][:20]
        ],
        "observations": {
            "overall_admit_rate": [
                _compact_entry(e, ppc_keep) for e in ppc["observations"]["overall_admit_rate"]
            ],
            "sat_p50": [
                _compact_entry(e, ppc_keep) for e in ppc["observations"]["sat_p50"]
            ],
            "pct_submitting": [
                _compact_entry(e, ppc_keep) for e in ppc["observations"]["pct_submitting"]
            ],
        },
    }

    uc_keep = (
        "campus_slug",
        "cycle_year",
        "gpa_band",
        "rigor_boost",
        "applicants",
        "admits",
        "observed",
        "q05",
        "q25",
        "q50",
        "q75",
        "q95",
        "residual",
        "covered_90",
        "unweighted_gpa_mid",
        "bridged_uc_gpa_mid",
        "bridged_uc_gpa_high",
        "residency_share_source",
    )
    uc_compact = {
        "metadata": uc_val["metadata"],
        "best_rigor_boost": uc_val["best_rigor_boost"],
        "summary_by_rigor_boost": uc_val["summary_by_rigor_boost"],
        "rows": [_compact_entry(r, uc_keep) for r in uc_val["rows"]],
    }

    bt_keep = (
        "school",
        "cycle",
        "observed",
        "q05",
        "q25",
        "q50",
        "q75",
        "q95",
        "residual",
        "abs_error",
        "covered_90",
        "train_last_policy",
        "holdout_policy",
        "policy_switched",
    )
    backtest_compact = {
        "holdout_year": backtest["holdout_year"],
        "train_years": backtest["train_years"],
        "policy_assumption": backtest["policy_assumption"],
        "train_diagnostics": backtest["train_diagnostics"],
        "skipped_school_slugs": backtest["skipped_school_slugs"],
        "policy_switching_school_slugs": backtest["policy_switching_school_slugs"],
        "metrics": backtest["metrics"],
        "per_school_admit_rate": [
            _compact_entry(r, bt_keep) for r in backtest["per_school_admit_rate"]
        ],
        "per_school_sat_quartiles": [
            _compact_entry(r, bt_keep) for r in backtest["per_school_sat_quartiles"]
        ],
    }

    return _round_compact(
        {
            "baseline_diagnostics": diagnostics_baseline,
            "synthetic": compact_synth,
            "ppc": ppc_compact,
            "backtest": backtest_compact,
            "uc_validation": uc_compact,
        },
        digits=4,
    )


def _check_web_payload_sizes(web_data_dir: Path) -> dict[str, Any]:
    files: dict[str, dict[str, int]] = {}
    total_raw = 0
    total_gz = 0
    for p in sorted(web_data_dir.glob("*.json")):
        raw = p.read_bytes()
        gz = gzip.compress(raw, compresslevel=9)
        files[p.name] = {"raw_bytes": len(raw), "gzip_bytes": len(gz)}
        total_raw += len(raw)
        total_gz += len(gz)
    if total_gz >= MAX_WEB_DATA_GZIP_BYTES:
        raise ValueError(
            f"Total gzipped web/public/data payload ({total_gz:,} bytes) exceeds 2 MB limit "
            f"({MAX_WEB_DATA_GZIP_BYTES:,} bytes)"
        )
    return {"total_raw_bytes": total_raw, "total_gzip_bytes": total_gz, "files": files}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task 8 validation suites.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--web-data-dir", type=Path, default=Path("web/public/data"))
    parser.add_argument("--backtest-draws", type=int, default=500)
    parser.add_argument("--backtest-tune", type=int, default=500)
    parser.add_argument("--backtest-chains", type=int, default=2)
    parser.add_argument("--backtest-n-quad", type=int, default=11)
    parser.add_argument("--backtest-target-accept", type=float, default=0.95)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    school_cycles_df = pd.read_parquet(args.data_dir / "school_cycles.parquet")
    national_context_df = pd.read_parquet(args.data_dir / "national_context.parquet")
    registry = load_registry(args.data_dir / "schools_registry.csv")
    data = prepare_model_data(school_cycles_df, national_context_df, registry)
    school_meta = build_school_metadata(school_cycles_df, registry)
    uc_rows = load_uc_validation(Path("data/raw/uc_validation/uc_gpa_residency.csv"))

    draws = _load_baseline_draws(args.artifacts_dir / "idata_baseline.npz")
    diag_baseline_path = args.artifacts_dir / "diagnostics_baseline.json"
    diagnostics_baseline = (
        json.loads(diag_baseline_path.read_text(encoding="utf-8"))
        if diag_baseline_path.exists()
        else None
    )
    baseline_cfg = _baseline_config_from_diagnostics(diag_baseline_path)

    synth_path = args.artifacts_dir / "validation_synthetic.json"
    synthetic = (
        json.loads(synth_path.read_text(encoding="utf-8")) if synth_path.exists() else None
    )

    print("[1/3] Computing CDS posterior predictive checks (PPCs)...", flush=True)
    ppc = compute_cds_ppcs(draws, data, baseline_cfg)
    ov_m = ppc["metrics"]["overall_admit_rate"]
    print(
        f"  PPC overall admit rate: MAE={ov_m['mae']:.4f}, RMSE={ov_m['rmse']:.4f}, "
        f"cov50={ov_m['coverage_50']:.3f}, cov90={ov_m['coverage_90']:.3f} (n={ov_m['n_obs']})",
        flush=True,
    )

    print("[2/3] Evaluating official UC weighted-capped GPA-band calibration...", flush=True)
    uc_val = evaluate_uc_validation(
        draws, school_meta, uc_rows, rigor_boosts=(0.20, 0.30, 0.40)
    )
    best_rb_key = f"{uc_val['best_rigor_boost']:.2f}"
    uc_m = uc_val["summary_by_rigor_boost"][best_rb_key]
    print(
        f"  UC best rigor_boost={best_rb_key}: MAE={uc_m['mae']:.4f}, "
        f"cov50={uc_m['coverage_50']:.3f}, cov90={uc_m['coverage_90']:.3f} (n={uc_m['n_obs']})",
        flush=True,
    )

    backtest_cfg = ModelConfig(
        name="loo_backtest_2025_26",
        n_quad=args.backtest_n_quad,
        draws=args.backtest_draws,
        tune=args.backtest_tune,
        chains=args.backtest_chains,
        target_accept=args.backtest_target_accept,
        random_seed=args.random_seed,
    )
    print(
        f"[3/3] Running LOO temporal backtest (train 2023-24/2024-25 -> holdout 2025-26, "
        f"n_quad={backtest_cfg.n_quad}, draws={backtest_cfg.draws}, tune={backtest_cfg.tune}, "
        f"chains={backtest_cfg.chains}, target_accept={backtest_cfg.target_accept})...",
        flush=True,
    )
    backtest = run_loo_year_backtest(
        school_cycles_df, national_context_df, registry, backtest_cfg
    )
    bt_all = backtest["metrics"]["admit_rate"]["all_schools"]
    bt_diag = backtest["train_diagnostics"]
    print(
        f"  LOO 2025-26 admit rate: MAE={bt_all['mae']:.4f}, RMSE={bt_all['rmse']:.4f}, "
        f"cov50={bt_all['coverage_50']:.3f}, cov90={bt_all['coverage_90']:.3f} (n={bt_all['n_obs']}) | "
        f"max_rhat={bt_diag['max_rhat']:.3f} ({bt_diag.get('worst_rhat_var')}) "
        f"min_ess={bt_diag['min_ess_bulk']:.1f} div={bt_diag['n_divergences']} "
        f"elapsed={bt_diag['elapsed_seconds']:.1f}s",
        flush=True,
    )

    full_payload = _round_compact(
        {
            "baseline_diagnostics": diagnostics_baseline,
            "synthetic": synthetic,
            "ppc": ppc,
            "backtest": backtest,
            "uc_validation": uc_val,
        },
        digits=5,
    )
    full_path = args.artifacts_dir / "validation_full.json"
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")

    web_payload = _build_compact_web_payload(
        synthetic, ppc, backtest, uc_val, diagnostics_baseline
    )
    web_path = args.web_data_dir / "validation.json"
    web_path.parent.mkdir(parents=True, exist_ok=True)
    web_path.write_text(
        json.dumps(web_payload, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )

    size_report = _check_web_payload_sizes(args.web_data_dir)
    val_stats = size_report["files"]["validation.json"]
    print(
        f"Wrote {full_path} ({full_path.stat().st_size:,} bytes) and "
        f"{web_path} (raw={val_stats['raw_bytes']:,}, gz={val_stats['gzip_bytes']:,}). "
        f"Total web/public/data gzipped={size_report['total_gzip_bytes']:,} bytes "
        f"(limit={MAX_WEB_DATA_GZIP_BYTES:,}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
