"""Fit the hierarchical Bayesian admissions model (baseline + 8 OAT sensitivity sweeps).

Runs each configuration in an isolated subprocess (cores=1 NumbaLinker) so up to
``--max-workers`` configurations execute concurrently across CPU cores without Numba
thread contention, then exports compact ``artifacts/idata_*.npz``,
``artifacts/diagnostics.json``, and ``web/public/data/*.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from college_odds.data.cds_loader import load_registry
from college_odds.inference.exporter import (
    build_school_metadata,
    export_web_artifacts,
    extract_posterior_draws,
)
from college_odds.model.latent_index import (
    CANONICAL_POSTERIOR_VARS,
    PreparedModelData,
    build_pymc_model,
    prepare_model_data,
    sample_model,
)
from college_odds.model.priors import ModelConfig, get_oat_configs


def _load_inputs(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[Any], PreparedModelData, list[dict[str, Any]]]:
    school_cycles_df = pd.read_parquet(data_dir / "school_cycles.parquet")
    national_context_df = pd.read_parquet(data_dir / "national_context.parquet")
    registry = load_registry(data_dir / "schools_registry.csv")
    data = prepare_model_data(school_cycles_df, national_context_df, registry)
    school_meta = build_school_metadata(school_cycles_df, registry)
    return school_cycles_df, national_context_df, registry, data, school_meta


def _apply_sampling_overrides(
    cfg: ModelConfig,
    args: argparse.Namespace,
) -> ModelConfig:
    if args.quick:
        cfg.n_quad = 7
        cfg.draws = 150
        cfg.tune = 150
        cfg.chains = 2
        cfg.target_accept = 0.92
        return cfg

    is_baseline = cfg.name == "baseline"
    cfg.n_quad = args.n_quad
    cfg.draws = args.baseline_draws if is_baseline else args.oat_draws
    cfg.tune = args.baseline_tune if is_baseline else args.oat_tune
    cfg.chains = args.chains
    cfg.target_accept = args.target_accept
    return cfg


def _fit_single_config(
    cfg: ModelConfig,
    data: PreparedModelData,
    artifacts_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    print(
        f"[{cfg.name}] Building PyMC model (n_quad={cfg.n_quad}, draws={cfg.draws}, "
        f"tune={cfg.tune}, chains={cfg.chains}, target_accept={cfg.target_accept})...",
        flush=True,
    )
    model = build_pymc_model(data, cfg)
    dt, diagnostics = sample_model(model, cfg)
    draws = extract_posterior_draws(dt)

    # Save float32 compressed .npz to keep artifacts lean while preserving >6 sig figs
    npz_path = artifacts_dir / f"idata_{cfg.name}.npz"
    np.savez_compressed(
        npz_path,
        **{k: np.asarray(draws[k], dtype=np.float32) for k in CANONICAL_POSTERIOR_VARS},
    )

    diag_payload = {
        **diagnostics,
        "config": {
            "name": cfg.name,
            "label": cfg.label,
            "axis": cfg.axis,
            "value": cfg.value,
            "baseline_value": cfg.baseline_value,
            "n_quad": cfg.n_quad,
            "draws": cfg.draws,
            "tune": cfg.tune,
            "chains": cfg.chains,
            "target_accept": cfg.target_accept,
            "random_seed": cfg.random_seed,
            "rho_pool": cfg.rho_pool,
            "kappa1_prior_mean": cfg.kappa1_prior_mean,
            "tau_miss_scale": cfg.tau_miss_scale,
            "yield_disp_scale": cfg.yield_disp_scale,
        },
        "npz_bytes": int(npz_path.stat().st_size),
    }
    diag_path = artifacts_dir / f"diagnostics_{cfg.name}.json"
    diag_path.write_text(json.dumps(diag_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{cfg.name}] Done in {diagnostics['elapsed_seconds']:.1f}s | "
        f"max_rhat={diagnostics['max_rhat']:.4f} ({diagnostics['worst_rhat_var']}) | "
        f"min_ess_bulk={diagnostics['min_ess_bulk']:.1f} ({diagnostics['worst_ess_var']}) | "
        f"div={diagnostics['n_divergences']} | min_bfmi={diagnostics['min_bfmi']:.3f}",
        flush=True,
    )
    return draws, diag_payload


def _load_npz_draws(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as npz:
        return {k: np.asarray(npz[k], dtype=float) for k in CANONICAL_POSTERIOR_VARS}


def _run_subprocess_config(
    config_name: str,
    args: argparse.Namespace,
) -> tuple[str, int, str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--config",
        config_name,
        "--data-dir",
        str(args.data_dir),
        "--artifacts-dir",
        str(args.artifacts_dir),
        "--web-data-dir",
        str(args.web_data_dir),
        "--baseline-draws",
        str(args.baseline_draws),
        "--baseline-tune",
        str(args.baseline_tune),
        "--oat-draws",
        str(args.oat_draws),
        "--oat-tune",
        str(args.oat_tune),
        "--chains",
        str(args.chains),
        "--target-accept",
        str(args.target_accept),
        "--n-quad",
        str(args.n_quad),
    ]
    if args.quick:
        cmd.append("--quick")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return config_name, proc.returncode, output.strip()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit baseline + 8 OAT PyMC models and export web JSON artifacts."
    )
    parser.add_argument("--config", type=str, default=None, help="Fit only one named config.")
    parser.add_argument("--export-only", action="store_true", help="Export JSON from existing .npz artifacts.")
    parser.add_argument("--quick", action="store_true", help="Small smoke-fit sampling budget.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--web-data-dir", type=Path, default=Path("web/public/data"))
    parser.add_argument("--baseline-draws", type=int, default=700)
    parser.add_argument("--baseline-tune", type=int, default=800)
    parser.add_argument("--oat-draws", type=int, default=550)
    parser.add_argument("--oat-tune", type=int, default=650)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--n-quad", type=int, default=11)
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--n-draws-web", type=int, default=400)
    parser.add_argument("--decimals", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    _, _, _, data, school_meta = _load_inputs(args.data_dir)
    configs = [_apply_sampling_overrides(cfg, args) for cfg in get_oat_configs()]
    config_by_name = {c.name: c for c in configs}

    if args.config is not None:
        if args.config not in config_by_name:
            raise ValueError(f"Unknown config {args.config!r}; valid: {list(config_by_name)}")
        _fit_single_config(config_by_name[args.config], data, args.artifacts_dir)
        return

    wall_start = time.perf_counter()
    if not args.export_only:
        print(
            f"Launching {len(configs)} OAT fits with max_workers={args.max_workers} "
            f"(baseline={args.baseline_draws}+{args.baseline_tune}x{args.chains}, "
            f"oat={args.oat_draws}+{args.oat_tune}x{args.chains}, target_accept={args.target_accept})...",
            flush=True,
        )
        failures: list[tuple[str, int, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(_run_subprocess_config, cfg.name, args): cfg.name
                for cfg in configs
            }
            for fut in concurrent.futures.as_completed(futures):
                cname, rc, out = fut.result()
                print(out, flush=True)
                if rc != 0:
                    failures.append((cname, rc, out))
        if failures:
            failed_names = [f[0] for f in failures]
            raise RuntimeError(f"Model fitting failed for configs: {failed_names}")

    # Load all .npz draws + per-config diagnostics and export web JSON artifacts
    idata_by_config: dict[str, dict[str, np.ndarray]] = {}
    diagnostics_by_config: dict[str, Any] = {}
    for cfg in configs:
        npz_path = args.artifacts_dir / f"idata_{cfg.name}.npz"
        diag_path = args.artifacts_dir / f"diagnostics_{cfg.name}.json"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing fitted artifact: {npz_path}")
        idata_by_config[cfg.name] = _load_npz_draws(npz_path)
        if diag_path.exists():
            diagnostics_by_config[cfg.name] = json.loads(diag_path.read_text(encoding="utf-8"))

    export_report = export_web_artifacts(
        idata_by_config=idata_by_config,
        data=data,
        school_meta=school_meta,
        out_dir=args.web_data_dir,
        n_draws_web=args.n_draws_web,
        decimals=args.decimals,
    )

    wall_elapsed = time.perf_counter() - wall_start
    diag_out_path = args.artifacts_dir / "diagnostics.json"
    if args.export_only and diag_out_path.exists():
        prev_diag = json.loads(diag_out_path.read_text(encoding="utf-8"))
        wall_elapsed = float(prev_diag.get("wall_seconds", wall_elapsed))
    if isinstance(export_report.get("out_dir"), str):
        export_report["out_dir"] = export_report["out_dir"].replace("\\", "/")
    combined_diagnostics = {
        "wall_seconds": round(wall_elapsed, 2),
        "n_schools": data.S,
        "n_cycles": data.T,
        "school_slugs": data.school_slugs,
        "cycle_years": data.cycle_years,
        "configs": diagnostics_by_config,
        "web_export": export_report,
    }
    diag_out_path.write_text(
        json.dumps(combined_diagnostics, indent=2) + "\n",
        encoding="utf-8",
    )

    gz_mb = export_report["total_gzip_bytes"] / (1024 * 1024)
    print(
        f"All {len(configs)} configs exported in {wall_elapsed:.1f}s wall time. "
        f"Web payload: {export_report['total_gzip_bytes']:,} bytes ({gz_mb:.3f} MB gzipped).",
        flush=True,
    )


if __name__ == "__main__":
    main()
