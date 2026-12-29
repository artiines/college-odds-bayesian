"""CLI to validate raw Scorecard/CDS/UC inputs and emit processed dataset artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from college_odds.data.dataset_builder import build_processed_dataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build validated processed modeling tables and data_audit.json."
    )
    parser.add_argument(
        "--scorecard-dir",
        type=Path,
        default=Path("data/raw/scorecard"),
        help="Directory containing national_context.csv and cohort_scorecard.csv.",
    )
    parser.add_argument(
        "--cds-dir",
        type=Path,
        default=Path("data/raw/cds"),
        help="Directory containing schools_registry.csv and schools/<slug>.yaml files.",
    )
    parser.add_argument(
        "--uc-path",
        type=Path,
        default=Path("data/raw/uc_validation/uc_gpa_residency.csv"),
        help="Path to uc_gpa_residency.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for Parquet tables, registry copy, and data_audit.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    audit = build_processed_dataset(
        scorecard_dir=args.scorecard_dir,
        cds_dir=args.cds_dir,
        uc_path=args.uc_path,
        out_dir=args.out_dir,
    )
    summary = {k: v for k, v in audit.items() if k != "missingness_matrix"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
