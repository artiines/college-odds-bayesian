"""CLI to download or refilter official keyless bulk College Scorecard data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from college_odds.data.scorecard import (
    DEFAULT_SCORECARD_ZIP_URL,
    download_and_extract_scorecard,
    refilter_from_local_all,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and filter keyless bulk U.S. Dept. of Education College Scorecard data."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/scorecard"),
        help="Directory to write all_4yr_scorecard.csv, national_context.csv, and metadata.json.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_SCORECARD_ZIP_URL,
        help="Official keyless bulk College Scorecard zip URL.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Optional path to schools_registry.csv to also write cohort_scorecard.csv.",
    )
    parser.add_argument(
        "--from-local-all",
        action="store_true",
        help="Offline mode: refilter existing all_4yr_scorecard.csv without downloading.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.from_local_all:
        metadata = refilter_from_local_all(
            output_dir=args.output_dir,
            registry_path=args.registry,
        )
    else:
        metadata = download_and_extract_scorecard(
            output_dir=args.output_dir,
            zip_url=args.url,
            registry_path=args.registry,
        )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
