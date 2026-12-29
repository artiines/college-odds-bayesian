"""Loader and validator for official UC Information Center GPA-band tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from college_odds.data.schemas import UCGpaBandRow


def load_uc_validation(path: Path) -> list[UCGpaBandRow]:
    """Load and validate ``uc_gpa_residency.csv`` via Pydantic."""
    df = pd.read_csv(path)
    rows: list[UCGpaBandRow] = []
    for raw in df.to_dict(orient="records"):
        rows.append(
            UCGpaBandRow(
                campus_slug=str(raw["campus_slug"]).strip(),
                cycle_year=str(raw["cycle_year"]).strip(),
                residency=str(raw["residency"]).strip(),
                gpa_band_low=float(raw["gpa_band_low"]),
                gpa_band_high=float(raw["gpa_band_high"]),
                applicants=int(raw["applicants"]),
                admits=int(raw["admits"]),
                gpa_scale=str(raw["gpa_scale"]).strip(),
                source_url=str(raw["source_url"]).strip(),
            )
        )
    return rows
