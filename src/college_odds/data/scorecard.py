"""Keyless bulk U.S. Department of Education College Scorecard ingestion and filtering."""

from __future__ import annotations

import hashlib
import json
import tempfile
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Verified official keyless bulk download URL from https://collegescorecard.ed.gov/data/
DEFAULT_SCORECARD_ZIP_URL: str = (
    "https://ed-public-download.scorecard.network/downloads/"
    "Most-Recent-Cohorts-Institution_11022026.zip"
)

SCORECARD_COLUMNS: list[str] = [
    "UNITID",
    "INSTNM",
    "STABBR",
    "CONTROL",
    "HIGHDEG",
    "PREDDEG",
    "OPENADMP",
    "ADM_RATE",
    "SAT_AVG",
    "SATVR25",
    "SATVR50",
    "SATVR75",
    "SATMT25",
    "SATMT50",
    "SATMT75",
    "ACTCM25",
    "ACTCM50",
    "ACTCM75",
    "UGDS",
]

SCORECARD_NA_VALUES: list[str] = ["PrivacySuppressed", "NULL", "null", "NA", ""]

_STRING_COLUMNS: tuple[str, ...] = ("INSTNM", "STABBR")
_INT_COLUMNS: tuple[str, ...] = (
    "UNITID",
    "CONTROL",
    "HIGHDEG",
    "PREDDEG",
    "OPENADMP",
    "UGDS",
)
_FLOAT_COLUMNS: tuple[str, ...] = (
    "ADM_RATE",
    "SAT_AVG",
    "SATVR25",
    "SATVR50",
    "SATVR75",
    "SATMT25",
    "SATMT50",
    "SATMT75",
    "ACTCM25",
    "ACTCM50",
    "ACTCM75",
)


def _normalize_scorecard_df(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce PrivacySuppressed/NULL strings to NaN and normalize column dtypes."""
    out = df.copy()
    out = out.replace(SCORECARD_NA_VALUES, np.nan)

    for col in _STRING_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()

    for col in _INT_COLUMNS:
        if col in out.columns:
            numeric = pd.to_numeric(out[col], errors="coerce")
            out[col] = numeric.round().astype("Int64") if numeric.notna().any() else numeric.astype("Int64")

    for col in _FLOAT_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    return out


def filter_national_context(df: pd.DataFrame) -> pd.DataFrame:
    """Filter Scorecard rows to 4-year non-open-admission schools with valid admit rates.

    Keeps PREDDEG == 3, OPENADMP != 1, and 0 < ADM_RATE < 1, and adds
    ``sat_total_25``, ``sat_total_50``, and ``sat_total_75`` when both verbal
    and math percentiles are present.
    """
    norm = _normalize_scorecard_df(df)

    is_four_year = norm["PREDDEG"].eq(3).fillna(False)
    is_not_open = norm["OPENADMP"].ne(1).fillna(True)
    adm_rate = norm["ADM_RATE"]
    has_valid_adm = adm_rate.notna() & (adm_rate > 0.0) & (adm_rate < 1.0)

    filtered = norm.loc[is_four_year & is_not_open & has_valid_adm].copy()

    for pct in (25, 50, 75):
        vr_col = f"SATVR{pct}"
        mt_col = f"SATMT{pct}"
        out_col = f"sat_total_{pct}"
        if vr_col in filtered.columns and mt_col in filtered.columns:
            vr = filtered[vr_col]
            mt = filtered[mt_col]
            both_present = vr.notna() & mt.notna()
            filtered[out_col] = np.where(both_present, vr + mt, np.nan).astype("float64")
        else:
            filtered[out_col] = np.nan

    return filtered.reset_index(drop=True)


def filter_cohort(df: pd.DataFrame, unitids: list[int]) -> tuple[pd.DataFrame, list[int]]:
    """Filter Scorecard DataFrame to target UNITIDs, returning missing IDs explicitly."""
    norm = _normalize_scorecard_df(df)
    target_ids: list[int] = []
    seen_targets: set[int] = set()
    for uid in unitids:
        uid_int = int(uid)
        if uid_int not in seen_targets:
            seen_targets.add(uid_int)
            target_ids.append(uid_int)

    unitid_col = norm["UNITID"]
    matched = norm.loc[unitid_col.isin(seen_targets)].copy().reset_index(drop=True)

    present_ids = set(int(x) for x in unitid_col.dropna().tolist())
    missing_unitids = [uid for uid in target_ids if uid not in present_ids]
    if missing_unitids:
        warnings.warn(
            f"Scorecard data is missing {len(missing_unitids)} requested UNITID(s): {missing_unitids}",
            UserWarning,
            stacklevel=2,
        )

    return matched, missing_unitids


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_institution_csv_member(zf: zipfile.ZipFile) -> str:
    """Locate the primary institution CSV inside a College Scorecard zip archive."""
    csv_members = [
        name
        for name in zf.namelist()
        if not name.endswith("/")
        and not Path(name).name.startswith(".")
        and "__MACOSX" not in Path(name).parts
        and name.lower().endswith(".csv")
    ]
    for name in csv_members:
        if Path(name).name.lower() == "most-recent-cohorts-institution.csv":
            return name
    for name in csv_members:
        if Path(name).name.lower().startswith("most-recent-cohorts-institution"):
            return name
    if len(csv_members) == 1:
        return csv_members[0]
    raise FileNotFoundError(
        f"Could not identify institution CSV inside Scorecard zip; found entries: {zf.namelist()}"
    )


def _load_registry_unitids(registry_path: Path) -> list[int]:
    """Read target UNITIDs from a school registry CSV file."""
    reg_df = pd.read_csv(registry_path)
    col_map = {col.lower(): col for col in reg_df.columns}
    if "unitid" not in col_map:
        raise ValueError(f"Registry file {registry_path} must contain a 'unitid' column")
    unitid_col = col_map["unitid"]
    return [int(x) for x in pd.to_numeric(reg_df[unitid_col], errors="raise").tolist()]


def download_and_extract_scorecard(
    output_dir: Path,
    zip_url: str = DEFAULT_SCORECARD_ZIP_URL,
    registry_path: Path | None = None,
) -> dict:
    """Download bulk College Scorecard zip, extract subsets, record metadata, and delete zip."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    temp_zip_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_dir,
            prefix="scorecard_tmp_",
            suffix=".zip",
            delete=False,
        ) as tmp_file:
            temp_zip_path = Path(tmp_file.name)
            with requests.get(zip_url, stream=True, timeout=(15, 180)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        tmp_file.write(chunk)

        sha256_hex = compute_sha256(temp_zip_path)
        target_col_set = set(SCORECARD_COLUMNS)

        with zipfile.ZipFile(temp_zip_path, "r") as zf:
            csv_member = _find_institution_csv_member(zf)
            with zf.open(csv_member, "r") as csv_stream:
                raw_df = pd.read_csv(
                    csv_stream,
                    usecols=lambda col: col in target_col_set,
                    na_values=SCORECARD_NA_VALUES,
                    keep_default_na=True,
                    low_memory=False,
                )
    finally:
        if temp_zip_path is not None:
            temp_zip_path.unlink(missing_ok=True)

    missing_columns = [col for col in SCORECARD_COLUMNS if col not in raw_df.columns]
    if missing_columns:
        warnings.warn(
            f"Scorecard CSV is missing expected column(s): {missing_columns}",
            UserWarning,
            stacklevel=2,
        )

    present_columns = [col for col in SCORECARD_COLUMNS if col in raw_df.columns]
    raw_df = raw_df[present_columns]

    norm_df = _normalize_scorecard_df(raw_df)
    all_4yr_df = norm_df.loc[norm_df["PREDDEG"].eq(3).fillna(False)].copy().reset_index(drop=True)
    national_context_df = filter_national_context(all_4yr_df)

    all_4yr_df.to_csv(output_dir / "all_4yr_scorecard.csv", index=False)
    national_context_df.to_csv(output_dir / "national_context.csv", index=False)

    metadata: dict = {
        "source_url": zip_url,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256_hex,
        "csv_member": csv_member,
        "row_count": int(len(norm_df)),
        "all_4yr_count": int(len(all_4yr_df)),
        "national_context_count": int(len(national_context_df)),
        "missing_columns": missing_columns,
    }

    if registry_path is not None:
        unitids = _load_registry_unitids(Path(registry_path))
        cohort_df, missing_unitids = filter_cohort(norm_df, unitids)
        cohort_df.to_csv(output_dir / "cohort_scorecard.csv", index=False)
        metadata["cohort_count"] = int(len(cohort_df))
        metadata["missing_cohort_unitids"] = missing_unitids

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def refilter_from_local_all(
    output_dir: Path,
    registry_path: Path | None = None,
) -> dict:
    """Re-build national_context.csv (and optional cohort_scorecard.csv) offline."""
    output_dir = Path(output_dir)
    all_4yr_path = output_dir / "all_4yr_scorecard.csv"
    if not all_4yr_path.exists():
        raise FileNotFoundError(
            f"Cannot run --from-local-all: missing {all_4yr_path}"
        )

    all_4yr_df = _normalize_scorecard_df(
        pd.read_csv(all_4yr_path, na_values=SCORECARD_NA_VALUES, keep_default_na=True, low_memory=False)
    )
    national_context_df = filter_national_context(all_4yr_df)
    national_context_df.to_csv(output_dir / "national_context.csv", index=False)

    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = {}

    metadata["all_4yr_count"] = int(len(all_4yr_df))
    metadata["national_context_count"] = int(len(national_context_df))
    metadata["refiltered_at"] = datetime.now(timezone.utc).isoformat()

    if registry_path is not None:
        unitids = _load_registry_unitids(Path(registry_path))
        cohort_df, missing_unitids = filter_cohort(all_4yr_df, unitids)
        cohort_df.to_csv(output_dir / "cohort_scorecard.csv", index=False)
        metadata["cohort_count"] = int(len(cohort_df))
        metadata["missing_cohort_unitids"] = missing_unitids

    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
