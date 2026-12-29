"""Unit tests for College Scorecard bulk ingestion and national context filtering."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from college_odds.data.scorecard import (
    DEFAULT_SCORECARD_ZIP_URL,
    SCORECARD_COLUMNS,
    compute_sha256,
    download_and_extract_scorecard,
    filter_cohort,
    filter_national_context,
    refilter_from_local_all,
)


def _make_raw_row(**overrides) -> dict:
    row = {
        "UNITID": 100001,
        "INSTNM": "Example University",
        "STABBR": "MA",
        "CONTROL": 2,
        "HIGHDEG": 4,
        "PREDDEG": 3,
        "OPENADMP": 2,
        "ADM_RATE": 0.25,
        "SAT_AVG": 1400,
        "SATVR25": 680,
        "SATVR50": 710,
        "SATVR75": 740,
        "SATMT25": 690,
        "SATMT50": 720,
        "SATMT75": 760,
        "ACTCM25": 31,
        "ACTCM50": 33,
        "ACTCM75": 34,
        "UGDS": 5000,
    }
    row.update(overrides)
    return row


def test_filter_national_context_excludes_open_admission_and_2yr():
    rows = [
        _make_raw_row(UNITID=1, INSTNM="Keep Selective 4yr", PREDDEG=3, OPENADMP=2, ADM_RATE=0.18),
        _make_raw_row(UNITID=2, INSTNM="Keep Null OpenAdmp 4yr", PREDDEG=3, OPENADMP="NULL", ADM_RATE=0.45),
        _make_raw_row(UNITID=3, INSTNM="Exclude 2yr", PREDDEG=2, OPENADMP=2, ADM_RATE=0.60),
        _make_raw_row(UNITID=4, INSTNM="Exclude Grad Only", PREDDEG=4, OPENADMP=2, ADM_RATE=0.30),
        _make_raw_row(UNITID=5, INSTNM="Exclude Open Admission", PREDDEG=3, OPENADMP=1, ADM_RATE=0.95),
        _make_raw_row(UNITID=6, INSTNM="Exclude Zero Admit", PREDDEG=3, OPENADMP=2, ADM_RATE=0),
        _make_raw_row(UNITID=7, INSTNM="Exclude Full Admit", PREDDEG=3, OPENADMP=2, ADM_RATE=1),
        _make_raw_row(UNITID=8, INSTNM="Exclude None Admit", PREDDEG=3, OPENADMP=2, ADM_RATE=None),
        _make_raw_row(
            UNITID=9,
            INSTNM="Exclude Suppressed Admit",
            PREDDEG=3,
            OPENADMP=2,
            ADM_RATE="PrivacySuppressed",
        ),
        _make_raw_row(UNITID=10, INSTNM="Exclude NULL Admit", PREDDEG=3, OPENADMP=2, ADM_RATE="NULL"),
    ]
    df = pd.DataFrame(rows)

    filtered = filter_national_context(df)

    assert list(filtered["UNITID"]) == [1, 2]
    assert np.all((filtered["ADM_RATE"] > 0) & (filtered["ADM_RATE"] < 1))
    assert (filtered["PREDDEG"] == 3).all()


def test_filter_national_context_computes_sat_total_percentiles():
    rows = [
        _make_raw_row(
            UNITID=101,
            SATVR25=650,
            SATVR50=700,
            SATVR75=750,
            SATMT25=670,
            SATMT50=720,
            SATMT75=770,
        ),
        _make_raw_row(
            UNITID=102,
            SATVR25="PrivacySuppressed",
            SATVR50=680,
            SATVR75="NULL",
            SATMT25=660,
            SATMT50="NULL",
            SATMT75=740,
        ),
    ]
    df = pd.DataFrame(rows)

    filtered = filter_national_context(df)

    first = filtered.loc[filtered["UNITID"] == 101].iloc[0]
    assert first["sat_total_25"] == pytest.approx(1320.0)
    assert first["sat_total_50"] == pytest.approx(1420.0)
    assert first["sat_total_75"] == pytest.approx(1520.0)

    second = filtered.loc[filtered["UNITID"] == 102].iloc[0]
    assert pd.isna(second["SATVR25"])
    assert pd.isna(second["SATMT50"])
    assert pd.isna(second["SATVR75"])
    assert pd.isna(second["sat_total_25"])
    assert pd.isna(second["sat_total_50"])
    assert pd.isna(second["sat_total_75"])


def test_filter_cohort_returns_missing_unitids():
    df = pd.DataFrame(
        [
            _make_raw_row(UNITID=166683, INSTNM="MIT"),
            _make_raw_row(UNITID=110635, INSTNM="UC Berkeley"),
        ]
    )

    with pytest.warns(UserWarning, match="missing"):
        matched, missing = filter_cohort(df, [166683, 999999, 110635, 888888])

    assert list(matched["UNITID"]) == [166683, 110635]
    assert missing == [999999, 888888]


def test_sha256_metadata_roundtrip(tmp_path: Path):
    assert DEFAULT_SCORECARD_ZIP_URL.startswith("https://")
    assert "UNITID" in SCORECARD_COLUMNS
    assert "ADM_RATE" in SCORECARD_COLUMNS

    csv_rows = [
        _make_raw_row(UNITID=166683, INSTNM="MIT", PREDDEG=3, OPENADMP=2, ADM_RATE=0.045),
        _make_raw_row(UNITID=110635, INSTNM="UC Berkeley", PREDDEG=3, OPENADMP=2, ADM_RATE=0.114),
        _make_raw_row(UNITID=200001, INSTNM="Open 4yr", PREDDEG=3, OPENADMP=1, ADM_RATE=0.90),
        _make_raw_row(
            UNITID=200002,
            INSTNM="Suppressed 4yr",
            PREDDEG=3,
            OPENADMP=2,
            ADM_RATE="PrivacySuppressed",
        ),
        _make_raw_row(UNITID=300001, INSTNM="Community College", PREDDEG=2, OPENADMP=1, ADM_RATE=1.0),
    ]
    raw_csv_df = pd.DataFrame(csv_rows)
    raw_csv_df["EXTRA_UNUSED_COL"] = "ignore_me"

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Most-Recent-Cohorts-Institution.csv", raw_csv_df.to_csv(index=False))
    zip_bytes = zip_buffer.getvalue()
    expected_sha256 = hashlib.sha256(zip_bytes).hexdigest()

    ref_zip = tmp_path / "ref.zip"
    ref_zip.write_bytes(zip_bytes)
    assert compute_sha256(ref_zip) == expected_sha256

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.iter_content.return_value = [zip_bytes[:128], zip_bytes[128:]]
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_response
    mock_cm.__exit__.return_value = False

    out_dir = tmp_path / "scorecard_out"
    registry_csv = tmp_path / "schools_registry.csv"
    pd.DataFrame([{"slug": "mit", "unitid": 166683}, {"slug": "missing", "unitid": 999999}]).to_csv(
        registry_csv, index=False
    )

    with (
        patch("college_odds.data.scorecard.requests.get", return_value=mock_cm) as mock_get,
        pytest.warns(UserWarning, match="missing"),
    ):
        meta = download_and_extract_scorecard(
            output_dir=out_dir,
            zip_url="https://example.invalid/Most-Recent-Cohorts-Institution.zip",
            registry_path=registry_csv,
        )

    mock_get.assert_called_once()
    assert meta["source_url"] == "https://example.invalid/Most-Recent-Cohorts-Institution.zip"
    assert meta["sha256"] == expected_sha256
    assert meta["row_count"] == 5
    assert meta["all_4yr_count"] == 4
    assert meta["national_context_count"] == 2
    assert "downloaded_at" in meta

    # Verify temporary zip was deleted
    assert list(out_dir.glob("*.zip")) == []

    # Verify output CSVs and metadata.json
    metadata_on_disk = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata_on_disk["sha256"] == expected_sha256
    assert metadata_on_disk["national_context_count"] == 2

    all_4yr = pd.read_csv(out_dir / "all_4yr_scorecard.csv")
    assert len(all_4yr) == 4
    assert "EXTRA_UNUSED_COL" not in all_4yr.columns

    nat_ctx = pd.read_csv(out_dir / "national_context.csv")
    assert list(nat_ctx["UNITID"]) == [166683, 110635]
    assert "sat_total_50" in nat_ctx.columns

    cohort = pd.read_csv(out_dir / "cohort_scorecard.csv")
    assert list(cohort["UNITID"]) == [166683]

    # Verify offline refilter works without any network call
    (out_dir / "national_context.csv").unlink()
    with (
        patch("college_odds.data.scorecard.requests.get", side_effect=AssertionError("no network")),
        pytest.warns(UserWarning, match="missing"),
    ):
        refilter_meta = refilter_from_local_all(output_dir=out_dir, registry_path=registry_csv)
    assert refilter_meta["national_context_count"] == 2
    assert (out_dir / "national_context.csv").exists()


def test_missing_optional_column_warns_without_crashing(tmp_path: Path):
    row = _make_raw_row(UNITID=166683, INSTNM="MIT", PREDDEG=3, OPENADMP=2, ADM_RATE=0.045)
    row.pop("UGDS")
    raw_csv_df = pd.DataFrame([row])

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Most-Recent-Cohorts-Institution.csv", raw_csv_df.to_csv(index=False))
    zip_bytes = zip_buffer.getvalue()

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.iter_content.return_value = [zip_bytes]
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_response
    mock_cm.__exit__.return_value = False

    out_dir = tmp_path / "scorecard_missing_col"
    with (
        patch("college_odds.data.scorecard.requests.get", return_value=mock_cm),
        pytest.warns(UserWarning, match="UGDS"),
    ):
        meta = download_and_extract_scorecard(
            output_dir=out_dir,
            zip_url="https://example.invalid/Most-Recent-Cohorts-Institution.zip",
        )

    assert meta["missing_columns"] == ["UGDS"]
    assert meta["national_context_count"] == 1
    assert list(out_dir.glob("*.zip")) == []
