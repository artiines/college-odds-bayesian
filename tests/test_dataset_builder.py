"""Unit and provenance tests for CDS/UC loaders and dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from college_odds.data.cds_loader import (
    get_ea_reporting_status,
    load_registry,
    load_school_cds,
    resolve_latest_published_cycle,
)
from college_odds.data.dataset_builder import build_processed_dataset
from college_odds.data.schemas import CycleCDSRecord, SchoolCDSFile, SchoolRegistryEntry
from college_odds.data.uc_loader import load_uc_validation

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_entry(**overrides) -> SchoolRegistryEntry:
    data = {
        "slug": "example-u",
        "name": "Example University",
        "unitid": 100001,
        "state": "VA",
        "control": "public",
        "archetype": "public_flagship",
        "offers_ed": True,
        "offers_ea": True,
        "is_restrictive_ea": False,
        "announced_2026_27_test_policy": "optional",
    }
    data.update(overrides)
    return SchoolRegistryEntry(**data)


def _make_cycle(slug: str = "example-u", cycle_year: str = "2024-25", **overrides) -> dict:
    data = {
        "slug": slug,
        "cycle_year": cycle_year,
        "published": True,
        "applied": 20000,
        "admitted": 4000,
        "enrolled": 2000,
        "ed1_applied": 2000,
        "ed1_admitted": 500,
        "ed2_applied": 500,
        "ed2_admitted": 100,
        "ea_applied": None,
        "ea_admitted": None,
        "residency_counts": {
            "in_state": {"applied": 8000, "admitted": 2200},
            "out_of_state": {"applied": 10000, "admitted": 1500},
            "international": {"applied": 2000, "admitted": 300},
        },
        "sat_total": {"p25": 1350, "p50": 1430, "p75": 1500},
        "act_composite": {"p25": 31, "p50": 33, "p75": 34},
        "pct_submitting_sat": 0.55,
        "pct_submitting_act": 0.20,
        "gpa_bands": {
            "4.0": 0.50,
            "3.75-3.99": 0.30,
            "3.50-3.74": 0.15,
            "below_3.50": 0.05,
        },
        "pct_reporting_gpa": 0.90,
        "gpa_basis": "unweighted_4.0",
        "gpa_basis_note": "CDS C11 unweighted 4.0 scale.",
        "test_policy": "optional",
        "c7": {"rigor": "very_important", "gpa": "very_important", "test_scores": "considered"},
        "source_url": "https://example.edu/cds/2024-25.pdf",
        "source_type": "official_cds_pdf",
        "verified_date": "2026-12-28",
        "notes": "",
    }
    data.update(overrides)
    return data


def test_resolve_latest_published_cycle_skips_unpublished_2025_26():
    sf = SchoolCDSFile(
        slug="example-u",
        cycles=[
            CycleCDSRecord(**_make_cycle(cycle_year="2023-24", published=True)),
            CycleCDSRecord(**_make_cycle(cycle_year="2024-25", published=True)),
            CycleCDSRecord(
                slug="example-u",
                cycle_year="2025-26",
                published=False,
                test_policy="optional",
                gpa_basis="unknown",
            ),
        ],
    )
    latest = resolve_latest_published_cycle(sf)
    assert latest is not None
    assert latest.cycle_year == "2024-25"

    all_unpub = SchoolCDSFile(
        slug="example-u",
        cycles=[
            CycleCDSRecord(
                slug="example-u",
                cycle_year="2023-24",
                published=False,
                test_policy="optional",
                gpa_basis="unknown",
            ),
        ],
    )
    assert resolve_latest_published_cycle(all_unpub) is None


def test_unknown_gpa_basis_flags_c11_masked_without_crashing(tmp_path: Path):
    scorecard_dir = tmp_path / "scorecard"
    cds_dir = tmp_path / "cds"
    schools_dir = cds_dir / "schools"
    out_dir = tmp_path / "processed"
    scorecard_dir.mkdir(parents=True)
    schools_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "slug": "mystery-u",
                "name": "Mystery University",
                "unitid": 100002,
                "state": "MA",
                "control": "private",
                "archetype": "test_required_private",
                "offers_ed": False,
                "offers_ea": True,
                "is_restrictive_ea": False,
                "announced_2026_27_test_policy": "required",
            }
        ]
    ).to_csv(cds_dir / "schools_registry.csv", index=False)

    yaml_payload = {
        "slug": "mystery-u",
        "cycles": [
            _make_cycle(
                slug="mystery-u",
                cycle_year="2024-25",
                ed1_applied=None,
                ed1_admitted=None,
                ed2_applied=None,
                ed2_admitted=None,
                residency_counts={},
                gpa_bands=None,
                pct_reporting_gpa=None,
                gpa_basis="unknown",
                gpa_basis_note="School omits C11 and C12.",
                test_policy="required",
            )
        ],
    }
    (schools_dir / "mystery-u.yaml").write_text(yaml.safe_dump(yaml_payload), encoding="utf-8")

    pd.DataFrame(
        [
            {
                "UNITID": 100002,
                "INSTNM": "Mystery University",
                "STABBR": "MA",
                "CONTROL": 2,
                "HIGHDEG": 4,
                "PREDDEG": 3,
                "OPENADMP": 2,
                "ADM_RATE": 0.20,
                "SATVR25": 680.0,
                "SATVR50": 720.0,
                "SATVR75": 750.0,
                "SATMT25": 690.0,
                "SATMT50": 730.0,
                "SATMT75": 760.0,
                "sat_total_25": 1370.0,
                "sat_total_50": 1450.0,
                "sat_total_75": 1510.0,
            }
        ]
    ).to_csv(scorecard_dir / "national_context.csv", index=False)
    pd.DataFrame(
        [
            {
                "UNITID": 100002,
                "INSTNM": "Mystery University",
                "STABBR": "MA",
                "CONTROL": 2,
                "ADM_RATE": 0.20,
                "SATVR25": 680.0,
                "SATVR50": 720.0,
                "SATVR75": 750.0,
                "SATMT25": 690.0,
                "SATMT50": 730.0,
                "SATMT75": 760.0,
            }
        ]
    ).to_csv(scorecard_dir / "cohort_scorecard.csv", index=False)

    uc_path = tmp_path / "uc_gpa_residency.csv"
    pd.DataFrame(
        [
            {
                "campus_slug": "uc-berkeley",
                "cycle_year": "2024-25",
                "residency": "in_state",
                "gpa_band_low": 4.00,
                "gpa_band_high": 4.30,
                "applicants": 1000,
                "admits": 170,
                "gpa_scale": "weighted_capped_uc",
                "source_url": "https://www.universityofcalifornia.edu/about-us/information-center",
            }
        ]
    ).to_csv(uc_path, index=False)

    audit = build_processed_dataset(scorecard_dir, cds_dir, uc_path, out_dir)
    cycles_df = pd.read_parquet(out_dir / "school_cycles.parquet")
    assert len(cycles_df) == 1
    assert bool(cycles_df.loc[0, "c11_masked"]) is True
    assert cycles_df.loc[0, "gpa_basis"] == "unknown"
    assert audit["gpa_basis_counts"]["unknown"] == 1


def test_unreported_ea_marks_pooled_status_not_rd_fallback():
    entry_ea = _make_entry(offers_ea=True)
    rec_unreported = CycleCDSRecord(**_make_cycle(ea_applied=None, ea_admitted=None))
    assert get_ea_reporting_status(entry_ea, rec_unreported) == "pooled_unreported"

    rec_reported = CycleCDSRecord(**_make_cycle(ea_applied=5000, ea_admitted=1000))
    assert get_ea_reporting_status(entry_ea, rec_reported) == "reported"

    entry_no_ea = _make_entry(offers_ea=False)
    assert get_ea_reporting_status(entry_no_ea, rec_unreported) == "not_offered"


def test_residency_metadata_distinguishes_public_vs_private(tmp_path: Path):
    scorecard_dir = tmp_path / "scorecard"
    cds_dir = tmp_path / "cds"
    schools_dir = cds_dir / "schools"
    out_dir = tmp_path / "processed"
    scorecard_dir.mkdir(parents=True)
    schools_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "slug": "pub-flagship",
                "name": "Public Flagship",
                "unitid": 100010,
                "state": "GA",
                "control": "public",
                "archetype": "public_flagship",
                "offers_ed": False,
                "offers_ea": True,
                "is_restrictive_ea": False,
                "announced_2026_27_test_policy": "required",
            },
            {
                "slug": "priv-ivy",
                "name": "Private Ivy",
                "unitid": 100020,
                "state": "NY",
                "control": "private",
                "archetype": "test_optional_ed_private",
                "offers_ed": True,
                "offers_ea": False,
                "is_restrictive_ea": False,
                "announced_2026_27_test_policy": "optional",
            },
        ]
    ).to_csv(cds_dir / "schools_registry.csv", index=False)

    for slug in ("pub-flagship", "priv-ivy"):
        (schools_dir / f"{slug}.yaml").write_text(
            yaml.safe_dump({"slug": slug, "cycles": [_make_cycle(slug=slug)]}),
            encoding="utf-8",
        )

    sc_rows = [
        {"UNITID": 100010, "INSTNM": "Public Flagship", "STABBR": "GA", "CONTROL": 1, "ADM_RATE": 0.20, "SATVR25": 650.0, "SATVR50": 700.0, "SATVR75": 740.0, "SATMT25": 670.0, "SATMT50": 720.0, "SATMT75": 760.0, "sat_total_25": 1320.0, "sat_total_50": 1420.0, "sat_total_75": 1500.0},
        {"UNITID": 100020, "INSTNM": "Private Ivy", "STABBR": "NY", "CONTROL": 2, "ADM_RATE": 0.05, "SATVR25": 740.0, "SATVR50": 760.0, "SATVR75": 780.0, "SATMT25": 760.0, "SATMT50": 780.0, "SATMT75": 800.0, "sat_total_25": 1500.0, "sat_total_50": 1540.0, "sat_total_75": 1580.0},
    ]
    pd.DataFrame(sc_rows).to_csv(scorecard_dir / "national_context.csv", index=False)
    pd.DataFrame(sc_rows).to_csv(scorecard_dir / "cohort_scorecard.csv", index=False)

    uc_path = tmp_path / "uc_gpa_residency.csv"
    pd.DataFrame(
        [
            {
                "campus_slug": "uc-berkeley",
                "cycle_year": "2024-25",
                "residency": "in_state",
                "gpa_band_low": 4.00,
                "gpa_band_high": 4.30,
                "applicants": 100,
                "admits": 20,
                "gpa_scale": "weighted_capped_uc",
                "source_url": "https://www.universityofcalifornia.edu/about-us/information-center",
            }
        ]
    ).to_csv(uc_path, index=False)

    build_processed_dataset(scorecard_dir, cds_dir, uc_path, out_dir)
    df = pd.read_parquet(out_dir / "school_cycles.parquet").set_index("slug")
    assert bool(df.loc["pub-flagship", "residency_applies"]) is True
    assert df.loc["pub-flagship", "control"] == "public"
    assert bool(df.loc["priv-ivy", "residency_applies"]) is False
    assert df.loc["priv-ivy", "control"] == "private"


def test_build_dataset_produces_audit_report_with_missingness(tmp_path: Path):
    scorecard_dir = tmp_path / "scorecard"
    cds_dir = tmp_path / "cds"
    schools_dir = cds_dir / "schools"
    out_dir = tmp_path / "processed"
    scorecard_dir.mkdir(parents=True)
    schools_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "slug": "shift-u",
                "name": "Shift University",
                "unitid": 100030,
                "state": "NH",
                "control": "private",
                "archetype": "test_required_private",
                "offers_ed": True,
                "offers_ea": False,
                "is_restrictive_ea": False,
                "announced_2026_27_test_policy": "required",
            }
        ]
    ).to_csv(cds_dir / "schools_registry.csv", index=False)

    (schools_dir / "shift-u.yaml").write_text(
        yaml.safe_dump(
            {
                "slug": "shift-u",
                "cycles": [
                    _make_cycle(slug="shift-u", cycle_year="2023-24", test_policy="optional", ea_applied=None, ea_admitted=None),
                    _make_cycle(slug="shift-u", cycle_year="2024-25", test_policy="required", ed1_applied=3000, ed1_admitted=600, ed2_applied=None, ed2_admitted=None, gpa_bands=None, gpa_basis="unknown"),
                    {
                        "slug": "shift-u",
                        "cycle_year": "2025-26",
                        "published": False,
                        "test_policy": "required",
                        "gpa_basis": "unknown",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    sc_rows = [
        {"UNITID": 100030, "INSTNM": "Shift University", "STABBR": "NH", "CONTROL": 2, "ADM_RATE": 0.20, "SATVR25": 700.0, "SATVR50": 730.0, "SATVR75": 760.0, "SATMT25": 710.0, "SATMT50": 740.0, "SATMT75": 770.0, "sat_total_25": 1410.0, "sat_total_50": 1470.0, "sat_total_75": 1530.0},
    ]
    pd.DataFrame(sc_rows).to_csv(scorecard_dir / "national_context.csv", index=False)
    pd.DataFrame(sc_rows).to_csv(scorecard_dir / "cohort_scorecard.csv", index=False)

    uc_path = tmp_path / "uc_gpa_residency.csv"
    pd.DataFrame(
        [
            {
                "campus_slug": "uc-berkeley",
                "cycle_year": "2024-25",
                "residency": "in_state",
                "gpa_band_low": 4.00,
                "gpa_band_high": 4.30,
                "applicants": 100,
                "admits": 20,
                "gpa_scale": "weighted_capped_uc",
                "source_url": "https://www.universityofcalifornia.edu/about-us/information-center",
            }
        ]
    ).to_csv(uc_path, index=False)

    audit = build_processed_dataset(scorecard_dir, cds_dir, uc_path, out_dir)

    assert (out_dir / "school_cycles.parquet").exists()
    assert (out_dir / "national_context.parquet").exists()
    assert (out_dir / "uc_validation.parquet").exists()
    assert (out_dir / "schools_registry.csv").exists()
    assert (out_dir / "data_audit.json").exists()

    audit_disk = json.loads((out_dir / "data_audit.json").read_text(encoding="utf-8"))
    assert audit_disk["latest_published_cycle"]["shift-u"] == "2024-25"
    assert "missingness_matrix" in audit_disk
    assert "gpa_basis_counts" in audit_disk
    assert "ea_reporting_status" in audit_disk
    assert "scorecard_cds_lag_notes" in audit_disk
    assert audit_disk["policy_shifts"]["shift-u"]["changed"] is True

    df = pd.read_parquet(out_dir / "school_cycles.parquet")
    row_2425 = df[df["cycle_year"] == "2024-25"].iloc[0]
    assert row_2425["ed_applied"] == 3000
    assert row_2425["ed_admitted"] == 600
    row_2324 = df[df["cycle_year"] == "2023-24"].iloc[0]
    assert row_2324["ed_applied"] == 2500
    assert row_2324["ed_admitted"] == 600
    assert "c7_rigor" in df.columns
    assert "residency_in_state_applied" in df.columns
    assert "scorecard_adm_rate" in df.columns
    assert "scorecard_sat_50" in df.columns
    assert "scorecard_cds_lag_note" in df.columns
    assert audit["latest_published_cycle"]["shift-u"] == "2024-25"


def test_real_15_school_pilot_passes_pydantic_and_provenance():
    cds_dir = REPO_ROOT / "data" / "raw" / "cds"
    registry = load_registry(cds_dir / "schools_registry.csv")
    assert len(registry) == 15

    school_files = load_school_cds(cds_dir, registry)
    assert len(school_files) == 15

    published_count = 0
    for sf in school_files:
        assert len(sf.cycles) == 3
        for rec in sf.cycles:
            if rec.published:
                published_count += 1
                assert rec.source_url.startswith(("http://", "https://"))
                assert rec.verified_date == "2026-12-28"
    assert published_count > 0

    uc_rows = load_uc_validation(REPO_ROOT / "data" / "raw" / "uc_validation" / "uc_gpa_residency.csv")
    assert len(uc_rows) > 0
    assert all(r.gpa_scale == "weighted_capped_uc" for r in uc_rows)
    assert all(r.source_url.startswith(("http://", "https://")) for r in uc_rows)
