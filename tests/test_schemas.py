"""Unit tests for Pydantic schemas validating CDS and UC admissions records."""

import pytest
from pydantic import ValidationError

from college_odds.data.schemas import (
    C7Rating,
    CountsPair,
    CycleCDSRecord,
    CycleYear,
    GpaBasis,
    ResidencyKey,
    SchoolCDSFile,
    SchoolRegistryEntry,
    ScoreQuantiles,
    TestPolicy,
    UCGpaBandRow,
)


def _valid_cycle_kwargs(**overrides):
    data = {
        "slug": "example-university",
        "cycle_year": "2024-25",
        "published": True,
        "applied": 50000,
        "admitted": 2500,
        "enrolled": 1700,
        "ed1_applied": 6000,
        "ed1_admitted": 900,
        "ed2_applied": 2000,
        "ed2_admitted": 200,
        "ea_applied": 4000,
        "ea_admitted": 300,
        "residency_counts": {
            "in_state": {"applied": 10000, "admitted": 600},
            "out_of_state": {"applied": 30000, "admitted": 1500},
            "international": {"applied": 10000, "admitted": 400},
        },
        "sat_total": {"p25": 1460, "p50": 1510, "p75": 1560},
        "act_composite": {"p25": 33, "p50": 34, "p75": 35},
        "pct_submitting_sat": 0.58,
        "pct_submitting_act": 0.24,
        "gpa_bands": {
            "4.0": 0.72,
            "3.75-3.99": 0.20,
            "3.50-3.74": 0.06,
            "below_3.50": 0.02,
        },
        "pct_reporting_gpa": 0.91,
        "gpa_basis": "unweighted_4.0",
        "gpa_basis_note": "CDS C11 self-reported unweighted scale",
        "test_policy": "optional",
        "c7": {"rigor": "very_important", "test_scores": "considered"},
        "source_url": "https://example.edu/cds/2024-2025.pdf",
        "source_type": "official_cds_pdf",
        "verified_date": "2026-12-28",
        "notes": "Synthetic fixture for unit tests.",
    }
    data.update(overrides)
    return data


def test_valid_cycle_cds_record_passes():
    record = CycleCDSRecord(**_valid_cycle_kwargs())
    assert record.slug == "example-university"
    assert record.admitted == 2500
    assert record.sat_total.p50 == 1510
    assert record.residency_counts["in_state"] == CountsPair(applied=10000, admitted=600)

    entry = SchoolRegistryEntry(
        slug="example-university",
        name="Example University",
        unitid=123456,
        state="MA",
        control="private",
        archetype="highly_selective_private",
        offers_ed=True,
        offers_ea=False,
        is_restrictive_ea=False,
        announced_2026_27_test_policy="required",
    )
    assert entry.state == "MA"
    with pytest.raises(ValidationError):
        SchoolRegistryEntry(
            slug="example-university",
            name="Example University",
            unitid=123456,
            state="ma",
            control="private",
            archetype="highly_selective_private",
            offers_ed=True,
            offers_ea=False,
        )


def test_rejects_inverted_sat_quartiles():
    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(sat_total={"p25": 1500, "p50": 1450, "p75": 1550})
        )

    with pytest.raises(ValidationError):
        ScoreQuantiles(p25=1520, p50=None, p75=1490)

    with pytest.raises(ValidationError):
        ScoreQuantiles(p25=1400, p50=1560, p75=1550)

    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(sat_total={"p25": 350, "p50": 1400, "p75": 1500})
        )

    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(act_composite={"p25": 30, "p50": 34, "p75": 37})
        )


def test_rejects_ed_admits_exceeding_total_admits():
    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(
                admitted=1000,
                enrolled=800,
                ed1_admitted=900,
                ed2_admitted=200,
                ea_admitted=0,
            )
        )

    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(
                admitted=1000,
                enrolled=800,
                ed1_admitted=400,
                ed2_admitted=300,
                ea_admitted=400,
            )
        )

    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(
                applied=10000,
                ed1_applied=6000,
                ed2_applied=3000,
                ea_applied=2000,
            )
        )

    with pytest.raises(ValidationError):
        CycleCDSRecord(**_valid_cycle_kwargs(ed1_applied=500, ed1_admitted=600))

    with pytest.raises(ValidationError):
        CycleCDSRecord(**_valid_cycle_kwargs(admitted=2000, enrolled=2500))


def test_rejects_gpa_bands_not_summing_near_one():
    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(gpa_bands={"4.0": 0.50, "3.75-3.99": 0.20})
        )

    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(gpa_bands={"4.0": 0.60, "3.75-3.99": 0.44})
        )

    with pytest.raises(ValidationError):
        CycleCDSRecord(
            **_valid_cycle_kwargs(gpa_bands={"4.0": 1.05, "below": -0.05})
        )

    record = CycleCDSRecord(
        **_valid_cycle_kwargs(
            gpa_bands={"4.0": 0.700, "3.75-3.99": 0.200, "below_3.75": 0.099}
        )
    )
    assert record.gpa_bands is not None
    assert sum(record.gpa_bands.values()) == pytest.approx(0.999)


def test_allows_unpublished_cycle_with_na_fields():
    record = CycleCDSRecord(
        slug="example-university",
        cycle_year="2025-26",
        published=False,
        test_policy="optional",
        gpa_basis="unknown",
    )
    assert record.published is False
    assert record.applied is None
    assert record.admitted is None
    assert record.sat_total.p50 is None
    assert record.gpa_bands is None
    assert record.source_url == ""


def test_rejects_published_cycle_missing_source_url():
    with pytest.raises(ValidationError):
        CycleCDSRecord(**_valid_cycle_kwargs(source_url=""))

    with pytest.raises(ValidationError):
        CycleCDSRecord(**_valid_cycle_kwargs(source_url="   "))

    with pytest.raises(ValidationError):
        CycleCDSRecord(**_valid_cycle_kwargs(source_url="ftp://example.edu/cds.pdf"))


def test_rejects_non_uc_scale_in_uc_validation_row():
    row = UCGpaBandRow(
        campus_slug="uc-berkeley",
        cycle_year="2024-25",
        residency="in_state",
        gpa_band_low=3.70,
        gpa_band_high=3.99,
        applicants=1000,
        admits=150,
        gpa_scale="weighted_capped_uc",
        source_url="https://www.universityofcalifornia.edu/about-us/information-center",
    )
    assert row.admits == 150

    with pytest.raises(ValidationError):
        UCGpaBandRow(
            campus_slug="uc-berkeley",
            cycle_year="2024-25",
            residency="in_state",
            gpa_band_low=3.70,
            gpa_band_high=3.99,
            applicants=1000,
            admits=150,
            gpa_scale="unweighted_4.0",
            source_url="https://www.universityofcalifornia.edu/about-us/information-center",
        )

    with pytest.raises(ValidationError):
        UCGpaBandRow(
            campus_slug="uc-berkeley",
            cycle_year="2024-25",
            residency="in_state",
            gpa_band_low=4.0,
            gpa_band_high=3.7,
            applicants=1000,
            admits=150,
            gpa_scale="weighted_capped_uc",
            source_url="https://www.universityofcalifornia.edu/about-us/information-center",
        )

    with pytest.raises(ValidationError):
        UCGpaBandRow(
            campus_slug="uc-berkeley",
            cycle_year="2024-25",
            residency="in_state",
            gpa_band_low=3.7,
            gpa_band_high=3.99,
            applicants=100,
            admits=150,
            gpa_scale="weighted_capped_uc",
            source_url="https://www.universityofcalifornia.edu/about-us/information-center",
        )

    with pytest.raises(ValidationError):
        UCGpaBandRow(
            campus_slug="uc-berkeley",
            cycle_year="2024-25",
            residency="in_state",
            gpa_band_low=3.7,
            gpa_band_high=3.99,
            applicants=-5,
            admits=0,
            gpa_scale="weighted_capped_uc",
            source_url="https://www.universityofcalifornia.edu/about-us/information-center",
        )


def test_rejects_pct_submitting_out_of_bounds():
    for field in ("pct_submitting_sat", "pct_submitting_act", "pct_reporting_gpa"):
        with pytest.raises(ValidationError):
            CycleCDSRecord(**_valid_cycle_kwargs(**{field: 1.01}))
        with pytest.raises(ValidationError):
            CycleCDSRecord(**_valid_cycle_kwargs(**{field: -0.01}))


def test_school_cds_file_rejects_duplicate_cycle_or_mismatched_slug():
    c1 = CycleCDSRecord(**_valid_cycle_kwargs(cycle_year="2023-24"))
    c2 = CycleCDSRecord(**_valid_cycle_kwargs(cycle_year="2024-25"))
    school_file = SchoolCDSFile(slug="example-university", cycles=[c1, c2])
    assert len(school_file.cycles) == 2

    dup_c2 = CycleCDSRecord(**_valid_cycle_kwargs(cycle_year="2023-24"))
    with pytest.raises(ValidationError):
        SchoolCDSFile(slug="example-university", cycles=[c1, dup_c2])

    wrong_slug = CycleCDSRecord(
        **_valid_cycle_kwargs(slug="other-university", cycle_year="2024-25")
    )
    with pytest.raises(ValidationError):
        SchoolCDSFile(slug="example-university", cycles=[c1, wrong_slug])


def test_counts_pair_rejects_admitted_gt_applied():
    assert CountsPair(applied=100, admitted=25).admitted == 25
    assert CountsPair(applied=None, admitted=25).applied is None
    assert CountsPair(applied=100, admitted=None).admitted is None

    with pytest.raises(ValidationError):
        CountsPair(applied=100, admitted=101)

    with pytest.raises(ValidationError):
        CountsPair(applied=-1, admitted=0)

    with pytest.raises(ValidationError):
        CountsPair(applied=10, admitted=-1)


def test_uc_validation_row_rejects_invalid_source_url():
    for bad_url in ("", "ftp://example.edu/uc.csv", "https://", "relative/path.csv"):
        with pytest.raises(ValidationError):
            UCGpaBandRow(
                campus_slug="ucla",
                cycle_year="2025-26",
                residency="all",
                gpa_band_low=4.0,
                gpa_band_high=4.4,
                applicants=100,
                admits=20,
                gpa_scale="weighted_capped_uc",
                source_url=bad_url,
            )
