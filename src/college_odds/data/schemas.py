"""Pydantic schemas for Common Data Set (CDS) records, school registry, and UC validation data."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TestPolicy = Literal["required", "optional", "blind", "flexible"]
GpaBasis = Literal["unweighted_4.0", "weighted_recalculated", "truncated_4.0", "unknown"]
CycleYear = Literal["2023-24", "2024-25", "2025-26"]
C7Rating = Literal["very_important", "important", "considered", "not_considered", "unknown"]
ResidencyKey = Literal["in_state", "out_of_state", "international"]

_STATE_CODE_RE = re.compile(r"[A-Z]{2}")
_GPA_BAND_SUM_MIN = 0.97
_GPA_BAND_SUM_MAX = 1.03


class CountsPair(BaseModel):
    """Applicant and admit counts for a subgroup (e.g., residency bucket)."""

    applied: int | None = Field(default=None, ge=0)
    admitted: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_admitted_le_applied(self) -> CountsPair:
        if self.applied is not None and self.admitted is not None and self.admitted > self.applied:
            raise ValueError(
                f"admitted ({self.admitted}) cannot exceed applied ({self.applied})"
            )
        return self


class ScoreQuantiles(BaseModel):
    """Reported 25th, 50th, and 75th percentile standardized test scores."""

    p25: float | None = None
    p50: float | None = None
    p75: float | None = None

    @model_validator(mode="after")
    def _validate_ordering(self) -> ScoreQuantiles:
        values = (("p25", self.p25), ("p50", self.p50), ("p75", self.p75))
        for name, val in values:
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")

        pairs = (
            ("p25", self.p25, "p50", self.p50),
            ("p50", self.p50, "p75", self.p75),
            ("p25", self.p25, "p75", self.p75),
        )
        for low_name, low_val, high_name, high_val in pairs:
            if low_val is not None and high_val is not None and low_val > high_val:
                raise ValueError(
                    f"{low_name} ({low_val}) cannot exceed {high_name} ({high_val})"
                )
        return self


class SchoolRegistryEntry(BaseModel):
    """Static institutional metadata entry in the school registry."""

    slug: str
    name: str
    unitid: int
    state: str
    control: Literal["public", "private"]
    archetype: str
    offers_ed: bool
    offers_ea: bool
    is_restrictive_ea: bool = False
    announced_2026_27_test_policy: TestPolicy | None = None

    @field_validator("state")
    @classmethod
    def _validate_state_code(cls, value: str) -> str:
        if _STATE_CODE_RE.fullmatch(value) is None:
            raise ValueError(f"state must be 2 uppercase ASCII letters, got {value!r}")
        return value


class CycleCDSRecord(BaseModel):
    """One institution's Common Data Set admissions record for a single cycle."""

    slug: str
    cycle_year: CycleYear
    published: bool

    applied: int | None = Field(default=None, ge=0)
    admitted: int | None = Field(default=None, ge=0)
    enrolled: int | None = Field(default=None, ge=0)

    ed1_applied: int | None = Field(default=None, ge=0)
    ed1_admitted: int | None = Field(default=None, ge=0)
    ed2_applied: int | None = Field(default=None, ge=0)
    ed2_admitted: int | None = Field(default=None, ge=0)
    ea_applied: int | None = Field(default=None, ge=0)
    ea_admitted: int | None = Field(default=None, ge=0)

    residency_counts: dict[ResidencyKey, CountsPair | None] = Field(default_factory=dict)

    sat_total: ScoreQuantiles = Field(default_factory=ScoreQuantiles)
    act_composite: ScoreQuantiles = Field(default_factory=ScoreQuantiles)
    pct_submitting_sat: float | None = Field(default=None, ge=0.0, le=1.0)
    pct_submitting_act: float | None = Field(default=None, ge=0.0, le=1.0)

    gpa_bands: dict[str, float] | None = None
    pct_reporting_gpa: float | None = Field(default=None, ge=0.0, le=1.0)
    gpa_basis: GpaBasis = "unknown"
    gpa_basis_note: str = ""

    test_policy: TestPolicy
    c7: dict[str, C7Rating] = Field(default_factory=dict)

    source_url: str = ""
    source_type: str = ""
    verified_date: str = ""
    notes: str = ""

    @field_validator("sat_total")
    @classmethod
    def _validate_sat_bounds(cls, value: ScoreQuantiles) -> ScoreQuantiles:
        for name, score in (("p25", value.p25), ("p50", value.p50), ("p75", value.p75)):
            if score is not None and not (400 <= score <= 1600):
                raise ValueError(f"sat_total.{name} must be in [400, 1600], got {score}")
        return value

    @field_validator("act_composite")
    @classmethod
    def _validate_act_bounds(cls, value: ScoreQuantiles) -> ScoreQuantiles:
        for name, score in (("p25", value.p25), ("p50", value.p50), ("p75", value.p75)):
            if score is not None and not (1 <= score <= 36):
                raise ValueError(f"act_composite.{name} must be in [1, 36], got {score}")
        return value

    @field_validator("gpa_bands")
    @classmethod
    def _validate_gpa_bands(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is None:
            return None
        total = 0.0
        for band, share in value.items():
            if not math.isfinite(share) or not (0.0 <= share <= 1.0):
                raise ValueError(f"gpa_bands[{band!r}] must be in [0.0, 1.0], got {share!r}")
            total += share
        if not (_GPA_BAND_SUM_MIN <= total <= _GPA_BAND_SUM_MAX):
            raise ValueError(
                f"gpa_bands shares must sum within [{_GPA_BAND_SUM_MIN}, {_GPA_BAND_SUM_MAX}], "
                f"got {total:.6f}"
            )
        return value

    @model_validator(mode="after")
    def _validate_counts_and_source(self) -> CycleCDSRecord:
        if self.applied is not None and self.admitted is not None and self.admitted > self.applied:
            raise ValueError(
                f"admitted ({self.admitted}) cannot exceed applied ({self.applied})"
            )
        if self.admitted is not None and self.enrolled is not None and self.enrolled > self.admitted:
            raise ValueError(
                f"enrolled ({self.enrolled}) cannot exceed admitted ({self.admitted})"
            )

        for label, app_count, adm_count in (
            ("ed1", self.ed1_applied, self.ed1_admitted),
            ("ed2", self.ed2_applied, self.ed2_admitted),
            ("ea", self.ea_applied, self.ea_admitted),
        ):
            if app_count is not None and adm_count is not None and adm_count > app_count:
                raise ValueError(
                    f"{label}_admitted ({adm_count}) cannot exceed {label}_applied ({app_count})"
                )

        if self.admitted is not None:
            ed_admitted = (self.ed1_admitted or 0) + (self.ed2_admitted or 0)
            ea_admitted = self.ea_admitted or 0
            if ed_admitted > self.admitted:
                raise ValueError(
                    f"ed1_admitted + ed2_admitted ({ed_admitted}) exceeds total admitted ({self.admitted})"
                )
            if ea_admitted > self.admitted:
                raise ValueError(
                    f"ea_admitted ({ea_admitted}) exceeds total admitted ({self.admitted})"
                )
            early_admitted = ed_admitted + ea_admitted
            if early_admitted > self.admitted:
                raise ValueError(
                    f"ed1_admitted + ed2_admitted + ea_admitted ({early_admitted}) exceeds "
                    f"total admitted ({self.admitted})"
                )

        if self.applied is not None:
            ed_applied = (self.ed1_applied or 0) + (self.ed2_applied or 0)
            ea_applied = self.ea_applied or 0
            if ed_applied > self.applied:
                raise ValueError(
                    f"ed1_applied + ed2_applied ({ed_applied}) exceeds total applied ({self.applied})"
                )
            if ea_applied > self.applied:
                raise ValueError(
                    f"ea_applied ({ea_applied}) exceeds total applied ({self.applied})"
                )
            early_applied = ed_applied + ea_applied
            if early_applied > self.applied:
                raise ValueError(
                    f"ed1_applied + ed2_applied + ea_applied ({early_applied}) exceeds "
                    f"total applied ({self.applied})"
                )

        if self.published:
            url = self.source_url.strip()
            if not (url.startswith("http://") or url.startswith("https://")):
                raise ValueError(
                    "published=True requires source_url starting with http:// or https://"
                )
            if not url.split("://", 1)[1]:
                raise ValueError("published=True requires a non-empty host in source_url")

        return self


class SchoolCDSFile(BaseModel):
    """Collection of CDS cycle records for a single institution."""

    slug: str
    cycles: list[CycleCDSRecord]

    @model_validator(mode="after")
    def _validate_cycles(self) -> SchoolCDSFile:
        seen_years: set[CycleYear] = set()
        for cycle in self.cycles:
            if cycle.slug != self.slug:
                raise ValueError(
                    f"cycle slug {cycle.slug!r} does not match file slug {self.slug!r}"
                )
            if cycle.cycle_year in seen_years:
                raise ValueError(f"duplicate cycle_year {cycle.cycle_year!r} for {self.slug!r}")
            seen_years.add(cycle.cycle_year)
        return self


class UCGpaBandRow(BaseModel):
    """UC Information Center validation row disaggregated by residency and GPA band."""

    campus_slug: str
    cycle_year: str
    residency: ResidencyKey | Literal["all"]
    gpa_band_low: float
    gpa_band_high: float
    applicants: int = Field(ge=0)
    admits: int = Field(ge=0)
    gpa_scale: Literal["weighted_capped_uc"]
    source_url: str

    @model_validator(mode="after")
    def _validate_row(self) -> UCGpaBandRow:
        if not math.isfinite(self.gpa_band_low) or not math.isfinite(self.gpa_band_high):
            raise ValueError("gpa_band_low and gpa_band_high must be finite")
        if self.gpa_band_low > self.gpa_band_high:
            raise ValueError(
                f"gpa_band_low ({self.gpa_band_low}) cannot exceed gpa_band_high ({self.gpa_band_high})"
            )
        if self.admits > self.applicants:
            raise ValueError(
                f"admits ({self.admits}) cannot exceed applicants ({self.applicants})"
            )
        url = self.source_url.strip()
        if not (url.startswith("http://") or url.startswith("https://")) or len(url.split("://", 1)[1]) == 0:
            raise ValueError("UCGpaBandRow.source_url must be a valid http:// or https:// URL")
        return self
