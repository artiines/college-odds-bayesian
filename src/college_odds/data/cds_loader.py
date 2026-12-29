"""Loaders and cycle helpers for the school registry and per-school CDS YAML records."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import yaml

from college_odds.data.schemas import (
    CycleCDSRecord,
    SchoolCDSFile,
    SchoolRegistryEntry,
)

CYCLE_ORDER: dict[str, int] = {
    "2023-24": 1,
    "2024-25": 2,
    "2025-26": 3,
}

EaReportingStatus = Literal["reported", "pooled_unreported", "not_offered"]


def _parse_bool(val: object, field_name: str, slug: str) -> bool:
    if isinstance(val, bool):
        return val
    text = str(val).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean {val!r} for {field_name!r} in registry row {slug!r}")


def load_registry(path: Path) -> list[SchoolRegistryEntry]:
    """Load and validate ``schools_registry.csv`` via Pydantic."""
    df = pd.read_csv(path, dtype={"state": str, "announced_2026_27_test_policy": str})
    entries: list[SchoolRegistryEntry] = []
    seen_slugs: set[str] = set()
    seen_unitids: set[int] = set()

    for raw in df.to_dict(orient="records"):
        slug = str(raw["slug"]).strip()
        unitid = int(raw["unitid"])
        if slug in seen_slugs:
            raise ValueError(f"Duplicate slug {slug!r} in registry {path}")
        if unitid in seen_unitids:
            raise ValueError(f"Duplicate unitid {unitid} in registry {path}")
        seen_slugs.add(slug)
        seen_unitids.add(unitid)

        raw_policy = raw.get("announced_2026_27_test_policy")
        policy_2627 = None if pd.isna(raw_policy) or not str(raw_policy).strip() else str(raw_policy).strip()

        raw_rea = raw.get("is_restrictive_ea", False)
        is_rea = False if pd.isna(raw_rea) else _parse_bool(raw_rea, "is_restrictive_ea", slug)

        entries.append(
            SchoolRegistryEntry(
                slug=slug,
                name=str(raw["name"]).strip(),
                unitid=unitid,
                state=str(raw["state"]).strip(),
                control=str(raw["control"]).strip(),
                archetype=str(raw["archetype"]).strip(),
                offers_ed=_parse_bool(raw["offers_ed"], "offers_ed", slug),
                offers_ea=_parse_bool(raw["offers_ea"], "offers_ea", slug),
                is_restrictive_ea=is_rea,
                announced_2026_27_test_policy=policy_2627,
            )
        )

    return entries


def load_school_cds(cds_dir: Path, registry: list[SchoolRegistryEntry]) -> list[SchoolCDSFile]:
    """Load and validate every per-school CDS YAML file against the registry.

    Ensures every registry slug has a matching ``schools/<slug>.yaml`` file and
    rejects orphan YAML files not present in the registry.
    """
    schools_dir = Path(cds_dir) / "schools"
    if not schools_dir.is_dir():
        raise FileNotFoundError(f"Missing CDS schools directory: {schools_dir}")

    expected_slugs = [entry.slug for entry in registry]
    expected_set = set(expected_slugs)

    yaml_files = sorted(schools_dir.glob("*.yaml")) + sorted(schools_dir.glob("*.yml"))
    found_map: dict[str, Path] = {}
    for yf in yaml_files:
        if yf.stem in found_map:
            raise ValueError(f"Duplicate YAML files found for slug {yf.stem!r}")
        found_map[yf.stem] = yf

    missing = [slug for slug in expected_slugs if slug not in found_map]
    if missing:
        raise FileNotFoundError(f"Missing CDS YAML file(s) for registry slug(s): {missing}")

    orphans = sorted(slug for slug in found_map if slug not in expected_set)
    if orphans:
        raise ValueError(f"Orphan CDS YAML file(s) not in registry: {orphans}")

    school_files: list[SchoolCDSFile] = []
    for slug in expected_slugs:
        path = found_map[slug]
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"CDS YAML {path} must deserialize to a mapping")
        school_file = SchoolCDSFile.model_validate(payload)
        if school_file.slug != slug:
            raise ValueError(
                f"CDS YAML {path} declares slug {school_file.slug!r}, expected {slug!r}"
            )
        school_files.append(school_file)

    return school_files


def resolve_latest_published_cycle(school_file: SchoolCDSFile) -> CycleCDSRecord | None:
    """Return the latest chronologically published cycle (2025-26 > 2024-25 > 2023-24)."""
    published = [cycle for cycle in school_file.cycles if cycle.published]
    if not published:
        return None
    return max(published, key=lambda c: CYCLE_ORDER[c.cycle_year])


def get_ea_reporting_status(
    entry: SchoolRegistryEntry,
    record: CycleCDSRecord,
) -> EaReportingStatus:
    """Classify whether EA counts are reported, pooled/unreported, or not offered."""
    if not entry.offers_ea:
        return "not_offered"
    if record.ea_applied is not None and record.ea_admitted is not None:
        return "reported"
    return "pooled_unreported"
