"""Build validated processed modeling tables and audit report from raw sources."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from college_odds.data.cds_loader import (
    CYCLE_ORDER,
    get_ea_reporting_status,
    load_registry,
    load_school_cds,
    resolve_latest_published_cycle,
)
from college_odds.data.schemas import CycleCDSRecord, SchoolRegistryEntry
from college_odds.data.uc_loader import load_uc_validation

STANDARD_C7_KEYS: tuple[str, ...] = (
    "rigor",
    "class_rank",
    "gpa",
    "test_scores",
    "essay",
    "recommendations",
    "interview",
    "extracurriculars",
    "talent",
    "character",
    "first_gen",
    "alumni",
    "geographic_residence",
    "state_residency",
    "religious_affiliation",
    "volunteer",
    "work_experience",
    "demonstrated_interest",
)

RESIDENCY_KEYS: tuple[str, ...] = ("in_state", "out_of_state", "international")


def _collapse_pair(a: int | None, b: int | None) -> int | None:
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


def _scorecard_sat_quantiles(row: pd.Series | None) -> tuple[float | None, float | None, float | None]:
    if row is None:
        return (None, None, None)
    out: list[float | None] = []
    for pct in (25, 50, 75):
        tot_col = f"sat_total_{pct}"
        if tot_col in row.index and pd.notna(row[tot_col]):
            out.append(float(row[tot_col]))
            continue
        vr_col, mt_col = f"SATVR{pct}", f"SATMT{pct}"
        if vr_col in row.index and mt_col in row.index and pd.notna(row[vr_col]) and pd.notna(row[mt_col]):
            out.append(float(row[vr_col]) + float(row[mt_col]))
        else:
            out.append(None)
    return (out[0], out[1], out[2])


def _build_lag_note(
    sc_adm_rate: float | None,
    latest_record: CycleCDSRecord | None,
    all_cycles: list[CycleCDSRecord],
    snapshot_label: str,
) -> str:
    if sc_adm_rate is None:
        return f"Scorecard ({snapshot_label}) ADM_RATE missing; no comparison available."
    if latest_record is None or latest_record.applied in (None, 0) or latest_record.admitted is None:
        return f"Scorecard ({snapshot_label}) ADM_RATE={sc_adm_rate:.4f}; no published CDS admit rate."

    latest_rate = latest_record.admitted / latest_record.applied
    diff_latest = sc_adm_rate - latest_rate
    # Check closest matching CDS cycle to pinpoint IPEDS lag explicitly
    best_cycle: tuple[str, float] | None = None
    for rec in all_cycles:
        if rec.published and rec.applied and rec.admitted is not None:
            r = rec.admitted / rec.applied
            if best_cycle is None or abs(sc_adm_rate - r) < abs(best_cycle[1]):
                best_cycle = (rec.cycle_year, sc_adm_rate - r)

    if best_cycle is not None and best_cycle[0] != latest_record.cycle_year and abs(best_cycle[1]) < abs(diff_latest):
        return (
            f"Scorecard ({snapshot_label}) ADM_RATE={sc_adm_rate:.4f} aligns closest with "
            f"{best_cycle[0]} CDS (delta={best_cycle[1]:+.4f}) and lags {latest_record.cycle_year} "
            f"CDS ({latest_rate:.4f}, delta={diff_latest:+.4f})."
        )
    return (
        f"Scorecard ({snapshot_label}) ADM_RATE={sc_adm_rate:.4f} vs {latest_record.cycle_year} "
        f"CDS ({latest_rate:.4f}, delta={diff_latest:+.4f})."
    )


def _load_scorecard_tables(scorecard_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    nat_path = scorecard_dir / "national_context.csv"
    if not nat_path.exists():
        raise FileNotFoundError(f"Missing national_context.csv in {scorecard_dir}")
    national_df = pd.read_csv(nat_path, low_memory=False)

    cohort_path = scorecard_dir / "cohort_scorecard.csv"
    if cohort_path.exists():
        cohort_df = pd.read_csv(cohort_path, low_memory=False)
    else:
        cohort_df = national_df.copy()

    snapshot_label = "local"
    meta_path = scorecard_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        src = str(meta.get("source_url", ""))
        if src:
            snapshot_label = src.rstrip("/").split("/")[-1]
    return national_df, cohort_df, snapshot_label


def build_processed_dataset(
    scorecard_dir: Path,
    cds_dir: Path,
    uc_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Validate raw inputs and emit processed Parquet tables plus ``data_audit.json``."""
    scorecard_dir = Path(scorecard_dir)
    cds_dir = Path(cds_dir)
    uc_path = Path(uc_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    registry = load_registry(cds_dir / "schools_registry.csv")
    registry_by_slug: dict[str, SchoolRegistryEntry] = {e.slug: e for e in registry}
    school_files = load_school_cds(cds_dir, registry)
    uc_rows = load_uc_validation(uc_path)
    national_df, cohort_df, snapshot_label = _load_scorecard_tables(scorecard_dir)

    cohort_by_unitid: dict[int, pd.Series] = {}
    if "UNITID" in cohort_df.columns:
        for _, row in cohort_df.iterrows():
            if pd.notna(row["UNITID"]):
                cohort_by_unitid[int(row["UNITID"])] = row

    all_c7_keys: list[str] = list(STANDARD_C7_KEYS)
    for sf in school_files:
        for rec in sf.cycles:
            for k in rec.c7:
                if k not in all_c7_keys:
                    all_c7_keys.append(k)

    cycle_rows: list[dict[str, Any]] = []
    latest_published_cycle: dict[str, str | None] = {}
    ea_status_by_slug: dict[str, dict[str, str]] = {}
    lag_notes_by_slug: dict[str, str] = {}
    policy_shifts: dict[str, dict[str, Any]] = {}
    gpa_basis_counter: Counter[str] = Counter()

    for sf in school_files:
        entry = registry_by_slug[sf.slug]
        sorted_cycles = sorted(sf.cycles, key=lambda c: CYCLE_ORDER[c.cycle_year])
        latest_rec = resolve_latest_published_cycle(sf)
        latest_published_cycle[sf.slug] = latest_rec.cycle_year if latest_rec is not None else None

        sc_row = cohort_by_unitid.get(entry.unitid)
        sc_adm_rate = (
            float(sc_row["ADM_RATE"])
            if sc_row is not None and "ADM_RATE" in sc_row.index and pd.notna(sc_row["ADM_RATE"])
            else None
        )
        sc_sat_25, sc_sat_50, sc_sat_75 = _scorecard_sat_quantiles(sc_row)
        lag_note = _build_lag_note(sc_adm_rate, latest_rec, sorted_cycles, snapshot_label)
        lag_notes_by_slug[sf.slug] = lag_note

        cycle_policies = {rec.cycle_year: rec.test_policy for rec in sorted_cycles}
        all_policies = [p for p in (*cycle_policies.values(), entry.announced_2026_27_test_policy) if p is not None]
        policy_shifts[sf.slug] = {
            "cycles": cycle_policies,
            "announced_2026_27_test_policy": entry.announced_2026_27_test_policy,
            "changed": len(set(all_policies)) > 1,
        }

        ea_status_by_slug[sf.slug] = {}
        for rec in sorted_cycles:
            ea_status = get_ea_reporting_status(entry, rec)
            ea_status_by_slug[sf.slug][rec.cycle_year] = ea_status
            gpa_basis_counter[rec.gpa_basis] += 1

            c11_masked = (rec.gpa_basis == "unknown") or (rec.gpa_bands is None)
            ed_applied = _collapse_pair(rec.ed1_applied, rec.ed2_applied)
            ed_admitted = _collapse_pair(rec.ed1_admitted, rec.ed2_admitted)
            admit_rate = (
                rec.admitted / rec.applied
                if rec.applied not in (None, 0) and rec.admitted is not None
                else None
            )

            row: dict[str, Any] = {
                "slug": sf.slug,
                "name": entry.name,
                "unitid": entry.unitid,
                "state": entry.state,
                "control": entry.control,
                "archetype": entry.archetype,
                "offers_ed": entry.offers_ed,
                "offers_ea": entry.offers_ea,
                "is_restrictive_ea": entry.is_restrictive_ea,
                "residency_applies": entry.control == "public",
                "announced_2026_27_test_policy": entry.announced_2026_27_test_policy,
                "cycle_year": rec.cycle_year,
                "published": rec.published,
                "applied": rec.applied,
                "admitted": rec.admitted,
                "enrolled": rec.enrolled,
                "admit_rate": admit_rate,
                "ed1_applied": rec.ed1_applied,
                "ed1_admitted": rec.ed1_admitted,
                "ed2_applied": rec.ed2_applied,
                "ed2_admitted": rec.ed2_admitted,
                "ed_applied": ed_applied,
                "ed_admitted": ed_admitted,
                "ea_applied": rec.ea_applied,
                "ea_admitted": rec.ea_admitted,
                "ea_reporting_status": ea_status,
                "sat_p25": rec.sat_total.p25,
                "sat_p50": rec.sat_total.p50,
                "sat_p75": rec.sat_total.p75,
                "act_p25": rec.act_composite.p25,
                "act_p50": rec.act_composite.p50,
                "act_p75": rec.act_composite.p75,
                "pct_submitting_sat": rec.pct_submitting_sat,
                "pct_submitting_act": rec.pct_submitting_act,
                "gpa_bands_json": json.dumps(rec.gpa_bands) if rec.gpa_bands is not None else None,
                "pct_reporting_gpa": rec.pct_reporting_gpa,
                "gpa_basis": rec.gpa_basis,
                "gpa_basis_note": rec.gpa_basis_note,
                "c11_masked": c11_masked,
                "test_policy": rec.test_policy,
                "scorecard_adm_rate": sc_adm_rate,
                "scorecard_sat_25": sc_sat_25,
                "scorecard_sat_50": sc_sat_50,
                "scorecard_sat_75": sc_sat_75,
                "scorecard_cds_lag_note": lag_note,
                "source_url": rec.source_url,
                "source_type": rec.source_type,
                "verified_date": rec.verified_date,
                "notes": rec.notes,
            }

            for rkey in RESIDENCY_KEYS:
                pair = rec.residency_counts.get(rkey)
                row[f"residency_{rkey}_applied"] = pair.applied if pair is not None else None
                row[f"residency_{rkey}_admitted"] = pair.admitted if pair is not None else None

            for c7_key in all_c7_keys:
                row[f"c7_{c7_key}"] = rec.c7.get(c7_key, "unknown")

            cycle_rows.append(row)

    school_cycles_df = pd.DataFrame(cycle_rows)
    uc_df = pd.DataFrame([r.model_dump() for r in uc_rows])
    registry_df = pd.DataFrame([e.model_dump() for e in registry])

    # Coerce nullable numeric columns cleanly so Parquet stores typed numeric arrays
    nullable_int_cols = [
        "applied",
        "admitted",
        "enrolled",
        "ed1_applied",
        "ed1_admitted",
        "ed2_applied",
        "ed2_admitted",
        "ed_applied",
        "ed_admitted",
        "ea_applied",
        "ea_admitted",
        "residency_in_state_applied",
        "residency_in_state_admitted",
        "residency_out_of_state_applied",
        "residency_out_of_state_admitted",
        "residency_international_applied",
        "residency_international_admitted",
    ]
    for col in nullable_int_cols:
        if col in school_cycles_df.columns:
            school_cycles_df[col] = pd.to_numeric(school_cycles_df[col], errors="coerce").astype("Int64")

    nullable_float_cols = [
        "admit_rate",
        "sat_p25",
        "sat_p50",
        "sat_p75",
        "act_p25",
        "act_p50",
        "act_p75",
        "pct_submitting_sat",
        "pct_submitting_act",
        "pct_reporting_gpa",
        "scorecard_adm_rate",
        "scorecard_sat_25",
        "scorecard_sat_50",
        "scorecard_sat_75",
    ]
    for col in nullable_float_cols:
        if col in school_cycles_df.columns:
            school_cycles_df[col] = pd.to_numeric(school_cycles_df[col], errors="coerce").astype("float64")

    missingness_cols = [
        "applied",
        "admitted",
        "enrolled",
        "ed_applied",
        "ed_admitted",
        "ea_applied",
        "ea_admitted",
        "residency_in_state_applied",
        "residency_in_state_admitted",
        "residency_out_of_state_applied",
        "residency_out_of_state_admitted",
        "residency_international_applied",
        "residency_international_admitted",
        "sat_p25",
        "sat_p50",
        "sat_p75",
        "act_p25",
        "act_p50",
        "act_p75",
        "pct_submitting_sat",
        "pct_submitting_act",
        "gpa_bands_json",
        "pct_reporting_gpa",
    ]
    missingness_matrix: dict[str, dict[str, bool]] = {}
    for _, row in school_cycles_df.iterrows():
        key = f"{row['slug']}__{row['cycle_year']}"
        missingness_matrix[key] = {
            col: bool(pd.isna(row[col]))
            for col in missingness_cols
            if col in school_cycles_df.columns
        }

    school_cycles_df.to_parquet(out_dir / "school_cycles.parquet", index=False)
    national_df.to_parquet(out_dir / "national_context.parquet", index=False)
    uc_df.to_parquet(out_dir / "uc_validation.parquet", index=False)
    registry_df.to_csv(out_dir / "schools_registry.csv", index=False)

    audit: dict[str, Any] = {
        "n_schools": len(registry),
        "n_cycle_rows": int(len(school_cycles_df)),
        "n_published_cycles": int(school_cycles_df["published"].sum()),
        "n_uc_validation_rows": int(len(uc_df)),
        "n_national_context_schools": int(len(national_df)),
        "scorecard_snapshot": snapshot_label,
        "latest_published_cycle": latest_published_cycle,
        "gpa_basis_counts": dict(sorted(gpa_basis_counter.items())),
        "c11_masked_count": int(school_cycles_df["c11_masked"].sum()),
        "ea_reporting_status": ea_status_by_slug,
        "scorecard_cds_lag_notes": lag_notes_by_slug,
        "policy_shifts": policy_shifts,
        "missingness_matrix": missingness_matrix,
        "missingness_rates": {
            col: float(np.mean(school_cycles_df[col].isna()))
            for col in missingness_cols
            if col in school_cycles_df.columns
        },
    }
    (out_dir / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
