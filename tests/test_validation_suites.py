"""Tests for CDS posterior predictive checks, temporal backtest, and UC calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from college_odds.data.schemas import SchoolRegistryEntry, UCGpaBandRow
from college_odds.model.latent_index import (
    GPA_BAND_KEYS,
    POLICY_TO_CODE,
    prepare_model_data,
)
from college_odds.model.priors import ModelConfig
from college_odds.model.transforms import bridge_unweighted_to_uc_gpa, standardize_gpa
from college_odds.validation.backtest import run_loo_year_backtest
from college_odds.validation.ppc import compute_cds_ppcs
from college_odds.validation.uc_validation import evaluate_uc_validation


def _make_simple_registry() -> list[SchoolRegistryEntry]:
    return [
        SchoolRegistryEntry(
            slug="priv-opt",
            name="Private Optional U",
            unitid=100001,
            state="NY",
            control="private",
            archetype="test_optional_ed_private",
            offers_ed=True,
            offers_ea=False,
            announced_2026_27_test_policy="optional",
        ),
        SchoolRegistryEntry(
            slug="pub-blind",
            name="Public Blind UC",
            unitid=100002,
            state="CA",
            control="public",
            archetype="test_blind_uc",
            offers_ed=False,
            offers_ea=False,
            announced_2026_27_test_policy="blind",
        ),
        SchoolRegistryEntry(
            slug="priv-switch",
            name="Private Switcher U",
            unitid=100003,
            state="RI",
            control="private",
            archetype="policy_switcher_private",
            offers_ed=True,
            offers_ea=False,
            announced_2026_27_test_policy="required",
        ),
    ]


def _make_simple_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    # priv-opt: present in all 3 cycles, stable optional
    for cy, app, adm in (("2023-24", 10000, 1000), ("2024-25", 10000, 1100), ("2025-26", 10000, 3500)):
        rows.append(
            {
                "slug": "priv-opt",
                "cycle_year": cy,
                "published": True,
                "applied": app,
                "admitted": adm,
                "enrolled": int(adm * 0.4),
                "ed_applied": 2000,
                "ed_admitted": int(adm * 0.45),
                "ea_applied": np.nan,
                "ea_admitted": np.nan,
                "residency_applies": False,
                "residency_in_state_applied": np.nan,
                "residency_in_state_admitted": np.nan,
                "residency_out_of_state_applied": np.nan,
                "residency_out_of_state_admitted": np.nan,
                "residency_international_applied": np.nan,
                "residency_international_admitted": np.nan,
                "sat_p25": 1440.0,
                "sat_p50": 1500.0,
                "sat_p75": 1550.0,
                "act_p25": np.nan,
                "act_p50": np.nan,
                "act_p75": np.nan,
                "pct_submitting_sat": 0.45,
                "pct_submitting_act": 0.20,
                "gpa_bands_json": json.dumps({k: 1.0 / len(GPA_BAND_KEYS) for k in GPA_BAND_KEYS}),
                "pct_reporting_gpa": 0.90,
                "gpa_basis": "unweighted_4.0",
                "c11_masked": False,
                "test_policy": "optional",
                "scorecard_adm_rate": 0.11,
                "scorecard_sat_50": 1500.0,
            }
        )
    # pub-blind: MISSING 2025-26!
    for cy, app, adm in (("2023-24", 20000, 3000), ("2024-25", 20000, 3200)):
        rows.append(
            {
                "slug": "pub-blind",
                "cycle_year": cy,
                "published": True,
                "applied": app,
                "admitted": adm,
                "enrolled": int(adm * 0.4),
                "ed_applied": np.nan,
                "ed_admitted": np.nan,
                "ea_applied": np.nan,
                "ea_admitted": np.nan,
                "residency_applies": True,
                "residency_in_state_applied": 12000,
                "residency_in_state_admitted": 2200,
                "residency_out_of_state_applied": 5000,
                "residency_out_of_state_admitted": 600,
                "residency_international_applied": 3000,
                "residency_international_admitted": adm - 2800,
                "sat_p25": np.nan,
                "sat_p50": np.nan,
                "sat_p75": np.nan,
                "act_p25": np.nan,
                "act_p50": np.nan,
                "act_p75": np.nan,
                "pct_submitting_sat": np.nan,
                "pct_submitting_act": np.nan,
                "gpa_bands_json": json.dumps({k: 1.0 / len(GPA_BAND_KEYS) for k in GPA_BAND_KEYS}),
                "pct_reporting_gpa": 0.95,
                "gpa_basis": "unweighted_4.0",
                "c11_masked": False,
                "test_policy": "blind",
                "scorecard_adm_rate": 0.15,
                "scorecard_sat_50": np.nan,
            }
        )
    # priv-switch: present in all 3 cycles, switches optional -> required in 2025-26!
    for cy, pol, app, adm in (
        ("2023-24", "optional", 15000, 1200),
        ("2024-25", "optional", 15000, 1250),
        ("2025-26", "required", 14000, 1180),
    ):
        rows.append(
            {
                "slug": "priv-switch",
                "cycle_year": cy,
                "published": True,
                "applied": app,
                "admitted": adm,
                "enrolled": int(adm * 0.5),
                "ed_applied": 2500,
                "ed_admitted": 500,
                "ea_applied": np.nan,
                "ea_admitted": np.nan,
                "residency_applies": False,
                "residency_in_state_applied": np.nan,
                "residency_in_state_admitted": np.nan,
                "residency_out_of_state_applied": np.nan,
                "residency_out_of_state_admitted": np.nan,
                "residency_international_applied": np.nan,
                "residency_international_admitted": np.nan,
                "sat_p25": 1460.0,
                "sat_p50": 1520.0,
                "sat_p75": 1560.0,
                "act_p25": np.nan,
                "act_p50": np.nan,
                "act_p75": np.nan,
                "pct_submitting_sat": 0.55 if pol == "optional" else 0.70,
                "pct_submitting_act": 0.25 if pol == "optional" else 0.30,
                "gpa_bands_json": None,
                "pct_reporting_gpa": np.nan,
                "gpa_basis": "unknown",
                "c11_masked": True,
                "test_policy": pol,
                "scorecard_adm_rate": 0.08,
                "scorecard_sat_50": 1520.0,
            }
        )

    context_df = pd.DataFrame(
        [
            {"UNITID": 100001, "ADM_RATE": 0.11, "SAT_AVG": 1500.0, "sat_total_50": 1500.0},
            {"UNITID": 100002, "ADM_RATE": 0.15, "SAT_AVG": np.nan, "sat_total_50": np.nan},
            {"UNITID": 100003, "ADM_RATE": 0.08, "SAT_AVG": 1520.0, "sat_total_50": 1520.0},
        ]
    )
    return pd.DataFrame(rows), context_df


def _make_mock_draws(D: int, S: int, T: int, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "alpha": -2.9 + rng.normal(0.0, 0.08, size=(D, S, T)),
        "beta_gpa": np.full((D, S), 0.90) + rng.normal(0.0, 0.05, size=(D, S)),
        "beta_test": np.full((D, S), 0.70) + rng.normal(0.0, 0.04, size=(D, S)),
        "gamma_ea": np.zeros((D, S)),
        "gamma_ed": np.full((D, S), 0.50) + rng.normal(0.0, 0.05, size=(D, S)),
        "rho_oos": np.full((D, S), -0.45) + rng.normal(0.0, 0.04, size=(D, S)),
        "rho_intl": np.full((D, S), -0.55) + rng.normal(0.0, 0.05, size=(D, S)),
        "delta_miss": np.full((D, S, T), -0.15) + rng.normal(0.0, 0.05, size=(D, S, T)),
        "sigma_h": np.full((D, S), 0.75) + rng.normal(0.0, 0.04, size=(D, S)),
        "sigma_drift": np.full((D,), 0.08),
        "kappa0": np.full((D,), 0.35),
        "kappa1": np.full((D,), 1.60),
        "mu_gpa": np.full((D, S), 0.65),
        "mu_test": np.full((D, S), 1.45),
    }


def test_ppc_residuals_sorted_largest_abs_error_first() -> None:
    reg = _make_simple_registry()
    df, ctx = _make_simple_dfs()
    data = prepare_model_data(df, ctx, reg)
    draws = _make_mock_draws(D=80, S=data.S, T=data.T)
    # Zero out private-only residency & non-ED offsets matching latent_index.py
    draws["gamma_ed"][:, ~data.offers_ed] = 0.0
    draws["rho_oos"][:, ~data.is_public] = 0.0
    draws["rho_intl"][:, ~data.is_public] = 0.0

    cfg = ModelConfig(n_quad=7)
    ppc = compute_cds_ppcs(draws, data, cfg)

    assert "metrics" in ppc
    assert "overall_admit_rate" in ppc["metrics"]
    assert "ed_admit_rate" in ppc["metrics"]
    assert "residency_in_state_admit_rate" in ppc["metrics"]
    assert "pct_submitting" in ppc["metrics"]
    assert "sat_p50" in ppc["metrics"]
    assert "c11_gpa_bands" in ppc["metrics"]

    worst = ppc["worst_residuals"]
    assert len(worst) > 0
    abs_errs = [entry["abs_error"] for entry in worst]
    assert all(math.isfinite(e) and e >= 0.0 for e in abs_errs)
    assert abs_errs == sorted(abs_errs, reverse=True)
    # priv-opt 2025-26 has an injected 0.35 observed admit rate vs ~0.10 predicted,
    # so it must surface at the very top of worst_residuals.
    top = worst[0]
    assert top["school"] == "priv-opt"
    assert top["cycle"] == "2025-26"
    assert top["abs_error"] > 0.15

    # Verify worst_sat_residuals is also sorted descending by abs_error.
    sat_worst = ppc["worst_sat_residuals"]
    assert len(sat_worst) > 0
    sat_errs = [entry["abs_error"] for entry in sat_worst]
    assert sat_errs == sorted(sat_errs, reverse=True)

    # Verify blind cells never emit pct_submitting observations.
    blind_sub = [
        entry for entry in ppc["observations"]["pct_submitting"]
        if entry["school"] == "pub-blind"
    ]
    assert blind_sub == []

    # Verify optional policy code and Bayes/eta_m0 metadata markers are recorded
    # (exact numeric Bayes logp parity is covered in tests/test_model.py).
    assert data.policy_code[0, 0] == POLICY_TO_CODE["optional"]
    assert ppc["metadata"]["pct_submitting_formula"].startswith("exact Bayes")
    assert ppc["metadata"]["eta_m0_formula"].startswith("alpha + beta_gpa")


def test_backtest_excludes_schools_missing_holdout_year() -> None:
    reg = _make_simple_registry()
    df, ctx = _make_simple_dfs()
    cfg = ModelConfig(n_quad=7, draws=60, tune=20, chains=1, random_seed=7)

    captured_cycles: list[str] = []

    def _fake_sampler(train_data, train_cfg):
        captured_cycles.extend(train_data.cycle_years)
        draws = _make_mock_draws(D=60, S=train_data.S, T=train_data.T, seed=7)
        draws["gamma_ed"][:, ~train_data.offers_ed] = 0.0
        draws["rho_oos"][:, ~train_data.is_public] = 0.0
        draws["rho_intl"][:, ~train_data.is_public] = 0.0
        return draws, {"max_rhat": 1.0, "min_ess_bulk": 60.0, "n_divergences": 0, "min_bfmi": 1.0, "elapsed_seconds": 0.1}

    result = run_loo_year_backtest(df, ctx, reg, cfg, sampler_fn=_fake_sampler)

    # Must strictly train on {2023-24, 2024-25} only.
    assert captured_cycles == ["2023-24", "2024-25"]
    assert result["holdout_year"] == "2025-26"
    assert result["train_years"] == ["2023-24", "2024-25"]

    # pub-blind is missing 2025-26 and must be skipped cleanly and listed.
    assert "pub-blind" in result["skipped_school_slugs"]
    evaluated_slugs = [row["school"] for row in result["per_school_admit_rate"]]
    assert "pub-blind" not in evaluated_slugs
    assert set(evaluated_slugs) == {"priv-opt", "priv-switch"}

    # priv-switch switched optional -> required in 2025-26 and must be flagged!
    assert "priv-switch" in result["policy_switching_school_slugs"]
    assert "priv-opt" not in result["policy_switching_school_slugs"]
    sw_row = next(r for r in result["per_school_admit_rate"] if r["school"] == "priv-switch")
    assert sw_row["policy_switched"] is True
    assert sw_row["train_last_policy"] == "optional"
    assert sw_row["holdout_policy"] == "required"

    # Overall & split metrics must be populated and finite.
    for group_key in ("all_schools", "stable_policy_schools", "policy_switching_schools"):
        m = result["metrics"]["admit_rate"][group_key]
        assert m["n_obs"] >= 1
        assert math.isfinite(m["mae"]) and math.isfinite(m["rmse"])
        assert 0.0 <= m["coverage_50"] <= 1.0
        assert 0.0 <= m["coverage_90"] <= 1.0


def test_uc_validation_uses_bridged_scale_not_raw_unweighted() -> None:
    draws = _make_mock_draws(D=100, S=1, T=1, seed=21)
    draws["alpha"][:] = -2.0
    draws["beta_gpa"][:] = 1.2
    draws["rho_oos"][:] = -0.45
    draws["rho_intl"][:] = -0.60
    draws["sigma_h"][:] = 0.70

    school_meta = [
        {
            "slug": "uc-berkeley",
            "name": "UC Berkeley",
            "control": "public",
            "latest_verified_cycle": "2024-25",
            "cycle_years": ["2024-25"],
            "residency_shares": {"in_state": 0.58, "out_of_state": 0.24, "international": 0.18},
            "cycles": {
                "2024-25": {
                    "published": True,
                    "test_policy": "blind",
                    "applied": 124245,
                    "admitted": 13714,
                    "residency_shares": {"in_state": 0.58, "out_of_state": 0.24, "international": 0.18},
                }
            },
        }
    ]
    uc_rows = [
        UCGpaBandRow(
            campus_slug="uc-berkeley",
            cycle_year="2024-25",
            residency="all",
            gpa_band_low=4.00,
            gpa_band_high=4.40,
            applicants=73283,
            admits=12498,
            gpa_scale="weighted_capped_uc",
            source_url="https://www.universityofcalifornia.edu/about-uc/information-center/freshman-fall-admissions-summary",
        ),
        UCGpaBandRow(
            campus_slug="uc-berkeley",
            cycle_year="2024-25",
            residency="all",
            gpa_band_low=3.70,
            gpa_band_high=3.99,
            applicants=23458,
            admits=657,
            gpa_scale="weighted_capped_uc",
            source_url="https://www.universityofcalifornia.edu/about-uc/information-center/freshman-fall-admissions-summary",
        ),
    ]

    result = evaluate_uc_validation(draws, school_meta, uc_rows, rigor_boosts=(0.20, 0.30, 0.40))

    # Must transparently disclose marginal residency="all" data & cap=4.30 encoding.
    meta = result["metadata"]
    assert "residency='all'" in meta["residency_note"]
    assert "Unknown" in meta["residency_note"]
    assert meta["uc_gpa_cap"] == pytest.approx(4.30)
    assert "4.00-4.40" in meta["gpa_scale_note"]

    # For each band, increasing rigor_boost must shift unweighted_gpa_mid monotonically
    # downward, keep bridged_uc_gpa_high <= 4.30, and differ from raw unweighted GPA!
    rows_by_boost = {
        f"{rb:.2f}": [
            r for r in result["rows"] if math.isclose(r["rigor_boost"], rb, abs_tol=1e-9)
        ]
        for rb in (0.20, 0.30, 0.40)
    }
    for idx, band_row in enumerate(uc_rows):
        r20 = rows_by_boost["0.20"][idx]
        r30 = rows_by_boost["0.30"][idx]
        r40 = rows_by_boost["0.40"][idx]

        # Monotonic unweighted midpoint shift as rigor_boost increases
        assert r20["unweighted_gpa_mid"] > r30["unweighted_gpa_mid"] > r40["unweighted_gpa_mid"]
        # Predicted admit rate strictly decreases as higher rigor boost lowers implied unweighted GPA
        assert r20["q50"] > r30["q50"] > r40["q50"]
        # Bridged values cap strictly at 4.30
        for rr in (r20, r30, r40):
            assert rr["bridged_uc_gpa_high"] <= 4.30 + 1e-12
            assert rr["bridged_uc_gpa_mid"] == pytest.approx(
                bridge_unweighted_to_uc_gpa(rr["unweighted_gpa_mid"], rr["rigor_boost"], cap=4.30),
                abs=1e-6,
            )
            # Not raw unweighted (raw 4.00-4.40 clamped at 4.00 would exceed r30's unweighted_gpa_mid=3.85)
            assert rr["unweighted_gpa_mid"] < min(4.0, 0.5 * (band_row.gpa_band_low + band_row.gpa_band_high))

        # Check raw residency-weighted formula explicitly on r30
        z_g = standardize_gpa(r30["unweighted_gpa_mid"])
        denom = math.sqrt(1.0 + 0.70 ** 2)
        from scipy.special import ndtr
        p_exp = float(
            0.58 * ndtr((-2.0 + 1.2 * z_g) / denom)
            + 0.24 * ndtr((-2.0 + 1.2 * z_g - 0.45) / denom)
            + 0.18 * ndtr((-2.0 + 1.2 * z_g - 0.60) / denom)
        )
        assert r30["q50"] == pytest.approx(p_exp, abs=1e-6)

    # Metrics summary per rigor boost populated
    assert set(result["summary_by_rigor_boost"].keys()) == {"0.20", "0.30", "0.40"}
    assert result["best_rigor_boost"] in (0.20, 0.30, 0.40)
