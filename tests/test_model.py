"""Tests for prior configs, model data preparation, PyTensor likelihood, and smoke sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytest

from college_odds.data.schemas import SchoolRegistryEntry
from college_odds.model.latent_index import (
    GPA_BAND_EDGES,
    PreparedModelData,
    build_betabinomial_table,
    build_pymc_model,
    prepare_model_data,
    sample_model,
)
from college_odds.model.priors import ModelConfig, get_oat_configs
from college_odds.model.transforms import act_to_sat, standardize_sat

CANONICAL_VARS: dict[str, str] = {
    "alpha": "ST",
    "beta_gpa": "S",
    "beta_test": "S",
    "gamma_ea": "S",
    "gamma_ed": "S",
    "rho_oos": "S",
    "rho_intl": "S",
    "delta_miss": "ST",
    "sigma_h": "S",
    "sigma_drift": "",
    "kappa0": "",
    "kappa1": "",
    "mu_gpa": "S",
    "mu_test": "S",
}


def _make_synthetic_inputs() -> tuple[pd.DataFrame, pd.DataFrame, list[SchoolRegistryEntry]]:
    """Build 3-school (required private, optional private, blind public) x 2-cycle fixture."""
    registry = [
        SchoolRegistryEntry(
            slug="req-priv",
            name="Required Private U",
            unitid=100001,
            state="MA",
            control="private",
            archetype="test_required_private",
            offers_ed=True,
            offers_ea=False,
            is_restrictive_ea=False,
            announced_2026_27_test_policy="required",
        ),
        SchoolRegistryEntry(
            slug="opt-priv",
            name="Optional Private U",
            unitid=100002,
            state="NY",
            control="private",
            archetype="test_optional_ed_private",
            offers_ed=False,
            offers_ea=False,
            is_restrictive_ea=False,
            announced_2026_27_test_policy="optional",
        ),
        SchoolRegistryEntry(
            slug="blind-pub",
            name="Blind Public U",
            unitid=100003,
            state="CA",
            control="public",
            archetype="test_blind_uc",
            offers_ed=False,
            offers_ea=False,
            is_restrictive_ea=False,
            announced_2026_27_test_policy="blind",
        ),
    ]

    national_context_df = pd.DataFrame(
        [
            {"UNITID": 100001, "ADM_RATE": 0.08, "SAT_AVG": 1520.0, "sat_total_50": 1530.0},
            {"UNITID": 100002, "ADM_RATE": 0.14, "SAT_AVG": 1460.0, "sat_total_50": 1470.0},
            {"UNITID": 100003, "ADM_RATE": 0.22, "SAT_AVG": np.nan, "sat_total_50": np.nan},
            {"UNITID": 999999, "ADM_RATE": 0.65, "SAT_AVG": 1150.0, "sat_total_50": 1160.0},
        ]
    )

    rows = [
        # Required private: ED observed, EA missing, C11 missing, SAT reported
        {
            "slug": "req-priv",
            "name": "Required Private U",
            "unitid": 100001,
            "state": "MA",
            "control": "private",
            "offers_ed": True,
            "offers_ea": False,
            "residency_applies": False,
            "cycle_year": "2024-25",
            "published": True,
            "applied": 2000,
            "admitted": 160,
            "enrolled": 100,
            "ed_applied": 400,
            "ed_admitted": 80,
            "ea_applied": np.nan,
            "ea_admitted": np.nan,
            "residency_in_state_applied": 100,
            "residency_in_state_admitted": 12,
            "residency_out_of_state_applied": 1500,
            "residency_out_of_state_admitted": 120,
            "residency_international_applied": 400,
            "residency_international_admitted": 28,
            "sat_p25": 1480.0,
            "sat_p50": 1520.0,
            "sat_p75": 1560.0,
            "act_p25": np.nan,
            "act_p50": np.nan,
            "act_p75": np.nan,
            "pct_submitting_sat": 0.80,
            "pct_submitting_act": 0.30,
            "gpa_bands_json": None,
            "pct_reporting_gpa": np.nan,
            "gpa_basis": "unknown",
            "c11_masked": True,
            "test_policy": "required",
            "scorecard_adm_rate": 0.08,
            "scorecard_sat_50": 1530.0,
            "c7_essay": "very_important",
            "c7_recommendations": "very_important",
            "c7_extracurriculars": "important",
            "c7_character": "very_important",
        },
        {
            "slug": "req-priv",
            "name": "Required Private U",
            "unitid": 100001,
            "state": "MA",
            "control": "private",
            "offers_ed": True,
            "offers_ea": False,
            "residency_applies": False,
            "cycle_year": "2025-26",
            "published": True,
            "applied": 2100,
            "admitted": 158,
            "enrolled": 98,
            "ed_applied": 420,
            "ed_admitted": 84,
            "ea_applied": np.nan,
            "ea_admitted": np.nan,
            "residency_in_state_applied": np.nan,
            "residency_in_state_admitted": np.nan,
            "residency_out_of_state_applied": np.nan,
            "residency_out_of_state_admitted": np.nan,
            "residency_international_applied": np.nan,
            "residency_international_admitted": np.nan,
            "sat_p25": 1490.0,
            "sat_p50": 1530.0,
            "sat_p75": 1560.0,
            "act_p25": np.nan,
            "act_p50": np.nan,
            "act_p75": np.nan,
            "pct_submitting_sat": 0.82,
            "pct_submitting_act": 0.28,
            "gpa_bands_json": json.dumps({"4.0": 0.72, "3.75-3.99": 0.20, "3.50-3.74": 0.08}),
            "pct_reporting_gpa": 0.75,
            "gpa_basis": "truncated_4.0",
            "c11_masked": False,
            "test_policy": "required",
            "scorecard_adm_rate": 0.08,
            "scorecard_sat_50": 1530.0,
            "c7_essay": "very_important",
            "c7_recommendations": "very_important",
            "c7_extracurriculars": "important",
            "c7_character": "very_important",
        },
        # Optional private: ACT-only in cycle 1, unknown gpa_basis with C11 present (must mask!)
        {
            "slug": "opt-priv",
            "name": "Optional Private U",
            "unitid": 100002,
            "state": "NY",
            "control": "private",
            "offers_ed": False,
            "offers_ea": False,
            "residency_applies": False,
            "cycle_year": "2024-25",
            "published": True,
            "applied": 3000,
            "admitted": 420,
            "enrolled": 180,
            "ed_applied": np.nan,
            "ed_admitted": np.nan,
            "ea_applied": np.nan,
            "ea_admitted": np.nan,
            "residency_in_state_applied": np.nan,
            "residency_in_state_admitted": np.nan,
            "residency_out_of_state_applied": np.nan,
            "residency_out_of_state_admitted": np.nan,
            "residency_international_applied": np.nan,
            "residency_international_admitted": np.nan,
            "sat_p25": np.nan,
            "sat_p50": np.nan,
            "sat_p75": np.nan,
            "act_p25": 31.0,
            "act_p50": 33.0,
            "act_p75": 35.0,
            "pct_submitting_sat": 0.40,
            "pct_submitting_act": 0.18,
            "gpa_bands_json": json.dumps({"4.0": 0.20, "3.75-3.99": 0.55, "3.50-3.74": 0.25}),
            "pct_reporting_gpa": 0.90,
            "gpa_basis": "unknown",
            "c11_masked": True,
            "test_policy": "optional",
            "scorecard_adm_rate": 0.14,
            "scorecard_sat_50": 1470.0,
            "c7_essay": "unknown",
            "c7_recommendations": "unknown",
            "c7_extracurriculars": "unknown",
            "c7_character": "unknown",
        },
        {
            "slug": "opt-priv",
            "name": "Optional Private U",
            "unitid": 100002,
            "state": "NY",
            "control": "private",
            "offers_ed": False,
            "offers_ea": False,
            "residency_applies": False,
            "cycle_year": "2025-26",
            "published": True,
            "applied": 3200,
            "admitted": 416,
            "enrolled": 185,
            "ed_applied": np.nan,
            "ed_admitted": np.nan,
            "ea_applied": np.nan,
            "ea_admitted": np.nan,
            "residency_in_state_applied": np.nan,
            "residency_in_state_admitted": np.nan,
            "residency_out_of_state_applied": np.nan,
            "residency_out_of_state_admitted": np.nan,
            "residency_international_applied": np.nan,
            "residency_international_admitted": np.nan,
            "sat_p25": 1420.0,
            "sat_p50": np.nan,
            "sat_p75": 1520.0,
            "act_p25": np.nan,
            "act_p50": np.nan,
            "act_p75": np.nan,
            "pct_submitting_sat": 0.45,
            "pct_submitting_act": 0.15,
            "gpa_bands_json": json.dumps({"4.0": 0.85, "3.75-3.99": 0.12, "3.50-3.74": 0.03}),
            "pct_reporting_gpa": 0.92,
            "gpa_basis": "weighted_recalculated",
            "c11_masked": False,
            "test_policy": "flexible",
            "scorecard_adm_rate": 0.14,
            "scorecard_sat_50": 1470.0,
            "c7_essay": "unknown",
            "c7_recommendations": "unknown",
            "c7_extracurriculars": "unknown",
            "c7_character": "unknown",
        },
        # Blind public: residency observed in cycle 1, missing in cycle 2, unweighted_4.0 C11
        {
            "slug": "blind-pub",
            "name": "Blind Public U",
            "unitid": 100003,
            "state": "CA",
            "control": "public",
            "offers_ed": False,
            "offers_ea": False,
            "residency_applies": True,
            "cycle_year": "2024-25",
            "published": True,
            "applied": 5000,
            "admitted": 1100,
            "enrolled": 450,
            "ed_applied": np.nan,
            "ed_admitted": np.nan,
            "ea_applied": np.nan,
            "ea_admitted": np.nan,
            "residency_in_state_applied": 3200,
            "residency_in_state_admitted": 800,
            "residency_out_of_state_applied": 1000,
            "residency_out_of_state_admitted": 180,
            "residency_international_applied": 800,
            "residency_international_admitted": 120,
            "sat_p25": np.nan,
            "sat_p50": np.nan,
            "sat_p75": np.nan,
            "act_p25": np.nan,
            "act_p50": np.nan,
            "act_p75": np.nan,
            "pct_submitting_sat": np.nan,
            "pct_submitting_act": np.nan,
            "gpa_bands_json": json.dumps(
                {
                    "4.0": 0.32,
                    "3.75-3.99": 0.50,
                    "3.50-3.74": 0.14,
                    "3.25-3.49": 0.03,
                    "3.00-3.24": 0.01,
                }
            ),
            "pct_reporting_gpa": 0.96,
            "gpa_basis": "unweighted_4.0",
            "c11_masked": False,
            "test_policy": "blind",
            "scorecard_adm_rate": 0.22,
            "scorecard_sat_50": np.nan,
            "c7_essay": "very_important",
            "c7_recommendations": "not_considered",
            "c7_extracurriculars": "important",
            "c7_character": "important",
        },
        {
            "slug": "blind-pub",
            "name": "Blind Public U",
            "unitid": 100003,
            "state": "CA",
            "control": "public",
            "offers_ed": False,
            "offers_ea": False,
            "residency_applies": True,
            "cycle_year": "2025-26",
            "published": True,
            "applied": 5200,
            "admitted": 1120,
            "enrolled": 460,
            "ed_applied": np.nan,
            "ed_admitted": np.nan,
            "ea_applied": np.nan,
            "ea_admitted": np.nan,
            "residency_in_state_applied": np.nan,
            "residency_in_state_admitted": np.nan,
            "residency_out_of_state_applied": np.nan,
            "residency_out_of_state_admitted": np.nan,
            "residency_international_applied": np.nan,
            "residency_international_admitted": np.nan,
            "sat_p25": np.nan,
            "sat_p50": np.nan,
            "sat_p75": np.nan,
            "act_p25": np.nan,
            "act_p50": np.nan,
            "act_p75": np.nan,
            "pct_submitting_sat": np.nan,
            "pct_submitting_act": np.nan,
            "gpa_bands_json": None,
            "pct_reporting_gpa": np.nan,
            "gpa_basis": "unweighted_4.0",
            "c11_masked": True,
            "test_policy": "blind",
            "scorecard_adm_rate": 0.22,
            "scorecard_sat_50": np.nan,
            "c7_essay": "very_important",
            "c7_recommendations": "not_considered",
            "c7_extracurriculars": "important",
            "c7_character": "important",
        },
    ]
    return pd.DataFrame(rows), national_context_df, registry


def test_oat_configs_count_is_9_with_unique_names() -> None:
    configs = get_oat_configs(quick=False)
    assert len(configs) == 9
    names = [cfg.name for cfg in configs]
    assert len(set(names)) == 9
    assert names == [
        "baseline",
        "rho_pool_low",
        "rho_pool_high",
        "kappa1_low",
        "kappa1_high",
        "tau_miss_low",
        "tau_miss_high",
        "yield_disp_low",
        "yield_disp_high",
    ]
    by_name = {cfg.name: cfg for cfg in configs}
    assert by_name["rho_pool_low"].rho_pool == pytest.approx(0.35)
    assert by_name["rho_pool_high"].rho_pool == pytest.approx(0.75)
    assert by_name["kappa1_low"].kappa1_prior_mean == pytest.approx(0.9)
    assert by_name["kappa1_high"].kappa1_prior_mean == pytest.approx(2.5)
    assert by_name["tau_miss_low"].tau_miss_scale == pytest.approx(0.10)
    assert by_name["tau_miss_high"].tau_miss_scale == pytest.approx(0.50)
    assert by_name["yield_disp_low"].yield_disp_scale == pytest.approx(0.08)
    assert by_name["yield_disp_high"].yield_disp_scale == pytest.approx(0.30)

    quick_configs = get_oat_configs(quick=True)
    assert len(quick_configs) == 9
    assert quick_configs[0].draws < configs[0].draws
    assert quick_configs[0].tune < configs[0].tune
    assert quick_configs[0].chains <= configs[0].chains


def test_prepare_model_data_masks_unknown_gpa_basis_and_missing_residency() -> None:
    sc_df, nc_df, reg = _make_synthetic_inputs()
    data = prepare_model_data(sc_df, nc_df, reg)

    assert isinstance(data, PreparedModelData)
    assert data.S == 3
    assert data.T == 2
    assert data.school_slugs == ["req-priv", "opt-priv", "blind-pub"]
    assert data.cycle_years == ["2024-25", "2025-26"]
    assert data.gpa_band_edges == GPA_BAND_EDGES
    assert data.gpa_band_props.shape == (3, 2, 7)

    # Policy codes: required=0, optional=1, blind=2, flexible=3
    assert data.policy_code.tolist() == [[0, 0], [1, 3], [2, 2]]

    # Unknown GPA basis MUST be masked even when gpa_bands_json is populated!
    assert bool(data.gpa_band_mask[1, 0]) is False
    assert int(data.gpa_basis_code[1, 0]) == 3
    assert bool(data.gpa_band_mask[1, 1]) is True
    assert int(data.gpa_basis_code[1, 1]) == 2  # weighted_recalculated
    assert bool(data.gpa_band_mask[0, 0]) is False  # missing JSON
    assert bool(data.gpa_band_mask[0, 1]) is True  # truncated_4.0
    assert int(data.gpa_basis_code[0, 1]) == 1
    assert bool(data.gpa_band_mask[2, 0]) is True  # unweighted_4.0
    assert int(data.gpa_basis_code[2, 0]) == 0
    assert bool(data.gpa_band_mask[2, 1]) is False  # missing JSON

    # Private school residency counts are masked out because residency_applies=False
    assert not bool(data.res_in_obs_mask[0, 0])
    assert not bool(data.res_oos_obs_mask[0, 0])
    assert not bool(data.res_intl_obs_mask[0, 0])
    # Public school residency counts observed only in cycle 0, missing in cycle 1
    assert bool(data.res_in_obs_mask[2, 0])
    assert bool(data.res_oos_obs_mask[2, 0])
    assert bool(data.res_intl_obs_mask[2, 0])
    assert not bool(data.res_in_obs_mask[2, 1])
    assert not bool(data.res_oos_obs_mask[2, 1])
    assert not bool(data.res_intl_obs_mask[2, 1])

    # ACT-only cycle converts via act_to_sat
    assert bool(data.sat_p50_mask[1, 0]) is True
    assert data.sat_p50_obs[1, 0] == pytest.approx(standardize_sat(act_to_sat(33.0)))
    assert bool(data.sat_p50_mask[1, 1]) is False
    # q_bench falls back to midpoint of p25/p75 for opt-priv 2025-26, 0.0 for blind-pub
    assert data.q_bench[1, 1] == pytest.approx(standardize_sat(1470.0))
    assert data.q_bench[2, 0] == pytest.approx(0.0)
    assert data.q_bench[2, 1] == pytest.approx(0.0)

    # pct_sub_mask only True for optional/flexible
    assert bool(data.pct_sub_mask[0, 0]) is False
    assert bool(data.pct_sub_mask[1, 0]) is True
    assert bool(data.pct_sub_mask[1, 1]) is True
    assert bool(data.pct_sub_mask[2, 0]) is False
    assert data.pct_sub_obs[1, 0] == pytest.approx(0.58)
    assert data.pct_sub_obs[1, 1] == pytest.approx(0.60)

    # Soft GPA report counts capped at 200 (weighted_recalculated scaled further)
    assert 0.0 < data.gpa_report_n[2, 0] <= 200.0
    assert 0.0 < data.gpa_report_n[1, 1] <= 100.0
    assert data.gpa_report_n[1, 0] == 0.0


def test_model_builds_and_prior_predictive_finite_for_all_policies() -> None:
    sc_df, nc_df, reg = _make_synthetic_inputs()
    data = prepare_model_data(sc_df, nc_df, reg)
    config = ModelConfig(n_quad=7, draws=40, tune=40, chains=2, random_seed=123)
    model = build_pymc_model(data, config)

    logps = model.point_logps()
    assert len(logps) > 0
    for name, val in logps.items():
        assert np.isfinite(float(val)), f"Non-finite initial point logp for {name}: {val}"

    # Verify required forces m=1 and blind ignores beta_test in likelihood (including potentials)
    blind_only_sc = sc_df[sc_df["slug"] == "blind-pub"].reset_index(drop=True)
    blind_only_reg = [r for r in reg if r.slug == "blind-pub"]
    blind_data = prepare_model_data(blind_only_sc, nc_df, blind_only_reg)
    blind_model = build_pymc_model(blind_data, config)
    init_pt = blind_model.initial_point()
    logp_fn = blind_model.compile_logp(vars=blind_model.observed_RVs + blind_model.potentials)
    base_ll = float(logp_fn(init_pt))
    shifted_pt = dict(init_pt)
    shifted_pt["beta_test_raw"] = init_pt["beta_test_raw"] + 2.5
    shifted_ll = float(logp_fn(shifted_pt))
    assert shifted_ll == pytest.approx(base_ll, abs=1e-10)

    # Required school forces m=1 so delta_miss does not affect its observed logp
    req_only_sc = sc_df[sc_df["slug"] == "req-priv"].reset_index(drop=True)
    req_only_reg = [r for r in reg if r.slug == "req-priv"]
    req_data = prepare_model_data(req_only_sc, nc_df, req_only_reg)
    req_model = build_pymc_model(req_data, config)
    req_pt = req_model.initial_point()
    req_logp_fn = req_model.compile_logp(vars=req_model.observed_RVs + req_model.potentials)
    req_base_ll = float(req_logp_fn(req_pt))
    req_shifted = dict(req_pt)
    req_shifted["delta_miss_raw"] = req_pt["delta_miss_raw"] + 2.5
    req_shifted_ll = float(req_logp_fn(req_shifted))
    assert req_shifted_ll == pytest.approx(req_base_ll, abs=1e-10)

    # Prior predictive finite across all observed RVs
    with model:
        pp = pm.sample_prior_predictive(draws=20, random_seed=123)
    for var_name in pp["prior_predictive"].data_vars:
        arr = np.asarray(pp["prior_predictive"][var_name])
        assert np.all(np.isfinite(arr)), f"Non-finite prior predictive for {var_name}"


def test_smoke_sample_3_synthetic_schools() -> None:
    sc_df, nc_df, reg = _make_synthetic_inputs()
    data = prepare_model_data(sc_df, nc_df, reg)
    config = ModelConfig(
        name="smoke_test",
        n_quad=7,
        draws=80,
        tune=80,
        chains=2,
        target_accept=0.85,
        random_seed=7,
    )
    model = build_pymc_model(data, config)
    dt, diagnostics = sample_model(model, config)

    # Verify xarray DataTree posterior contains all 14 canonical variables with exact shapes
    posterior = dt["posterior"]
    for var_name, spec in CANONICAL_VARS.items():
        assert var_name in posterior.data_vars, f"Missing canonical variable {var_name}"
        arr = posterior[var_name]
        assert arr.shape[:2] == (2, 80)
        if spec == "ST":
            assert arr.shape[2:] == (data.S, data.T)
        elif spec == "S":
            assert arr.shape[2:] == (data.S,)
        else:
            assert arr.shape[2:] == ()
        assert np.all(np.isfinite(np.asarray(arr))), f"Non-finite draws in {var_name}"

    assert diagnostics["config_name"] == "smoke_test"
    for key in (
        "max_rhat",
        "worst_rhat_var",
        "min_ess_bulk",
        "worst_ess_var",
        "n_divergences",
        "min_bfmi",
        "elapsed_seconds",
    ):
        assert key in diagnostics
    assert np.isfinite(diagnostics["max_rhat"])
    assert diagnostics["worst_rhat_var"] in posterior.data_vars
    assert np.isfinite(diagnostics["min_ess_bulk"])
    assert diagnostics["worst_ess_var"] in posterior.data_vars
    assert diagnostics["n_divergences"] >= 0
    assert np.isfinite(diagnostics["min_bfmi"])
    assert diagnostics["elapsed_seconds"] > 0.0


def test_prepare_model_data_real_processed_tables() -> None:
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    if not (processed / "school_cycles.parquet").exists():
        pytest.skip("Processed data tables not present")

    sc_df = pd.read_parquet(processed / "school_cycles.parquet")
    nc_df = pd.read_parquet(processed / "national_context.parquet")
    reg_df = pd.read_csv(processed / "schools_registry.csv")
    registry = [
        SchoolRegistryEntry(
            slug=str(r["slug"]),
            name=str(r["name"]),
            unitid=int(r["unitid"]),
            state=str(r["state"]),
            control=str(r["control"]),
            archetype=str(r["archetype"]),
            offers_ed=bool(r["offers_ed"]),
            offers_ea=bool(r["offers_ea"]),
            is_restrictive_ea=bool(r["is_restrictive_ea"]),
            announced_2026_27_test_policy=(
                None if pd.isna(r["announced_2026_27_test_policy"]) else str(r["announced_2026_27_test_policy"])
            ),
        )
        for _, r in reg_df.iterrows()
    ]

    data = prepare_model_data(sc_df, nc_df, registry)
    assert data.S == 15
    assert data.T == 3
    assert data.obs_mask.all()
    assert not data.gpa_band_mask[sc_df.groupby("slug")["c11_masked"].all().reindex(data.school_slugs).values].any()
    assert np.all(np.isfinite(data.prior_alpha_anchor))
    assert np.all(np.isfinite(data.prior_mu_test_anchor))
    assert np.all(np.isfinite(data.q_bench))
    assert np.all((data.c7_holistic_score >= 0.0) & (data.c7_holistic_score <= 1.0))
    ucla_idx = data.school_slugs.index("ucla")
    assert data.c7_holistic_score[ucla_idx] == pytest.approx(0.5)

    # UVA 2025-26 reports SAT=0.60 with ACT=NaN -> must be masked out of pct_sub_mask
    uva_idx = data.school_slugs.index("uva")
    y25_idx = data.cycle_years.index("2025-26")
    assert bool(data.pct_sub_mask[uva_idx, y25_idx]) is False

    # Dual-split school-cycles (UVA 2024-25/2025-26, Georgia Tech 2023-24) contribute ~1x trials
    bb_table = build_betabinomial_table(data)
    for slug, year in (("uva", "2024-25"), ("uva", "2025-26"), ("georgia-tech", "2023-24")):
        s_i = data.school_slugs.index(slug)
        t_i = data.cycle_years.index(year)
        flat_i = s_i * data.T + t_i
        sel = bb_table["bb_cells"] == flat_i
        assert np.allclose(bb_table["bb_lik_weight"][sel], 0.5)
        eff_n = float(np.sum(bb_table["bb_lik_weight"][sel] * bb_table["bb_n"][sel]))
        assert eff_n == pytest.approx(float(data.applied[s_i, t_i]), rel=0.01)

    model = build_pymc_model(data, ModelConfig(n_quad=7))
    for name, val in model.point_logps().items():
        assert np.isfinite(float(val)), f"Non-finite real-data initial logp for {name}: {val}"


def test_dual_split_effective_weight_is_1x_and_missing_act_is_masked() -> None:
    reg = [
        SchoolRegistryEntry(
            slug="dual-pub",
            name="Dual Split Public U",
            unitid=200001,
            state="VA",
            control="public",
            archetype="public_flagship",
            offers_ed=True,
            offers_ea=True,
            is_restrictive_ea=False,
            announced_2026_27_test_policy="optional",
        ),
        SchoolRegistryEntry(
            slug="single-priv",
            name="Single Split Private U",
            unitid=200002,
            state="MA",
            control="private",
            archetype="test_optional_ed_private",
            offers_ed=True,
            offers_ea=False,
            is_restrictive_ea=False,
            announced_2026_27_test_policy="optional",
        ),
    ]
    nc_df = pd.DataFrame(
        [
            {"UNITID": 200001, "ADM_RATE": 0.16, "SAT_AVG": 1480.0, "sat_total_50": 1480.0},
            {"UNITID": 200002, "ADM_RATE": 0.10, "SAT_AVG": 1520.0, "sat_total_50": 1520.0},
        ]
    )
    sc_df = pd.DataFrame(
        [
            {
                "slug": "dual-pub",
                "control": "public",
                "residency_applies": True,
                "cycle_year": "2025-26",
                "published": True,
                "applied": 10000,
                "admitted": 1600,
                "ed_applied": 1000,
                "ed_admitted": 260,
                "ea_applied": 6000,
                "ea_admitted": 1000,
                "residency_in_state_applied": 3000,
                "residency_in_state_admitted": 700,
                "residency_out_of_state_applied": 5500,
                "residency_out_of_state_admitted": 750,
                "residency_international_applied": 1500,
                "residency_international_admitted": 150,
                "pct_submitting_sat": 0.60,
                "pct_submitting_act": np.nan,  # missing ACT must mask pct_sub!
                "gpa_basis": "unknown",
                "c11_masked": True,
                "test_policy": "optional",
                "scorecard_adm_rate": 0.16,
                "scorecard_sat_50": 1480.0,
            },
            {
                "slug": "single-priv",
                "control": "private",
                "residency_applies": False,
                "cycle_year": "2025-26",
                "published": True,
                "applied": 10000,
                "admitted": 1000,
                "ed_applied": 2000,
                "ed_admitted": 400,
                "ea_applied": np.nan,
                "ea_admitted": np.nan,
                "residency_in_state_applied": np.nan,
                "residency_in_state_admitted": np.nan,
                "residency_out_of_state_applied": np.nan,
                "residency_out_of_state_admitted": np.nan,
                "residency_international_applied": np.nan,
                "residency_international_admitted": np.nan,
                "pct_submitting_sat": 0.45,
                "pct_submitting_act": 0.15,
                "gpa_basis": "unknown",
                "c11_masked": True,
                "test_policy": "optional",
                "scorecard_adm_rate": 0.10,
                "scorecard_sat_50": 1520.0,
            },
        ]
    )

    data = prepare_model_data(sc_df, nc_df, reg)
    assert bool(data.pct_sub_mask[0, 0]) is False
    assert bool(data.pct_sub_mask[1, 0]) is True
    assert data.pct_sub_obs[1, 0] == pytest.approx(0.60)

    table = build_betabinomial_table(data)
    dual_sel = table["bb_cells"] == 0
    single_sel = table["bb_cells"] == 1
    assert np.allclose(table["bb_lik_weight"][dual_sel], 0.5)
    assert np.allclose(table["bb_lik_weight"][single_sel], 1.0)
    assert float(np.sum(table["bb_lik_weight"][dual_sel] * table["bb_n"][dual_sel])) == pytest.approx(10000.0)
    assert float(np.sum(table["bb_lik_weight"][single_sel] * table["bb_n"][single_sel])) == pytest.approx(10000.0)


def test_pct_submitting_obs_matches_exact_bayes_rule() -> None:
    """Regression test: P(m=1|admit) must equal E[p_sub*p_m1] / E[p_sub*p_m1 + (1-p_sub)*p_m0]."""
    from scipy.special import expit, ndtr
    from scipy.stats import norm

    from college_odds.model.transforms import make_bivariate_quadrature

    reg = [
        SchoolRegistryEntry(
            slug="opt-only",
            name="Optional Only U",
            unitid=300001,
            state="NY",
            control="private",
            archetype="test_optional_ed_private",
            offers_ed=False,
            offers_ea=False,
            is_restrictive_ea=False,
            announced_2026_27_test_policy="optional",
        )
    ]
    nc_df = pd.DataFrame(
        [{"UNITID": 300001, "ADM_RATE": 0.14, "SAT_AVG": 1460.0, "sat_total_50": 1460.0}]
    )
    sc_df = pd.DataFrame(
        [
            {
                "slug": "opt-only",
                "control": "private",
                "residency_applies": False,
                "cycle_year": "2025-26",
                "published": True,
                "applied": 10000,
                "admitted": 1400,
                "sat_p25": 1400.0,
                "sat_p50": 1460.0,
                "sat_p75": 1520.0,
                "pct_submitting_sat": 0.40,
                "pct_submitting_act": 0.15,
                "gpa_basis": "unknown",
                "c11_masked": True,
                "test_policy": "optional",
                "scorecard_adm_rate": 0.14,
                "scorecard_sat_50": 1460.0,
            }
        ]
    )
    data = prepare_model_data(sc_df, nc_df, reg)
    cfg = ModelConfig(n_quad=7, rho_pool=0.55)
    model = build_pymc_model(data, cfg)

    pt_eval = dict(model.initial_point())
    # Force strongly negative delta_miss so p_m1 and p_m0 diverge sharply.
    pt_eval["delta_miss_raw"] = np.array([[-3.5]], dtype="float64")
    pt_eval["mu_miss"] = np.array(-0.15, dtype="float64")
    pt_eval["kappa0"] = np.array(0.20, dtype="float64")
    if "kappa1_interval__" in pt_eval:
        pt_eval["kappa1_interval__"] = np.array(0.0, dtype="float64")
    elif "kappa1_lowerbound__" in pt_eval:
        pt_eval["kappa1_lowerbound__"] = np.array(0.4, dtype="float64")

    # Extract deterministic values evaluated at pt_eval via value_vars replacement (no random draws).
    det_outs = model.replace_rvs_by_values(
        [
            model["alpha"],
            model["beta_gpa"],
            model["beta_test"],
            model["delta_miss"],
            model["sigma_h"],
            model["mu_gpa"],
            model["mu_test"],
            model["kappa0"],
            model["kappa1"],
        ]
    )
    det_fn = model.compile_fn(
        det_outs,
        inputs=model.value_vars,
        point_fn=True,
        on_unused_input="ignore",
    )
    alpha_v, bg_v, bt_v, dm_v, sh_v, mug_v, mut_v, k0_v, k1_v = det_fn(pt_eval)
    alpha_s = float(np.asarray(alpha_v)[0, 0])
    bg_s = float(np.asarray(bg_v)[0])
    bt_s = float(np.asarray(bt_v)[0])
    dm_s = float(np.asarray(dm_v)[0, 0])
    sh_s = float(np.asarray(sh_v)[0])
    mug_s = float(np.asarray(mug_v)[0])
    mut_s = float(np.asarray(mut_v)[0])
    k0_s = float(np.asarray(k0_v))
    k1_s = float(np.asarray(k1_v))
    assert dm_s < -0.9

    z1, z2, log_w = make_bivariate_quadrature(cfg.rho_pool, cfg.n_quad)
    w_q = np.exp(log_w)
    zg = mug_s + 0.60 * z1
    zt = mut_s + 0.60 * z2
    denom = float(np.sqrt(1.0 + sh_s * sh_s))
    p_sub = expit(k0_s + k1_s * (zt - float(data.q_bench[0, 0])))
    p_m1 = ndtr((alpha_s + bg_s * zg + bt_s * zt) / denom)
    p_m0 = ndtr((alpha_s + bg_s * zg + bt_s * mut_s + dm_s) / denom)
    p_node = p_sub * p_m1 + (1.0 - p_sub) * p_m0

    exact_bayes = float(np.sum(w_q * p_sub * p_m1) / np.sum(w_q * p_node))
    buggy_expr = float(np.sum(w_q * p_node * p_sub) / np.sum(w_q * p_node))
    assert abs(exact_bayes - buggy_expr) > 0.05

    obs_rv = model.named_vars["pct_submitting_obs"]
    logp_fn = model.compile_logp(vars=[obs_rv])
    actual_lp = float(logp_fn(pt_eval))
    expected_lp = float(norm.logpdf(0.55, loc=exact_bayes, scale=0.08))
    buggy_lp = float(norm.logpdf(0.55, loc=buggy_expr, scale=0.08))
    assert actual_lp == pytest.approx(expected_lp, abs=1e-8)
    assert abs(actual_lp - buggy_lp) > 0.5
