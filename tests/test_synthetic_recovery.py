"""Tests for synthetic cohort generation and ground-truth recovery metrics."""

from __future__ import annotations

import numpy as np
import pytest

from college_odds.model.latent_index import (
    CANONICAL_POSTERIOR_VARS,
    GPA_BASIS_TO_CODE,
    POLICY_TO_CODE,
    PreparedModelData,
)
from college_odds.validation.synthetic import (
    TRACKED_RECOVERY_VARS,
    compute_recovery_metrics,
    simulate_synthetic_cohort,
    simulate_synthetic_records,
)


def test_simulator_creates_upward_sat_selection_bias_under_test_optional() -> None:
    data, truth, sim_stats = simulate_synthetic_records(
        n_schools=15,
        n_cycles=3,
        n_applicants_per_school=12000,
        seed=123,
    )

    assert isinstance(data, PreparedModelData)
    assert set(truth.keys()) == set(CANONICAL_POSTERIOR_VARS)

    # Every optional school-cycle must show positive strategic SAT selection among admits.
    opt_rows = [
        row for row in sim_stats["cell_summaries"] if row["test_policy"] == "optional"
    ]
    assert len(opt_rows) >= 10
    for row in opt_rows:
        assert row["n_admitted_submitters"] > 0
        assert row["n_admitted"] > row["n_admitted_submitters"]
        assert row["mean_sat_admitted_submitters"] > row["mean_sat_admitted_all"], (
            f"Expected upward SAT selection bias at {row['slug']} {row['cycle_year']}, "
            f"got submitters={row['mean_sat_admitted_submitters']:.1f} vs "
            f"all={row['mean_sat_admitted_all']:.1f}"
        )

    # Average selection gap across optional cells should be substantial (> 15 SAT points).
    gaps = [
        row["mean_sat_admitted_submitters"] - row["mean_sat_admitted_all"]
        for row in opt_rows
    ]
    assert float(np.mean(gaps)) > 15.0

    # Also verify public wrapper returns matching (data, truth) tuple.
    wrapped_data, wrapped_truth = simulate_synthetic_cohort(
        n_schools=15,
        n_cycles=3,
        n_applicants_per_school=12000,
        seed=123,
    )
    assert wrapped_data.school_slugs == data.school_slugs
    assert np.allclose(wrapped_truth["alpha"], truth["alpha"])
    assert np.allclose(wrapped_truth["mu_test"], truth["mu_test"])


def test_simulator_injects_missing_c11_and_mixed_gpa_basis() -> None:
    data, truth, sim_stats = simulate_synthetic_records(
        n_schools=15,
        n_cycles=3,
        n_applicants_per_school=6000,
        seed=123,
    )

    present_bases = set(np.unique(data.gpa_basis_code).tolist())
    assert present_bases == {
        GPA_BASIS_TO_CODE["unweighted_4.0"],
        GPA_BASIS_TO_CODE["truncated_4.0"],
        GPA_BASIS_TO_CODE["weighted_recalculated"],
        GPA_BASIS_TO_CODE["unknown"],
    }

    # Unknown GPA basis cells must be strictly masked out of the C11 likelihood.
    unknown_mask = data.gpa_basis_code == GPA_BASIS_TO_CODE["unknown"]
    assert unknown_mask.any()
    assert not data.gpa_band_mask[unknown_mask].any()

    # Non-unknown missing C11 cells should also be present to mirror real reporting gaps.
    assert ((~unknown_mask) & (~data.gpa_band_mask)).any()

    # At least one school switches optional -> required across cycles.
    has_switcher = any(
        POLICY_TO_CODE["optional"] in data.policy_code[s]
        and POLICY_TO_CODE["required"] in data.policy_code[s]
        for s in range(data.S)
    )
    assert has_switcher

    # Blind schools must have zero submitted scores in both raw cohort and PreparedModelData.
    blind_rows = [
        row for row in sim_stats["cell_summaries"] if row["test_policy"] == "blind"
    ]
    assert len(blind_rows) >= 2
    for row in blind_rows:
        assert row["n_submitted"] == 0
        assert row["n_admitted_submitters"] == 0

    blind_mask = data.policy_code == POLICY_TO_CODE["blind"]
    assert not data.sat_p25_mask[blind_mask].any()
    assert not data.sat_p50_mask[blind_mask].any()
    assert not data.sat_p75_mask[blind_mask].any()
    assert not data.pct_sub_mask[blind_mask].any()
    assert np.all(data.pct_sub_obs[blind_mask] == 0.0)

    # Public schools exist with both observed and missing residency cells.
    assert data.is_public.any()
    assert data.res_in_obs_mask[data.is_public].any()
    assert (~data.res_in_obs_mask[data.is_public]).any()

    # All 14 canonical truth shapes match PreparedModelData dimensions.
    assert truth["alpha"].shape == (data.S, data.T)
    assert truth["delta_miss"].shape == (data.S, data.T)
    assert truth["beta_gpa"].shape == (data.S,)
    assert truth["beta_test"].shape == (data.S,)
    assert truth["mu_gpa"].shape == (data.S,)
    assert truth["mu_test"].shape == (data.S,)
    assert truth["sigma_drift"].shape == ()
    assert truth["kappa0"].shape == ()
    assert truth["kappa1"].shape == ()


def test_recovery_metric_calculator_coverage_and_bias() -> None:
    # Exact deterministic draws: linspace(0, 10, 101) has mean=5, q05=0.5, q25=2.5, q75=7.5, q95=9.5.
    base = np.linspace(0.0, 10.0, 101)
    posterior_draws = {
        "alpha": np.stack([base, base + 10.0], axis=1),  # means: [5.0, 15.0]
        "beta_gpa": np.stack([base], axis=1),  # mean: [5.0]
        "beta_test": np.stack([base], axis=1),  # mean: [5.0]
        "gamma_ed": np.stack([base], axis=1),  # mean: [5.0]
        "rho_oos": np.stack([base], axis=1),  # mean: [5.0]
        "mu_test": np.stack([base], axis=1),  # mean: [5.0]
        "kappa1": base,  # scalar, mean: 5.0
    }
    truth = {
        # alpha[0]=5.0 (err=0, in 50 & 90), alpha[1]=18.0 (err=-3, in 90 only: [10.5, 19.5], not [12.5, 17.5])
        "alpha": np.array([5.0, 18.0]),
        # beta_gpa[0]=1.0 (err=+4, in 90 [0.5, 9.5], outside 50 [2.5, 7.5])
        "beta_gpa": np.array([1.0]),
        # beta_test[0]=10.0 (err=-5, outside 50 & 90)
        "beta_test": np.array([10.0]),
        # gamma_ed[0]=5.0 (err=0, in 50 & 90)
        "gamma_ed": np.array([5.0]),
        # rho_oos[0]=7.0 (err=-2, in 50 & 90)
        "rho_oos": np.array([7.0]),
        # mu_test[0]=0.0 (err=+5, outside 50 & 90)
        "mu_test": np.array([0.0]),
        # kappa1=5.0 (err=0, in 50 & 90)
        "kappa1": np.array(5.0),
    }

    metrics = compute_recovery_metrics(posterior_draws, truth)
    assert set(metrics["per_parameter"].keys()) == set(TRACKED_RECOVERY_VARS)

    alpha_m = metrics["per_parameter"]["alpha"]
    assert alpha_m["n_params"] == 2
    assert alpha_m["bias"] == pytest.approx(-1.5)
    assert alpha_m["mae"] == pytest.approx(1.5)
    assert alpha_m["rmse"] == pytest.approx(np.sqrt(4.5))
    assert alpha_m["coverage_50"] == pytest.approx(0.5)
    assert alpha_m["coverage_90"] == pytest.approx(1.0)

    kappa_m = metrics["per_parameter"]["kappa1"]
    assert kappa_m["n_params"] == 1
    assert kappa_m["bias"] == pytest.approx(0.0)
    assert kappa_m["coverage_50"] == pytest.approx(1.0)
    assert kappa_m["coverage_90"] == pytest.approx(1.0)

    # Pooled across 8 total entries:
    # errors = [0, -3, +4, -5, 0, -2, +5, 0] -> sum=-1, abs_sum=19, sq_sum=79
    # in_50 = [1, 0, 0, 0, 1, 1, 0, 1] -> 4/8 = 0.5
    # in_90 = [1, 1, 1, 0, 1, 1, 0, 1] -> 6/8 = 0.75
    overall = metrics["overall"]
    assert overall["n_params"] == 8
    assert overall["bias"] == pytest.approx(-1.0 / 8.0)
    assert overall["mae"] == pytest.approx(19.0 / 8.0)
    assert overall["rmse"] == pytest.approx(np.sqrt(79.0 / 8.0))
    assert overall["coverage_50"] == pytest.approx(0.5)
    assert overall["coverage_90"] == pytest.approx(0.75)

    # Shape mismatch must raise ValueError.
    bad_truth = dict(truth)
    bad_truth["kappa1"] = np.array([5.0, 6.0])
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_recovery_metrics(posterior_draws, bad_truth)
