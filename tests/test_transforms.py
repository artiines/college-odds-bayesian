"""Tests for standardization, ACT->SAT concordance, quadrature grid, and UC GPA bridge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from college_odds.model.transforms import (
    ACT_TO_SAT_TABLE,
    REFERENCE_GPA_MEAN,
    REFERENCE_GPA_SD,
    REFERENCE_SAT_MEAN,
    REFERENCE_SAT_SD,
    act_to_sat,
    bridge_unweighted_to_uc_gpa,
    clamp_act,
    clamp_gpa,
    clamp_sat,
    make_bivariate_quadrature,
    standardize_gpa,
    standardize_sat,
    submission_prob_np,
)


def test_act_to_sat_concordance_anchors_and_monotonicity() -> None:
    assert set(ACT_TO_SAT_TABLE.keys()) == set(range(9, 37))
    assert act_to_sat(36) == pytest.approx(1590.0)
    assert act_to_sat(30) == pytest.approx(1370.0)
    assert act_to_sat(24) == pytest.approx(1180.0)

    scores = [act_to_sat(act) for act in range(12, 37)]
    assert all(earlier <= later for earlier, later in zip(scores, scores[1:]))

    # Fractional interpolation between adjacent ACT integers
    assert act_to_sat(35.5) == pytest.approx(1565.0)
    assert act_to_sat(24.5) == pytest.approx(1195.0)

    # Out-of-range inputs clamp cleanly into [400, 1600]
    low = act_to_sat(10)
    high = act_to_sat(40)
    below_table = act_to_sat(5)
    assert low == pytest.approx(630.0)
    assert high == pytest.approx(1590.0)
    assert below_table == pytest.approx(590.0)
    assert 400.0 <= below_table <= low <= high <= 1600.0


def test_clamp_gpa_and_sat_extremes_finite() -> None:
    assert clamp_gpa(0.0) == pytest.approx(2.0)
    assert clamp_gpa(4.5) == pytest.approx(4.0)
    assert clamp_gpa(3.55) == pytest.approx(3.55)

    assert clamp_sat(200.0) == pytest.approx(400.0)
    assert clamp_sat(1800.0) == pytest.approx(1600.0)
    assert clamp_sat(1050.0) == pytest.approx(1050.0)

    assert clamp_act(8.0) == pytest.approx(12.0)
    assert clamp_act(40.0) == pytest.approx(36.0)
    assert clamp_act(30.0) == pytest.approx(30.0)

    assert standardize_gpa(REFERENCE_GPA_MEAN) == pytest.approx(0.0)
    assert standardize_gpa(REFERENCE_GPA_MEAN + REFERENCE_GPA_SD) == pytest.approx(1.0)
    assert standardize_sat(REFERENCE_SAT_MEAN) == pytest.approx(0.0)
    assert standardize_sat(REFERENCE_SAT_MEAN + REFERENCE_SAT_SD) == pytest.approx(1.0)

    for fn in (clamp_gpa, clamp_sat, clamp_act, act_to_sat):
        with pytest.raises(ValueError):
            fn(float("nan"))
        with pytest.raises(ValueError):
            fn(float("inf"))


def test_bivariate_quadrature_matches_moments() -> None:
    for rho in (0.0, 0.5, 0.7):
        z1, z2, log_w = make_bivariate_quadrature(rho=rho, n_per_axis=11)
        assert z1.shape == (121,)
        assert z2.shape == (121,)
        assert log_w.shape == (121,)

        w = np.exp(log_w)
        assert np.sum(w) == pytest.approx(1.0, abs=1e-6)

        mean1 = float(np.sum(w * z1))
        mean2 = float(np.sum(w * z2))
        var1 = float(np.sum(w * (z1 - mean1) ** 2))
        var2 = float(np.sum(w * (z2 - mean2) ** 2))
        cov12 = float(np.sum(w * (z1 - mean1) * (z2 - mean2)))
        corr = cov12 / math.sqrt(var1 * var2)

        assert mean1 == pytest.approx(0.0, abs=1e-6)
        assert mean2 == pytest.approx(0.0, abs=1e-6)
        assert var1 == pytest.approx(1.0, abs=1e-4)
        assert var2 == pytest.approx(1.0, abs=1e-4)
        assert corr == pytest.approx(rho, abs=1e-4)

    with pytest.raises(ValueError):
        make_bivariate_quadrature(rho=1.0)
    with pytest.raises(ValueError):
        make_bivariate_quadrature(rho=-1.0)


def test_uc_gpa_bridge_respects_weighted_capped_ceiling() -> None:
    assert bridge_unweighted_to_uc_gpa(4.0, rigor_boost=0.40) == pytest.approx(4.30)
    assert bridge_unweighted_to_uc_gpa(4.0, rigor_boost=0.20) == pytest.approx(4.20)
    assert bridge_unweighted_to_uc_gpa(3.8, rigor_boost=-0.25) == pytest.approx(3.80)
    assert bridge_unweighted_to_uc_gpa(1.5, rigor_boost=0.30) == pytest.approx(2.30)


def test_strategic_submission_prob_increases_with_score() -> None:
    z_grid = np.linspace(-3.0, 3.0, 25)
    probs = submission_prob_np(z_grid, q_bench=0.5, kappa0=0.2, kappa1=1.8)
    assert probs.shape == z_grid.shape
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.all(np.diff(probs) > 0.0)
