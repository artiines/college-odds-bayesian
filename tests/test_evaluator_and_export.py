"""Tests for vectorized NumPy evaluator, counterfactuals, and compact web JSON exporter."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from college_odds.data.schemas import SchoolRegistryEntry
from college_odds.inference.evaluator import (
    ApplicantProfile,
    PosteriorSummary,
    evaluate_counterfactuals,
    evaluate_profile,
    evaluate_school,
)
from college_odds.inference.exporter import (
    build_school_metadata,
    export_web_artifacts,
)
from college_odds.model.latent_index import CANONICAL_POSTERIOR_VARS, PreparedModelData


def _make_mock_draws(D: int = 300, S: int = 5, T: int = 3, seed: int = 7) -> dict[str, np.ndarray]:
    """Create realistic posterior draws across 5 diverse school archetypes."""
    rng = np.random.default_rng(seed)
    # School indices:
    # 0: req-priv (private, required, ED=True, EA=False)
    # 1: opt-priv-ed (private, optional, ED=True, EA=False)
    # 2: opt-priv-ea-unrep (private, optional->required 2026-27, ED=False, EA=True pooled_unreported)
    # 3: blind-uc (public CA, blind, ED=False, EA=False)
    # 4: opt-pub-flagship (public VA, optional, ED=True, EA=True reported)
    alpha_base = np.array([-2.1, -1.8, -1.9, -1.5, -1.3], dtype=float)
    alpha = (
        alpha_base[None, :, None]
        + rng.normal(0.0, 0.12, size=(D, S, T))
    )
    beta_gpa = np.clip(0.95 + rng.normal(0.0, 0.08, size=(D, S)), 0.3, 2.0)
    beta_test = np.clip(0.75 + rng.normal(0.0, 0.07, size=(D, S)), 0.2, 2.0)

    gamma_ea = np.zeros((D, S), dtype=float)
    gamma_ea[:, 2] = rng.normal(0.18, 0.22, size=D)  # pooled unreported -> wide uncertainty
    gamma_ea[:, 4] = rng.normal(0.20, 0.05, size=D)  # reported -> tighter

    gamma_ed = np.zeros((D, S), dtype=float)
    gamma_ed[:, 0] = rng.normal(0.55, 0.06, size=D)
    gamma_ed[:, 1] = rng.normal(0.50, 0.06, size=D)
    gamma_ed[:, 4] = rng.normal(0.45, 0.06, size=D)

    rho_oos = np.zeros((D, S), dtype=float)
    rho_oos[:, 3] = rng.normal(-0.45, 0.05, size=D)
    rho_oos[:, 4] = rng.normal(-0.55, 0.05, size=D)

    rho_intl = np.zeros((D, S), dtype=float)
    rho_intl[:, 3] = rng.normal(-0.70, 0.07, size=D)
    rho_intl[:, 4] = rng.normal(-0.65, 0.07, size=D)

    delta_miss = rng.normal(-0.18, 0.08, size=(D, S, T))
    sigma_h = np.clip(0.75 + rng.normal(0.0, 0.05, size=(D, S)), 0.3, 1.5)
    sigma_drift = np.clip(0.12 + np.abs(rng.normal(0.0, 0.03, size=D)), 0.02, 0.35)
    kappa0 = rng.normal(0.30, 0.08, size=D)
    kappa1 = np.clip(1.50 + rng.normal(0.0, 0.15, size=D), 0.3, 3.0)
    mu_gpa = np.full((D, S), 0.60) + rng.normal(0.0, 0.04, size=(D, S))
    mu_test = np.full((D, S), 1.40) + rng.normal(0.0, 0.04, size=(D, S))
    mu_test[:, 3] = rng.normal(0.0, 0.4, size=D)  # blind school unobserved mu_test

    return {
        "alpha": alpha,
        "beta_gpa": beta_gpa,
        "beta_test": beta_test,
        "gamma_ea": gamma_ea,
        "gamma_ed": gamma_ed,
        "rho_oos": rho_oos,
        "rho_intl": rho_intl,
        "delta_miss": delta_miss,
        "sigma_h": sigma_h,
        "sigma_drift": sigma_drift,
        "kappa0": kappa0,
        "kappa1": kappa1,
        "mu_gpa": mu_gpa,
        "mu_test": mu_test,
    }


def _make_mock_school_meta() -> list[dict]:
    cycle_years = ["2023-24", "2024-25", "2025-26"]
    return [
        {
            "slug": "req-priv",
            "name": "Required Private U",
            "state": "MA",
            "control": "private",
            "archetype": "test_required_private",
            "offers_ed": True,
            "offers_ea": False,
            "is_restrictive_ea": False,
            "announced_2026_27_test_policy": "required",
            "latest_verified_cycle": "2025-26",
            "cycle_years": cycle_years,
            "cycles": {
                y: {
                    "published": True,
                    "test_policy": "required",
                    "ea_reporting_status": "not_offered",
                    "gpa_basis": "unknown",
                    "c11_masked": True,
                    "source_url": "https://example.edu/cds",
                }
                for y in cycle_years
            },
        },
        {
            "slug": "opt-priv-ed",
            "name": "Optional Private ED U",
            "state": "NY",
            "control": "private",
            "archetype": "test_optional_ed_private",
            "offers_ed": True,
            "offers_ea": False,
            "is_restrictive_ea": False,
            "announced_2026_27_test_policy": "optional",
            "latest_verified_cycle": "2025-26",
            "cycle_years": cycle_years,
            "cycles": {
                y: {
                    "published": True,
                    "test_policy": "optional",
                    "ea_reporting_status": "not_offered",
                    "gpa_basis": "unweighted_4.0",
                    "c11_masked": False,
                    "source_url": "https://example.edu/cds",
                }
                for y in cycle_years
            },
        },
        {
            "slug": "opt-priv-ea-unrep",
            "name": "Optional Private Unreported EA",
            "state": "CA",
            "control": "private",
            "archetype": "test_optional_rea_private",
            "offers_ed": False,
            "offers_ea": True,
            "is_restrictive_ea": True,
            "announced_2026_27_test_policy": "required",
            "latest_verified_cycle": "2025-26",
            "cycle_years": cycle_years,
            "cycles": {
                y: {
                    "published": True,
                    "test_policy": "optional",
                    "ea_reporting_status": "pooled_unreported",
                    "gpa_basis": "truncated_4.0",
                    "c11_masked": False,
                    "source_url": "https://example.edu/cds",
                }
                for y in cycle_years
            },
        },
        {
            "slug": "blind-uc",
            "name": "Blind Public UC",
            "state": "CA",
            "control": "public",
            "archetype": "test_blind_uc",
            "offers_ed": False,
            "offers_ea": False,
            "is_restrictive_ea": False,
            "announced_2026_27_test_policy": "blind",
            "latest_verified_cycle": "2025-26",
            "cycle_years": cycle_years,
            "cycles": {
                y: {
                    "published": True,
                    "test_policy": "blind",
                    "ea_reporting_status": "not_offered",
                    "gpa_basis": "unweighted_4.0",
                    "c11_masked": False,
                    "source_url": "https://example.edu/cds",
                }
                for y in cycle_years
            },
        },
        {
            "slug": "opt-pub-flagship",
            "name": "Optional Public Flagship",
            "state": "VA",
            "control": "public",
            "archetype": "public_flagship",
            "offers_ed": True,
            "offers_ea": True,
            "is_restrictive_ea": False,
            "announced_2026_27_test_policy": "optional",
            "latest_verified_cycle": "2025-26",
            "cycle_years": cycle_years,
            "cycles": {
                y: {
                    "published": True,
                    "test_policy": "optional",
                    "ea_reporting_status": "reported",
                    "gpa_basis": "unknown",
                    "c11_masked": True,
                    "source_url": "https://example.edu/cds",
                }
                for y in cycle_years
            },
        },
    ]


def test_higher_gpa_never_decreases_median_probability() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    gpas = [2.6, 3.1, 3.5, 3.85, 4.0]
    for s_idx, school in enumerate(meta):
        medians = [
            evaluate_school(
                draws,
                s_idx,
                school,
                ApplicantProfile(gpa=g, sat=1450.0, round="RD", home_state="CA"),
            ).p_q50
            for g in gpas
        ]
        for low, high in zip(medians, medians[1:]):
            assert high >= low - 1e-12


def test_extreme_inputs_clamp_and_produce_ordered_quantiles() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    extremes = [
        ApplicantProfile(gpa=0.0, sat=200.0, round="RD", home_state="CA"),
        ApplicantProfile(gpa=4.5, sat=1800.0, round="RD", home_state="CA"),
        ApplicantProfile(gpa=2.0, act=8.0, round="ED", home_state="VA"),
        ApplicantProfile(gpa=4.0, act=40.0, round="EA_or_REA", home_state="NY"),
        ApplicantProfile(gpa=3.7, sat=None, act=None, round="RD", home_state="CA"),
    ]
    for prof in extremes:
        summaries = evaluate_profile(draws, meta, prof)
        assert len(summaries) == len(meta)
        for res in summaries:
            assert isinstance(res, PosteriorSummary)
            qs = [res.p_q05, res.p_q25, res.p_q50, res.p_q75, res.p_q95]
            assert all(np.isfinite(q) for q in qs)
            assert 0.0 <= qs[0] <= qs[1] <= qs[2] <= qs[3] <= qs[4] <= 1.0
            assert res.p_reach + res.p_target + res.p_safety == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(ValueError):
        evaluate_school(draws, 0, meta[0], ApplicantProfile(gpa=float("nan")))


def test_test_blind_ignores_score_and_disables_submit_counterfactual() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    blind_idx = 3

    res_high = evaluate_school(
        draws,
        blind_idx,
        meta[blind_idx],
        ApplicantProfile(gpa=3.8, sat=1600.0, home_state="CA"),
    )
    res_low = evaluate_school(
        draws,
        blind_idx,
        meta[blind_idx],
        ApplicantProfile(gpa=3.8, sat=800.0, home_state="CA"),
    )
    res_none = evaluate_school(
        draws,
        blind_idx,
        meta[blind_idx],
        ApplicantProfile(gpa=3.8, sat=None, home_state="CA"),
    )

    assert res_high.score_submitted is False
    assert res_high.p_q50 == pytest.approx(res_low.p_q50, abs=1e-12)
    assert res_high.p_q50 == pytest.approx(res_none.p_q50, abs=1e-12)
    assert res_high.p_q05 == pytest.approx(res_none.p_q05, abs=1e-12)
    assert res_high.p_q95 == pytest.approx(res_none.p_q95, abs=1e-12)

    cf = evaluate_counterfactuals(
        draws,
        blind_idx,
        meta[blind_idx],
        ApplicantProfile(gpa=3.8, sat=1550.0, home_state="CA"),
    )
    assert cf["submit_vs_omit"]["enabled"] is False
    assert "blind" in cf["submit_vs_omit"]["reason"].lower()


def test_test_required_disables_omit_counterfactual() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    req_idx = 0

    cf = evaluate_counterfactuals(
        draws,
        req_idx,
        meta[req_idx],
        ApplicantProfile(gpa=3.9, sat=1520.0, home_state="MA"),
    )
    assert cf["submit_vs_omit"]["enabled"] is False
    assert "required" in cf["submit_vs_omit"]["reason"].lower()

    # Missing score on required school marks badge cleanly and never applies delta_miss
    res_missing = evaluate_school(
        draws,
        req_idx,
        meta[req_idx],
        ApplicantProfile(gpa=3.9, sat=None, act=None, home_state="MA"),
    )
    assert "test_required_missing_score" in res_missing.badges

    # Forecast 2026-27 swaps announced_2026_27_test_policy (opt-priv-ea-unrep switches optional -> required)
    cf_forecast = evaluate_counterfactuals(
        draws,
        2,
        meta[2],
        ApplicantProfile(gpa=3.9, sat=1520.0, cycle="2026-27_forecast"),
    )
    assert cf_forecast["submit_vs_omit"]["enabled"] is False


def test_ed_absent_public_marks_unsupported_without_keyerror() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    blind_idx = 3  # offers_ed=False

    res_ed = evaluate_school(
        draws,
        blind_idx,
        meta[blind_idx],
        ApplicantProfile(gpa=3.9, round="ED", home_state="CA"),
    )
    res_rd = evaluate_school(
        draws,
        blind_idx,
        meta[blind_idx],
        ApplicantProfile(gpa=3.9, round="RD", home_state="CA"),
    )
    assert res_ed.round_supported is False
    assert "ed_not_offered" in res_ed.badges
    assert res_ed.p_q50 == pytest.approx(res_rd.p_q50, abs=1e-12)

    cf = evaluate_counterfactuals(
        draws,
        blind_idx,
        meta[blind_idx],
        ApplicantProfile(gpa=3.9, round="RD", home_state="CA"),
    )
    assert cf["ed_vs_rd"]["enabled"] is False


def test_unreported_ea_sets_pooled_badge_and_wider_ci_than_rd() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    unrep_idx = 2  # offers_ea=True, ea_reporting_status="pooled_unreported"

    res_ea = evaluate_school(
        draws,
        unrep_idx,
        meta[unrep_idx],
        ApplicantProfile(gpa=3.85, sat=1480.0, round="EA_or_REA"),
    )
    res_rd = evaluate_school(
        draws,
        unrep_idx,
        meta[unrep_idx],
        ApplicantProfile(gpa=3.85, sat=1480.0, round="RD"),
    )
    assert res_ea.round_supported is True
    assert res_ea.ea_pooled_unreported is True
    assert "ea_pooled_unreported" in res_ea.badges
    assert (res_ea.p_q95 - res_ea.p_q05) > (res_rd.p_q95 - res_rd.p_q05)


def test_home_state_flips_public_residency_leaves_private_unchanged() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    priv_idx = 1  # NY private
    pub_idx = 4   # VA public

    priv_va = evaluate_school(draws, priv_idx, meta[priv_idx], ApplicantProfile(gpa=3.8, sat=1450.0, home_state="VA"))
    priv_ny = evaluate_school(draws, priv_idx, meta[priv_idx], ApplicantProfile(gpa=3.8, sat=1450.0, home_state="NY"))
    assert priv_va.residency_used == "neutral_private"
    assert priv_ny.residency_used == "neutral_private"
    assert priv_va.p_q50 == pytest.approx(priv_ny.p_q50, abs=1e-12)

    pub_va = evaluate_school(draws, pub_idx, meta[pub_idx], ApplicantProfile(gpa=3.8, sat=1450.0, home_state="va"))
    pub_ca = evaluate_school(draws, pub_idx, meta[pub_idx], ApplicantProfile(gpa=3.8, sat=1450.0, home_state="CA"))
    pub_intl = evaluate_school(
        draws, pub_idx, meta[pub_idx], ApplicantProfile(gpa=3.8, sat=1450.0, home_state="CA", is_international=True)
    )
    assert pub_va.residency_used == "in_state"
    assert pub_ca.residency_used == "out_of_state"
    assert pub_intl.residency_used == "international"
    assert pub_va.p_q50 > pub_ca.p_q50
    assert pub_va.p_q50 > pub_intl.p_q50


def test_sigma_h_multiplier_moves_extremes_toward_half() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()

    # Low-GPA profile (well below 50% admit probability): larger sigma_h raises prob toward 0.5
    low_tight = evaluate_school(
        draws, 0, meta[0], ApplicantProfile(gpa=2.2, sat=900.0, sigma_h_multiplier=0.4)
    )
    low_wide = evaluate_school(
        draws, 0, meta[0], ApplicantProfile(gpa=2.2, sat=900.0, sigma_h_multiplier=2.5)
    )
    assert low_tight.p_q50 < low_wide.p_q50 < 0.5

    # High-GPA/SAT profile at high-admit-rate public (above 50%): larger sigma_h lowers prob toward 0.5
    draws_easy = _make_mock_draws()
    draws_easy["alpha"][:, 4, :] = 1.2  # >50% admit rate for strong applicant
    high_tight = evaluate_school(
        draws_easy, 4, meta[4], ApplicantProfile(gpa=4.0, sat=1580.0, home_state="VA", sigma_h_multiplier=0.4)
    )
    high_wide = evaluate_school(
        draws_easy, 4, meta[4], ApplicantProfile(gpa=4.0, sat=1580.0, home_state="VA", sigma_h_multiplier=2.5)
    )
    assert high_tight.p_q50 > high_wide.p_q50 > 0.5


def test_forecast_2026_27_has_wider_interval_than_latest_fitted_cycle() -> None:
    draws = _make_mock_draws()
    meta = _make_mock_school_meta()
    # School 1 keeps optional policy in 2026-27 so only drift changes interval width
    latest = evaluate_school(
        draws, 1, meta[1], ApplicantProfile(gpa=3.85, sat=1480.0, cycle="latest")
    )
    forecast = evaluate_school(
        draws, 1, meta[1], ApplicantProfile(gpa=3.85, sat=1480.0, cycle="2026-27_forecast")
    )
    assert latest.is_forecast is False
    assert forecast.is_forecast is True
    assert forecast.cycle_used == "2026-27_forecast"
    assert (forecast.p_q95 - forecast.p_q05) > (latest.p_q95 - latest.p_q05)


def test_export_web_artifacts_payload_under_2mb_gzipped(tmp_path: Path) -> None:
    # Build realistic 15-school x 3-cycle mock posterior DataTrees for all 9 OAT configs
    S, T = 15, 3
    chains, draws_per_chain = 2, 200
    rng = np.random.default_rng(101)
    config_names = [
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

    idata_by_config = {}
    for idx, cname in enumerate(config_names):
        posterior_dict = {}
        for var in CANONICAL_POSTERIOR_VARS:
            if var in ("alpha", "delta_miss"):
                shape = (chains, draws_per_chain, S, T)
            elif var in ("sigma_drift", "kappa0", "kappa1"):
                shape = (chains, draws_per_chain)
            else:
                shape = (chains, draws_per_chain, S)
            arr = rng.normal(0.0 if var != "beta_gpa" else 1.0, 0.25, size=shape)
            if var in ("gamma_ed", "gamma_ea", "rho_oos", "rho_intl"):
                arr[..., 5:] = 0.0  # realistic structural sparsity
            if var in ("sigma_h", "sigma_drift", "kappa1", "beta_gpa", "beta_test"):
                arr = np.abs(arr) + 0.1
            posterior_dict[var] = SimpleNamespace(values=arr)
        idata_by_config[cname] = {"posterior": posterior_dict}

    cycle_years = ["2023-24", "2024-25", "2025-26"]
    base_meta = _make_mock_school_meta()
    school_meta = []
    for s in range(S):
        tmpl = dict(base_meta[s % len(base_meta)])
        tmpl["slug"] = f"school-{s:02d}"
        tmpl["name"] = f"School {s:02d}"
        tmpl["cycles"] = {y: dict(v) for y, v in tmpl["cycles"].items()}
        school_meta.append(tmpl)

    mock_data = SimpleNamespace(
        school_slugs=[m["slug"] for m in school_meta],
        cycle_years=cycle_years,
        S=S,
        T=T,
    )

    out_dir = tmp_path / "web_data"
    report = export_web_artifacts(
        idata_by_config=idata_by_config,
        data=mock_data,
        school_meta=school_meta,
        out_dir=out_dir,
        n_draws_web=400,
        decimals=4,
    )

    expected_files = {
        "constants.json",
        "schools.json",
        "draws_baseline.json",
        "parity_fixtures.json",
        *(f"draws_oat_{c}.json" for c in config_names if c != "baseline"),
    }
    assert expected_files.issubset({p.name for p in out_dir.iterdir()})

    total_gz = 0
    for p in out_dir.glob("*.json"):
        total_gz += len(gzip.compress(p.read_bytes(), compresslevel=9))
    assert total_gz < 2 * 1024 * 1024
    assert report["total_gzip_bytes"] == total_gz

    # Verify parity_fixtures.json agrees with Python evaluator on exported draws_baseline.json
    constants = json.loads((out_dir / "constants.json").read_text(encoding="utf-8"))
    schools = json.loads((out_dir / "schools.json").read_text(encoding="utf-8"))
    baseline_json = json.loads((out_dir / "draws_baseline.json").read_text(encoding="utf-8"))
    parity_json = json.loads((out_dir / "parity_fixtures.json").read_text(encoding="utf-8"))

    draws_np = {k: np.asarray(v, dtype=float) for k, v in baseline_json.items()}
    z_drift = np.asarray(constants["z_drift"], dtype=float)
    assert len(z_drift) == 400
    assert len(parity_json["fixtures"]) >= 12

    school_idx_by_slug = {m["slug"]: i for i, m in enumerate(schools)}
    for fx in parity_json["fixtures"]:
        prof = ApplicantProfile(**fx["profile"])
        s_idx = school_idx_by_slug[fx["school_slug"]]
        summary = evaluate_school(draws_np, s_idx, schools[s_idx], prof, z_drift=z_drift)
        for field in ("p_q05", "p_q25", "p_q50", "p_q75", "p_q95", "p_reach", "p_target", "p_safety"):
            assert getattr(summary, field) == pytest.approx(fx["expected"][field], abs=1e-7)
