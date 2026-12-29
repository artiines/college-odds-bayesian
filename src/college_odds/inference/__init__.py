"""Vectorized NumPy posterior evaluation and compact web JSON export."""

from college_odds.inference.evaluator import (
    REACH_THRESHOLD,
    SIGMA_H_MAX,
    SIGMA_H_MIN,
    TARGET_THRESHOLD,
    Z_DRIFT_SEED,
    ApplicantProfile,
    PosteriorSummary,
    deterministic_z_drift,
    evaluate_counterfactuals,
    evaluate_profile,
    evaluate_school,
)
from college_odds.inference.exporter import (
    build_school_metadata,
    export_web_artifacts,
    extract_posterior_draws,
    generate_parity_fixtures,
    quantize_draws_for_json,
    thin_draws,
)

__all__ = [
    "ApplicantProfile",
    "PosteriorSummary",
    "REACH_THRESHOLD",
    "SIGMA_H_MAX",
    "SIGMA_H_MIN",
    "TARGET_THRESHOLD",
    "Z_DRIFT_SEED",
    "build_school_metadata",
    "deterministic_z_drift",
    "evaluate_counterfactuals",
    "evaluate_profile",
    "evaluate_school",
    "export_web_artifacts",
    "extract_posterior_draws",
    "generate_parity_fixtures",
    "quantize_draws_for_json",
    "thin_draws",
]
