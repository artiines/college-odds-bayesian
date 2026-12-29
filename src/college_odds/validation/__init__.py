"""Validation utilities for synthetic recovery, CDS PPCs, backtests, and UC calibration."""

__all__ = [
    "TRACKED_RECOVERY_VARS",
    "compute_cds_ppcs",
    "compute_recovery_metrics",
    "evaluate_uc_validation",
    "run_loo_year_backtest",
    "run_synthetic_recovery",
    "simulate_synthetic_cohort",
    "simulate_synthetic_records",
]


def __getattr__(name: str):
    if name in (
        "TRACKED_RECOVERY_VARS",
        "compute_recovery_metrics",
        "run_synthetic_recovery",
        "simulate_synthetic_cohort",
        "simulate_synthetic_records",
    ):
        from college_odds.validation import synthetic

        return getattr(synthetic, name)
    if name == "compute_cds_ppcs":
        from college_odds.validation import ppc

        return getattr(ppc, name)
    if name == "run_loo_year_backtest":
        from college_odds.validation import backtest

        return getattr(backtest, name)
    if name == "evaluate_uc_validation":
        from college_odds.validation import uc_validation

        return getattr(uc_validation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
