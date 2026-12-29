"""Validation utilities for synthetic recovery and out-of-sample checks."""

__all__ = [
    "TRACKED_RECOVERY_VARS",
    "compute_recovery_metrics",
    "run_synthetic_recovery",
    "simulate_synthetic_cohort",
    "simulate_synthetic_records",
]


def __getattr__(name: str):
    if name in __all__:
        from college_odds.validation import synthetic

        return getattr(synthetic, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

