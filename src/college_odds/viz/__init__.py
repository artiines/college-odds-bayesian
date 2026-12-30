"""Publication-grade Matplotlib visualization helpers for companion notebooks and report."""

from college_odds.viz.figures import (
    PALETTE,
    apply_editorial_style,
    compute_oat_anchor_summaries,
    plot_backtest_calibration,
    plot_generative_dag,
    plot_missingness_and_gpa_basis,
    plot_oat_sensitivity,
    plot_posterior_forest,
    plot_ppc_residuals,
    plot_sigma_h_demo,
    plot_synthetic_recovery,
    plot_test_policy_timeline,
    plot_uc_calibration,
)

__all__ = [
    "PALETTE",
    "apply_editorial_style",
    "compute_oat_anchor_summaries",
    "plot_backtest_calibration",
    "plot_generative_dag",
    "plot_missingness_and_gpa_basis",
    "plot_oat_sensitivity",
    "plot_posterior_forest",
    "plot_ppc_residuals",
    "plot_sigma_h_demo",
    "plot_synthetic_recovery",
    "plot_test_policy_timeline",
    "plot_uc_calibration",
]
