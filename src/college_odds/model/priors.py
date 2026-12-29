"""Prior and sampler configuration dataclasses for the hierarchical admissions model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Hyperparameter, quadrature, and MCMC configuration for one model run."""

    name: str = "baseline"
    rho_pool: float = 0.55
    kappa1_prior_mean: float = 1.6
    kappa1_prior_sd: float = 0.35
    tau_miss_scale: float = 0.25
    yield_disp_scale: float = 0.15
    sigma_h_base: float = 0.75
    n_quad: int = 11
    draws: int = 1000
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.92
    random_seed: int = 42
    label: str = "Baseline"
    axis: str = "baseline"
    value: float = 0.0
    baseline_value: float = 0.0
    description: str = ""


def get_oat_configs(quick: bool = False) -> list[ModelConfig]:
    """Return the 9 one-at-a-time (OAT) prior/assumption sensitivity configurations."""
    sampling = (
        {"n_quad": 7, "draws": 250, "tune": 250, "chains": 2, "target_accept": 0.90}
        if quick
        else {"n_quad": 11, "draws": 1000, "tune": 1000, "chains": 4, "target_accept": 0.92}
    )

    return [
        ModelConfig(
            name="baseline",
            label="Baseline",
            axis="baseline",
            value=0.0,
            baseline_value=0.0,
            description="Reference prior and applicant-pool assumptions.",
            **sampling,
        ),
        ModelConfig(
            name="rho_pool_low",
            rho_pool=0.35,
            label="Pool corr (low)",
            axis="rho_pool",
            value=0.35,
            baseline_value=0.55,
            description="Weaker latent GPA-SAT correlation in applicant pools (0.35 vs 0.55).",
            **sampling,
        ),
        ModelConfig(
            name="rho_pool_high",
            rho_pool=0.75,
            label="Pool corr (high)",
            axis="rho_pool",
            value=0.75,
            baseline_value=0.55,
            description="Stronger latent GPA-SAT correlation in applicant pools (0.75 vs 0.55).",
            **sampling,
        ),
        ModelConfig(
            name="kappa1_low",
            kappa1_prior_mean=0.9,
            label="Strategic submit slope (low)",
            axis="kappa1_prior_mean",
            value=0.9,
            baseline_value=1.6,
            description="Milder score-based selection into test-optional submission (0.9 vs 1.6).",
            **sampling,
        ),
        ModelConfig(
            name="kappa1_high",
            kappa1_prior_mean=2.5,
            label="Strategic submit slope (high)",
            axis="kappa1_prior_mean",
            value=2.5,
            baseline_value=1.6,
            description="Sharper score-based selection into test-optional submission (2.5 vs 1.6).",
            **sampling,
        ),
        ModelConfig(
            name="tau_miss_low",
            tau_miss_scale=0.10,
            label="Non-submitter heterogeneity (low)",
            axis="tau_miss_scale",
            value=0.10,
            baseline_value=0.25,
            description="Tighter shrinkage on school-cycle non-submitter effect delta_miss (0.10 vs 0.25).",
            **sampling,
        ),
        ModelConfig(
            name="tau_miss_high",
            tau_miss_scale=0.50,
            label="Non-submitter heterogeneity (high)",
            axis="tau_miss_scale",
            value=0.50,
            baseline_value=0.25,
            description="Wider allowance for school-cycle non-submitter effect delta_miss (0.50 vs 0.25).",
            **sampling,
        ),
        ModelConfig(
            name="yield_disp_low",
            yield_disp_scale=0.08,
            label="Yield dispersion (low)",
            axis="yield_disp_scale",
            value=0.08,
            baseline_value=0.15,
            description="Tighter SAT quantile CDF likelihood around enrolled medians/quartiles (0.08 vs 0.15).",
            **sampling,
        ),
        ModelConfig(
            name="yield_disp_high",
            yield_disp_scale=0.30,
            label="Yield dispersion (high)",
            axis="yield_disp_scale",
            value=0.30,
            baseline_value=0.15,
            description="Wider SAT quantile CDF likelihood reflecting yield distortion (0.30 vs 0.15).",
            **sampling,
        ),
    ]
