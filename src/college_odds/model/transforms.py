"""Standardization, ACT-to-SAT concordance, bivariate quadrature, and UC GPA bridge."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import expit

REFERENCE_GPA_MEAN: float = 3.55
REFERENCE_GPA_SD: float = 0.40
REFERENCE_SAT_MEAN: float = 1050.0
REFERENCE_SAT_SD: float = 210.0

# Official 2018 ACT/College Board single-point concordance (ACT composite 9..36 -> SAT total).
ACT_TO_SAT_TABLE: dict[int, int] = {
    9: 590,
    10: 630,
    11: 670,
    12: 710,
    13: 760,
    14: 800,
    15: 850,
    16: 890,
    17: 930,
    18: 970,
    19: 1010,
    20: 1040,
    21: 1080,
    22: 1110,
    23: 1140,
    24: 1180,
    25: 1210,
    26: 1240,
    27: 1280,
    28: 1310,
    29: 1340,
    30: 1370,
    31: 1400,
    32: 1430,
    33: 1460,
    34: 1500,
    35: 1540,
    36: 1590,
}

_GPA_MIN = 2.0
_GPA_MAX = 4.0
_SAT_MIN = 400.0
_SAT_MAX = 1600.0
_ACT_CLAMP_MIN = 12.0
_ACT_CLAMP_MAX = 36.0
_ACT_TABLE_MIN = 9.0
_ACT_TABLE_MAX = 36.0


def _require_finite(value: float, name: str) -> float:
    """Validate that a numeric input is finite and not None or bool."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return numeric


def _clamp(value: float, low: float, high: float, name: str) -> float:
    """Validate finiteness and clamp value to [low, high]."""
    return min(high, max(low, _require_finite(value, name)))


def clamp_gpa(gpa: float) -> float:
    """Clamp an unweighted GPA to [2.0, 4.0]."""
    return _clamp(gpa, _GPA_MIN, _GPA_MAX, "gpa")


def clamp_sat(sat: float) -> float:
    """Clamp an SAT total score to [400.0, 1600.0]."""
    return _clamp(sat, _SAT_MIN, _SAT_MAX, "sat")


def clamp_act(act: float) -> float:
    """Clamp an ACT composite score to [12.0, 36.0]."""
    return _clamp(act, _ACT_CLAMP_MIN, _ACT_CLAMP_MAX, "act")


def act_to_sat(act: float) -> float:
    """Convert an ACT composite score to SAT total via 2018 concordance with linear interpolation."""
    clamped = _clamp(act, _ACT_TABLE_MIN, _ACT_TABLE_MAX, "act")
    low = math.floor(clamped)
    high = math.ceil(clamped)
    if low == high:
        return clamp_sat(float(ACT_TO_SAT_TABLE[low]))
    weight = clamped - low
    interpolated = ACT_TO_SAT_TABLE[low] + weight * (
        ACT_TO_SAT_TABLE[high] - ACT_TO_SAT_TABLE[low]
    )
    return clamp_sat(interpolated)


def standardize_gpa(gpa: float) -> float:
    """Standardize a clamped unweighted GPA against the reference applicant distribution."""
    return (clamp_gpa(gpa) - REFERENCE_GPA_MEAN) / REFERENCE_GPA_SD


def standardize_sat(sat: float) -> float:
    """Standardize a clamped SAT total score against the reference applicant distribution."""
    return (clamp_sat(sat) - REFERENCE_SAT_MEAN) / REFERENCE_SAT_SD


def bridge_unweighted_to_uc_gpa(
    unweighted_gpa: float,
    rigor_boost: float = 0.30,
    cap: float = 4.30,
) -> float:
    """Map an unweighted 4.0-scale GPA onto the UC weighted-capped scale."""
    base_gpa = clamp_gpa(unweighted_gpa)
    boost = max(0.0, _require_finite(rigor_boost, "rigor_boost"))
    ceiling = _require_finite(cap, "cap")
    return min(ceiling, base_gpa + boost)


def make_bivariate_quadrature(
    rho: float,
    n_per_axis: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2D Gauss-Hermite quadrature grid for correlated standard normals (z1, z2)."""
    rho_val = _require_finite(rho, "rho")
    if abs(rho_val) >= 1.0:
        raise ValueError(f"rho must satisfy |rho| < 1, got {rho!r}")
    if isinstance(n_per_axis, bool) or not isinstance(n_per_axis, int) or n_per_axis < 1:
        raise ValueError(f"n_per_axis must be a positive integer, got {n_per_axis!r}")

    nodes_1d, weights_1d = np.polynomial.hermite.hermgauss(n_per_axis)
    # Rescale physicists' Hermite nodes/weights (exp(-x^2)) to N(0, 1) density.
    u_1d = nodes_1d * math.sqrt(2.0)
    w_1d = weights_1d / math.sqrt(math.pi)

    u1_grid, u2_grid = np.meshgrid(u_1d, u_1d, indexing="ij")
    w1_grid, w2_grid = np.meshgrid(w_1d, w_1d, indexing="ij")

    u1 = u1_grid.ravel()
    u2 = u2_grid.ravel()
    weights = (w1_grid * w2_grid).ravel()

    z1 = u1
    z2 = rho_val * u1 + math.sqrt(1.0 - rho_val * rho_val) * u2
    log_weights = np.log(weights)
    return z1, z2, log_weights


def submission_prob_np(
    z_test: np.ndarray,
    q_bench: float,
    kappa0: float,
    kappa1: float,
) -> np.ndarray:
    """Compute test-optional score submission probability via logistic curve around q_bench."""
    z_arr = np.asarray(z_test, dtype=float)
    q_val = _require_finite(q_bench, "q_bench")
    k0 = _require_finite(kappa0, "kappa0")
    k1 = _require_finite(kappa1, "kappa1")
    return np.asarray(expit(k0 + k1 * (z_arr - q_val)), dtype=float)
