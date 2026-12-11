"""How far from zero an HONEST residual may be, and why.

The client checks |r^T y - w.q| <= tau. With an honest server, y = Dq + eta where eta is
CKKS approximation error, so the residual is r^T eta (plus floating-point rounding).

Default policy (`ToleranceModel`), proved in report/soundness_analysis.md:

    tau = B * sqrt(2 ln(2/delta)) + fp_bound(M, d),     B = sqrt(M) * error_rms

  * If ||eta||_2 <= B and eta does not depend on r (an honest server never sees r), then
    Hoeffding's inequality gives  Pr[honest result rejected] <= delta.
  * `error_rms` (per-score root-mean-square CKKS error) is an EMPIRICAL model calibrated on
    calibration queries (`calibrate_error_rms`), not a proven CKKS bound.

Two deterministic alternatives, used only for comparison. They need no independence
assumption but are far looser, so they detect much less:
    Cauchy-Schwarz: |r^T eta| <= ||r||_2 ||eta||_2       -> tau = ||r||_2 * B
    Hoelder (l1):   |r^T eta| <= ||r||_1 ||eta||_inf     -> tau = ||r||_1 * eps_inf
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

UNIT_ROUNDOFF = 2.0**-53


def gamma(n: int) -> float:
    """Higham's gamma_n = n u / (1 - n u): rounding bound for an n-term dot product."""
    nu = n * UNIT_ROUNDOFF
    if nu >= 1:
        raise ValueError("problem too large for this bound")
    return nu / (1 - nu)


def fp_error_bound(num_documents: int, dimension: int, score_bound: float = 1.001) -> float:
    """Worst-case float64 rounding in the computed residual (derivation in the analysis).

    Assumes unit-norm document rows and query, |r_i| < 1, and |y_i| <= score_bound
    (enforced by the structural check before the audit runs).
    """
    m, gm, gd = num_documents, gamma(num_documents), gamma(dimension)
    # (1) r.y sum, (2) rounding already inside w, (3) w.q sum, (4) the final subtraction;
    # the trailing factor over-covers every second-order term.
    return (gm * score_bound + gm + gd + UNIT_ROUNDOFF * (score_bound + 1)) * m * (1 + gm) * (1 + gd)


@dataclass(frozen=True)
class ToleranceModel:
    error_rms: float          # assumed bound on per-score RMS CKKS error (calibrated)
    delta: float = 2.0**-30   # target false-rejection probability per challenge

    def __post_init__(self) -> None:
        if not (self.error_rms > 0 and 0 < self.delta < 1):
            raise ValueError("error_rms must be positive and delta in (0, 1)")

    def error_norm_bound(self, num_documents: int) -> float:
        return math.sqrt(num_documents) * self.error_rms

    def threshold(self, num_documents: int, dimension: int) -> float:
        return (self.error_norm_bound(num_documents) * math.sqrt(2 * math.log(2 / self.delta))
                + fp_error_bound(num_documents, dimension))


def calibrate_error_rms(honest_errors: list[np.ndarray], safety: float = 2.0) -> float:
    """safety x the largest per-score RMS error seen on CALIBRATION queries only."""
    if not honest_errors:
        raise ValueError("need calibration data")
    worst = max(float(np.sqrt(np.mean(np.square(e)))) for e in honest_errors)
    return safety * worst


def cauchy_schwarz_threshold(challenge: np.ndarray, error_norm_bound: float) -> float:
    return float(np.linalg.norm(challenge)) * error_norm_bound


def l1_threshold(challenge: np.ndarray, error_inf_bound: float) -> float:
    return float(np.abs(challenge).sum()) * error_inf_bound
