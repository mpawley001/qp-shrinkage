"""
Population covariance matrices for the comparison run.

Each `make_*` returns a (p, p) symmetric positive-semidefinite Sigma.
All populations are rotated by a Haar-random orthogonal matrix so
estimators cannot exploit coordinate-axis alignment.
"""

from __future__ import annotations

import numpy as np


def _rotate(eigs: np.ndarray, seed: int) -> np.ndarray:
    p = eigs.size
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    Sigma = (Q * eigs) @ Q.T
    return 0.5 * (Sigma + Sigma.T)


# ---------------------------------------------------------------------------
# Populations re-used from the existing harness, with the same conventions.
# ---------------------------------------------------------------------------

def make_bs_pop(p: int, seed: int) -> np.ndarray:
    """Bai-Silverstein 20/40/40 staircase: eigenvalues in {1, 3, 10}."""
    k20 = int(round(0.20 * p))
    k40a = int(round(0.40 * p))
    k40b = p - k20 - k40a
    eigs = np.array([10.0] * k40b + [3.0] * k40a + [1.0] * k20, dtype=float)
    return _rotate(eigs, seed)


def make_ar1_pop(p: int, seed: int, rho: float = 0.7) -> np.ndarray:
    """AR(1) covariance with rho, rotated by a Haar-random orthogonal."""
    idx = np.arange(p)
    base = rho ** np.abs(idx[:, None] - idx[None, :])
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    Sigma = Q @ base @ Q.T
    return 0.5 * (Sigma + Sigma.T)


def make_linear_pop(p: int, seed: int, lo: float = 1.0, hi: float = 10.0) -> np.ndarray:
    """Linear-ramp population: eigenvalues linearly spaced from `hi` down to `lo`."""
    eigs = np.linspace(hi, lo, p)
    return _rotate(eigs, seed)


# ---------------------------------------------------------------------------
# New populations for the comparison.
# ---------------------------------------------------------------------------

def make_block_pop(p: int, seed: int) -> np.ndarray:
    """Block-structured spectrum with three clear blocks and large gaps.

    20% at level 12, 30% at level 6, 50% at level 1.  Gap ratio 2:1
    between adjacent blocks -- big enough that LOO + PAVA should
    recover the blocks, small enough that this is not trivial.
    """
    k_top = int(round(0.20 * p))
    k_mid = int(round(0.30 * p))
    k_bot = p - k_top - k_mid
    eigs = np.array([12.0] * k_top + [6.0] * k_mid + [1.0] * k_bot, dtype=float)
    return _rotate(eigs, seed)


def make_factor_pop(p: int, seed: int, k_factors: int = 5,
                    factor_strength: float = 19.0,
                    noise_var: float = 1.0) -> np.ndarray:
    """Factor + noise spectrum: k strong eigenvalues + noise floor.

    Returns Sigma with k_factors leading eigenvalues equal to
    factor_strength + noise_var (so the spike sits clearly above the
    bulk) and the remaining (p - k_factors) eigenvalues equal to noise_var.
    Rotated by a Haar-random orthogonal so factor directions are arbitrary.

    Default parameters put 5 spikes at level 20 above a bulk of 1's. The
    spikes sit well above the BBP transition sqrt(c) for every c in the
    benchmark grid (c <= 2 -> sqrt(c) <= 1.41), so the spikes are
    individually recoverable in finite samples; this also distinguishes
    the population from Bai-Silverstein (top plateau at 10) for the
    rotation-equivariant comparators, and gives POET a clear factor
    signal.
    """
    eigs = np.concatenate([
        np.full(k_factors, factor_strength + noise_var, dtype=float),
        np.full(p - k_factors, noise_var, dtype=float),
    ])
    return _rotate(eigs, seed)


def make_smooth_pop(p: int, seed: int) -> np.ndarray:
    """Smooth exponentially-decaying spectrum, no plateaus, no spikes.

    eigvals_j = exp(-3 * (j - 1) / (p - 1)), normalised to give a wide
    dynamic range (~ 20:1) without sharp transitions.
    """
    j = np.arange(p)
    eigs = np.exp(-3.0 * j / max(p - 1, 1))
    # Scale so the largest eigenvalue is 10 for comparability with other pops.
    eigs = eigs * (10.0 / eigs[0])
    return _rotate(eigs, seed)


# Registry used by the benchmark runner.
POPULATIONS = {
    "BS":     make_bs_pop,
    "AR1":    make_ar1_pop,
    "Linear": make_linear_pop,
    "Block":  make_block_pop,
    "Factor": make_factor_pop,
    "Smooth": make_smooth_pop,
}
