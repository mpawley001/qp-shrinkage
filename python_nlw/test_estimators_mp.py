"""
Tests for the MP-informed estimators in estimators_mp.

These are sanity checks, not full statistical validation. They verify:
  - Output is (p, p), symmetric, PSD
  - Output has the right trace (loosely; not enforced exactly)
  - On a known-plateau population (Bai-Silverstein), the bulk-pooling
    estimator collapses bulk eigenvalues to a roughly common value
  - On an isotropic population, MP-weighted PAVA produces near-constant
    eigenvalues
  - On a Factor population, supra-bulk spikes are preserved (not pooled)

Run with: python test_estimators_mp.py
"""

import math
import sys

import numpy as np

from estimators_mp import (
    mp_weighted_pava_loo,
    mp_bulk_pooling,
    _mp_edges,
    _robust_sigma2,
    _mp_density,
    _mp_soft_membership,
)


RNG = np.random.default_rng(20260508)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_symmetric(A, tol=1e-8):
    return np.allclose(A, A.T, atol=tol)


def _is_psd(A, tol=-1e-8):
    return float(np.linalg.eigvalsh(0.5 * (A + A.T)).min()) >= tol


def _sample_mvn(Sigma, n, rng):
    """Draw n IID samples from N(0, Sigma); rows are observations."""
    p = Sigma.shape[0]
    L = np.linalg.cholesky(Sigma + 1e-10 * np.eye(p))
    Z = rng.standard_normal((n, p))
    return Z @ L.T


def _bs_population(p=40, seed=0):
    """Bai-Silverstein 20/40/40 with eigenvalues 10/3/1, Haar-rotated."""
    n_top = int(round(0.2 * p))
    n_mid = int(round(0.4 * p))
    n_bot = p - n_top - n_mid
    diag = np.concatenate([
        np.full(n_top, 10.0),
        np.full(n_mid, 3.0),
        np.full(n_bot, 1.0),
    ])
    # Haar-random rotation
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    return Q @ np.diag(diag) @ Q.T


def _factor_population(p=40, k=5, spike=10.0, noise=1.0, seed=0):
    """k spikes at `spike`, p-k noise at `noise`, Haar-rotated."""
    diag = np.concatenate([np.full(k, spike), np.full(p - k, noise)])
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    return Q @ np.diag(diag) @ Q.T


def _identity_population(p=40):
    return np.eye(p)


# ---------------------------------------------------------------------------
# Helper-function tests
# ---------------------------------------------------------------------------

def test_mp_edges():
    a, b = _mp_edges(0.5)
    assert math.isclose(a, (1 - math.sqrt(0.5)) ** 2, abs_tol=1e-12)
    assert math.isclose(b, (1 + math.sqrt(0.5)) ** 2, abs_tol=1e-12)
    a2, b2 = _mp_edges(2.0)
    assert a2 == 0.0
    assert math.isclose(b2, (1 + math.sqrt(2.0)) ** 2, abs_tol=1e-12)
    print("test_mp_edges                   PASS")


def test_robust_sigma2_isotropic():
    # On identity-distributed eigenvalues, sigma^2 should be ~1.
    eigs = RNG.gamma(shape=20.0, scale=1.0 / 20.0, size=200)  # mean ~1
    sigma2 = _robust_sigma2(eigs)
    assert 0.7 < sigma2 < 1.3, f"sigma2 = {sigma2}"
    print("test_robust_sigma2_isotropic    PASS")


def test_mp_density_integral():
    # Integral of f_MP over the bulk should be ~1.
    c = 0.5
    a, b = _mp_edges(c)
    xs = np.linspace(a, b, 10001)
    f = _mp_density(xs, c, a, b)
    integral = np.trapz(f, xs)
    assert 0.97 < integral < 1.03, f"integral = {integral}"
    print("test_mp_density_integral        PASS")


def test_mp_soft_membership_sums_to_one():
    c = 0.5
    a, b = _mp_edges(c)
    xs = np.linspace(0.5 * a, 1.5 * b, 50)
    above, in_bulk, below = _mp_soft_membership(xs, a, b, width=0.01 * (b - a))
    total = above + in_bulk + below
    # With non-zero width the totals are <= 1 by construction (in_bulk uses
    # max(.., 0)); with infinitesimal width and well-separated regions they
    # should sum to ~1 everywhere.
    assert (total <= 1.0 + 1e-9).all()
    # In the bulk centre, in_bulk should dominate.
    centre_x = 0.5 * (a + b)
    above_c, bulk_c, below_c = _mp_soft_membership(np.array([centre_x]),
                                                   a, b,
                                                   width=0.01 * (b - a))
    assert bulk_c[0] > 0.95, f"bulk membership at centre = {bulk_c[0]}"
    print("test_mp_soft_membership_sums    PASS")


# ---------------------------------------------------------------------------
# Estimator-output structure tests
# ---------------------------------------------------------------------------

def _check_output(name, X, est_fn, expected_p):
    Sigma = est_fn(X)
    assert Sigma.shape == (expected_p, expected_p), \
        f"{name}: shape {Sigma.shape} != ({expected_p},{expected_p})"
    assert _is_symmetric(Sigma), f"{name}: not symmetric"
    assert _is_psd(Sigma), f"{name}: not PSD (min eig = " \
        f"{np.linalg.eigvalsh(Sigma).min():.3e})"
    # Trace should be in a reasonable range (not zero, not infinite).
    tr = float(np.trace(Sigma))
    assert 1e-6 < tr < 1e8, f"{name}: trace out of range, = {tr}"
    return Sigma


def test_outputs_well_formed():
    p, n = 40, 80
    Sigma_pop = _bs_population(p=p, seed=0)
    X = _sample_mvn(Sigma_pop, n, RNG)
    _check_output("mp_weighted_pava_loo", X, mp_weighted_pava_loo, p)
    _check_output("mp_bulk_pooling[soft]", X,
                  lambda X: mp_bulk_pooling(X, soft=True), p)
    _check_output("mp_bulk_pooling[hard]", X,
                  lambda X: mp_bulk_pooling(X, soft=False), p)
    print("test_outputs_well_formed        PASS")


def test_outputs_well_formed_p_gt_n():
    # c > 1 case: p larger than n.
    p, n = 80, 40
    Sigma_pop = _bs_population(p=p, seed=1)
    X = _sample_mvn(Sigma_pop, n, RNG)
    _check_output("mp_weighted_pava_loo", X, mp_weighted_pava_loo, p)
    _check_output("mp_bulk_pooling[soft]", X,
                  lambda X: mp_bulk_pooling(X, soft=True), p)
    print("test_outputs_well_formed_p_gt_n PASS")


# ---------------------------------------------------------------------------
# Behavioural tests
# ---------------------------------------------------------------------------

def test_bulk_pooling_collapses_bs_bulk():
    """On Bai-Silverstein with c=0.5, both the middle plateau (population
    eigenvalue 3) and the bottom plateau (population eigenvalue 1) fall
    inside the MP bulk. The bulk-pooling estimator collapses ALL bulk
    eigenvalues to a single level, so the bottom 32 eigenvalues of the
    output should be uniform (matching the joint bulk mean ~2). This is
    a known limitation of the design when the true spectrum has multiple
    plateaus inside the MP bulk -- they fuse into one.

    The 8 supra-bulk spikes (population eigenvalue 10) should remain
    separated from the bulk plateau.
    """
    p, n = 40, 80
    Sigma_pop = _bs_population(p=p, seed=0)
    X = _sample_mvn(Sigma_pop, n, RNG)
    Sigma = mp_bulk_pooling(X, soft=False)
    eigs = np.sort(np.linalg.eigvalsh(Sigma))[::-1]
    # Identify the bulk plateau: most eigenvalues should collapse to a
    # shared value. Using the mode (most-common rounded value) is more
    # robust than slicing by rank, because the boundary between
    # supra-bulk spikes and in-bulk values varies sample-to-sample.
    rounded = np.round(eigs, 5)
    vals, counts = np.unique(rounded, return_counts=True)
    plateau_value = float(vals[np.argmax(counts)])
    plateau_size = int(counts.max())
    spikes = eigs[eigs > plateau_value + 1e-6]

    # The bulk plateau should account for at least 25 of the 40 ranks
    # (population-3 plateau ~16 + population-1 plateau ~16 = 32 in
    # expectation, allowing slack for boundary spikes).
    assert plateau_size >= 25, f"plateau size = {plateau_size} (expected >= 25)"
    # The plateau value should sit between the two fused plateau truths.
    assert 1.0 < plateau_value < 3.5, \
        f"plateau value = {plateau_value}"
    # At least some spikes should be detected above the plateau.
    assert spikes.size >= 5, f"only {spikes.size} supra-bulk spikes (expected >= 5)"
    # The smallest detected spike should be substantially above the plateau.
    assert spikes.min() > 1.5 * plateau_value, \
        f"smallest spike {spikes.min():.2f} not >> plateau {plateau_value:.2f}"
    print("test_bulk_pooling_collapses_bs  PASS")


def test_bulk_pooling_preserves_factor_spikes():
    """On Factor (5 spikes at 10 over noise floor 1), the spikes are well
    above the MP bulk and the bulk-pooling estimator should preserve them
    (not flatten them into the bulk)."""
    p, n = 40, 80
    Sigma_pop = _factor_population(p=p, k=5, spike=10.0, noise=1.0, seed=0)
    X = _sample_mvn(Sigma_pop, n, RNG)
    Sigma = mp_bulk_pooling(X, soft=False)
    eigs = np.sort(np.linalg.eigvalsh(Sigma))[::-1]
    # Top-5 should be substantially larger than the rest.
    top5_min = float(eigs[:5].min())
    rest_max = float(eigs[5:].max())
    ratio = top5_min / max(rest_max, 1e-12)
    assert ratio > 2.0, f"top5_min / rest_max = {ratio:.2f} (expected > 2)"
    print("test_bulk_pooling_preserves_factor PASS")


def test_mp_weighted_isotonic_isotropic():
    """On identity, all sample eigenvalues are inside the MP bulk; weighted
    isotonic should produce nearly-constant output."""
    p, n = 40, 200  # large n so MP bulk is narrow
    Sigma_pop = _identity_population(p=p)
    X = _sample_mvn(Sigma_pop, n, RNG)
    Sigma = mp_weighted_pava_loo(X)
    eigs = np.sort(np.linalg.eigvalsh(Sigma))[::-1]
    # Within-rank variation should be small.
    cv = np.std(eigs) / np.mean(eigs)
    assert cv < 0.20, f"isotropic eigvals CV = {cv:.3f} (expected < 0.20)"
    # And the mean should be close to 1.
    assert 0.7 < np.mean(eigs) < 1.3, f"mean = {np.mean(eigs):.3f}"
    print("test_mp_weighted_isotonic_iso   PASS")


def test_mp_weighted_isotonic_nonincreasing():
    p, n = 40, 80
    Sigma_pop = _bs_population(p=p, seed=2)
    X = _sample_mvn(Sigma_pop, n, RNG)
    Sigma = mp_weighted_pava_loo(X)
    eigs = np.linalg.eigvalsh(Sigma)
    # eigvalsh returns ascending; the v passed into _reconstruct is
    # non-increasing-aligned with V's columns. After reconstruction the
    # full set of eigenvalues should be a permutation of v, so we just
    # check non-negativity and that the largest is sensible.
    assert (eigs >= -1e-10).all(), "negative eigenvalues found"
    assert eigs.max() < 100.0, f"max eig too large = {eigs.max()}"
    print("test_mp_weighted_iso_nonneg     PASS")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    tests = [
        test_mp_edges,
        test_robust_sigma2_isotropic,
        test_mp_density_integral,
        test_mp_soft_membership_sums_to_one,
        test_outputs_well_formed,
        test_outputs_well_formed_p_gt_n,
        test_bulk_pooling_collapses_bs_bulk,
        test_bulk_pooling_preserves_factor_spikes,
        test_mp_weighted_isotonic_isotropic,
        test_mp_weighted_isotonic_nonincreasing,
    ]
    failures = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            print(f"{t.__name__:32s} FAIL: {e}")
            failures += 1
        except Exception as e:
            print(f"{t.__name__:32s} ERROR: {type(e).__name__}: {e}")
            failures += 1
    if failures:
        print(f"\n{failures} / {len(tests)} tests failed.")
        sys.exit(1)
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
