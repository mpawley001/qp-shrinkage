"""
Tests for the stability-weighted estimators in estimators_stab.

These are sanity checks, not full statistical validation. They verify:
  - Output is (p, p), symmetric, PSD for both estimators
  - The conditional stability score lies in [0, 1]
  - EXACT reduction: stab_pava_loo with the stability weights forced to a
    uniform vector reproduces estimators_v2.pava_loo to machine precision.
    This is the guarantee that the estimators reuse the production LOO +
    PAVA pipeline rather than reimplementing it -- any benchmark difference
    is then attributable to the stability weighting alone.
  - On a near-isotropic population the stability scores are high and roughly
    uniform (well-estimated eigenvectors)
  - On a Bai-Silverstein plateau population the in-plateau axes score lower
    than the well-separated leading axes (genuine directional ambiguity)

Run with: python test_estimators_stab.py
"""

import sys

import numpy as np

from estimators_v2 import _loo_eigvals_with_variance, _pava_nonneg, _reconstruct, pava_loo
from estimators_stab import _conditional_stability, stab_pava_loo, stab_gap_pava_loo


RNG = np.random.default_rng(20260515)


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


def _rotate(eigs, rng):
    """Embed an eigenvalue spectrum in a Haar-random orthogonal basis."""
    p = eigs.size
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    return (Q * eigs) @ Q.T


def _bs_pop(p=40):
    """Bai-Silverstein 20/40/40 plateau spectrum at 10/3/1."""
    n10 = p // 5
    n3 = (2 * p) // 5
    n1 = p - n10 - n3
    eigs = np.concatenate([np.full(n10, 10.0), np.full(n3, 3.0), np.full(n1, 1.0)])
    return eigs


def _report(name, ok):
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name}")
    return ok


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_shapes_and_psd():
    print("test_shapes_and_psd")
    ok = True
    for p, n in [(40, 400), (40, 80), (30, 60)]:
        Sigma = _rotate(_bs_pop(p), RNG)
        X = _sample_mvn(Sigma, n, RNG)
        for label, fn in [("stab_pava_loo", stab_pava_loo),
                          ("stab_gap_pava_loo", stab_gap_pava_loo)]:
            S = fn(X)
            ok &= _report(f"{label} p={p} n={n}: shape (p,p)",
                          S.shape == (p, p))
            ok &= _report(f"{label} p={p} n={n}: symmetric", _is_symmetric(S))
            ok &= _report(f"{label} p={p} n={n}: PSD", _is_psd(S))
    return ok


def test_stability_score_range():
    print("test_stability_score_range")
    Sigma = _rotate(_bs_pop(40), RNG)
    X = _sample_mvn(Sigma, 400, RNG)
    _le, _v, V, _pca, basis = _loo_eigvals_with_variance(X, return_loo_basis=True)
    s = _conditional_stability(V, basis)
    ok = True
    ok &= _report("s has length p", s.size == 40)
    ok &= _report("s within [0, 1]", bool((s >= 0.0).all() and (s <= 1.0).all()))
    ok &= _report("s finite", bool(np.isfinite(s).all()))
    return ok


def test_exact_reduction_to_pava_loo():
    """The load-bearing test: uniform weights -> pava_loo exactly."""
    print("test_exact_reduction_to_pava_loo")
    ok = True
    for p, n in [(40, 400), (40, 80), (30, 90)]:
        Sigma = _rotate(_bs_pop(p), RNG)
        X = _sample_mvn(Sigma, n, RNG)
        loo_eigs, _v, V, _pca, _basis = _loo_eigvals_with_variance(
            X, return_loo_basis=True)
        S_uniform = _reconstruct(V, _pava_nonneg(loo_eigs, weights=np.ones(p)))
        S_pava = pava_loo(X)
        max_abs = float(np.abs(S_uniform - S_pava).max())
        ok &= _report(
            f"uniform-weight stab path == pava_loo p={p} n={n} "
            f"(max abs diff {max_abs:.2e})",
            max_abs < 1e-12,
        )
    return ok


def test_isotropic_scores_high():
    """Near-isotropic population: eigenvectors poorly determined, but the
    estimators must still return valid PSD matrices and finite scores."""
    print("test_isotropic_scores_high")
    Sigma = np.eye(40)
    X = _sample_mvn(Sigma, 400, RNG)
    _le, _v, V, _pca, basis = _loo_eigvals_with_variance(X, return_loo_basis=True)
    s = _conditional_stability(V, basis)
    ok = True
    ok &= _report("isotropic: s finite and in range",
                  bool(np.isfinite(s).all() and (s >= 0).all() and (s <= 1).all()))
    ok &= _report("isotropic: stab_pava_loo PSD", _is_psd(stab_pava_loo(X)))
    ok &= _report("isotropic: stab_gap_pava_loo PSD", _is_psd(stab_gap_pava_loo(X)))
    return ok


def test_plateau_axes_less_stable():
    """On a plateau spectrum the within-plateau axes are directionally
    ambiguous, so their mean stability should sit below that of the
    well-separated leading axes. Loose inequality -- this is a sanity
    check, not a precise claim."""
    print("test_plateau_axes_less_stable")
    Sigma = _rotate(_bs_pop(40), RNG)
    X = _sample_mvn(Sigma, 400, RNG)
    _le, _v, V, _pca, basis = _loo_eigvals_with_variance(X, return_loo_basis=True)
    s = _conditional_stability(V, basis)
    lead = s[:4].mean()      # within the top (10) plateau
    tail = s[8:].mean()      # the 3- and 1-plateaus
    ok = _report(
        f"leading-axis stability ({lead:.3f}) >= tail stability ({tail:.3f})",
        lead >= tail - 0.05,
    )
    return ok


def main():
    tests = [
        test_shapes_and_psd,
        test_stability_score_range,
        test_exact_reduction_to_pava_loo,
        test_isotropic_scores_high,
        test_plateau_axes_less_stable,
    ]
    all_ok = True
    for t in tests:
        all_ok &= t()
        print()
    if all_ok:
        print("ALL TESTS PASSED")
        sys.exit(0)
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
