"""
Stability-weighted extensions to the QP-shrinkage / PAVA-LOO family.

Two estimators are implemented here, following the stability_weighted_tutorial
document. Both reuse the production leave-one-out (LOO) eigenvalue
construction, the (now weighted) PAVA projection, and the reconstruction
verbatim from `estimators_v2`. The ONLY new logic in this module is the
conditional axis-stability score and the two thin estimator wrappers.

  stab_pava_loo
      Production LOO eigenvalues, then a stability-weighted PAVA projection
      with per-axis weight w_j = max(eps, s_j). Reliable axes (s_j ~ 1) keep
      their LOO target; unstable axes (s_j ~ 0) exert little pull and are
      absorbed into neighbouring pooled blocks.

  stab_gap_pava_loo
      As stab_pava_loo, but the stability weight is further divided by a
      gap-based pooling-pressure term:
          w_j = max(eps, s_j) / (1 + rho_{j-1}),
          rho_{j-1} = exp(-|gap_{j-1}| / median_gap),
      so small spectral gaps add pooling pressure on top of the stability
      weight. Gaps are taken from the full-sample (PCA) eigenvalues.

The conditional stability score s_j in [0, 1]
---------------------------------------------
For each LOO fold the production loop `_loo_eigvals_with_variance` already
computes the fold's eigenvector matrix and greedily column-aligns it to the
full-sample V by |inner product| matching. Calling that function with
`return_loo_basis=True` exposes those n aligned per-fold matrices.

`_conditional_stability` then measures, for each axis j, the mean absolute
cosine similarity between the full-sample axis v_j and its n LOO counterparts
-- assessed in the orthogonal complement of the leading axes v_1..v_{j-1}.
The greedy alignment fixes gross axis permutation; the conditioning removes
the within-near-degenerate-subspace rotation artefact that survives it. A
high s_j means axis j points consistently regardless of which observation is
dropped; a low s_j means it rotates substantially across folds.

Exact reduction to PAVA-LOO
---------------------------
With uniform weights, `_pava_nonneg(loo_eigs, weights=ones)` is identical to
`_pava_nonneg(loo_eigs)`, so stab_pava_loo with s_j == 1 for all j reduces
to the production `pava_loo` exactly. Any difference in a benchmark is
therefore attributable to the stability weighting alone, not to
implementation drift. `test_estimators_stab.py` asserts this.

Data convention matches the rest of the codebase: X has shape (n, p),
observations in rows, true zero mean. Returned matrix is (p, p) symmetric
PSD.
"""

from __future__ import annotations

import numpy as np

from estimators_v2 import (
    _loo_eigvals_with_variance,
    _pava_nonneg,
    _reconstruct,
)

# Weight floor. Prevents an axis with s_j ~ 0 from being given literally
# zero weight, which can destabilise the isotonic fit at pooled-block
# boundaries. Results are insensitive to this for eps in [0.01, 0.10].
EPS = 0.05


# ---------------------------------------------------------------------------
# The one genuinely new routine
# ---------------------------------------------------------------------------

def _conditional_stability(V: np.ndarray, loo_basis: list) -> np.ndarray:
    """Conditional axis-stability scores s_j in [0, 1].

    Parameters
    ----------
    V : (p, p) full-sample eigenvectors, columns sorted by descending
        sample eigenvalue.
    loo_basis : list of n (p, p) per-fold eigenvector matrices, each
        already column-aligned to V by the greedy |inner-product| matching
        inside `_loo_eigvals_with_variance(..., return_loo_basis=True)`.

    Returns
    -------
    s : (p,) array. s_j is the mean over folds of |<v~_j, v~_{j,-i}>|,
        where v~ denotes the residual of an eigenvector after projecting
        out span(v_1, ..., v_{j-1}) and renormalising. The absolute value
        handles the eigenvector sign ambiguity.
    """
    p = V.shape[0]
    n = len(loo_basis)
    s = np.zeros(p)
    for j in range(p):
        basis = V[:, :j]
        vj = V[:, j]
        r = vj - basis @ (basis.T @ vj) if j > 0 else vj.copy()
        nr = np.linalg.norm(r)
        if nr < 1e-10:
            # Axis j lies entirely in span of the leading axes -- no
            # conditional direction to assess. Leave s_j = 0.
            continue
        r /= nr
        aligns = np.zeros(n)
        for i, Vi in enumerate(loo_basis):
            vji = Vi[:, j]
            ri = vji - basis @ (basis.T @ vji) if j > 0 else vji.copy()
            nri = np.linalg.norm(ri)
            aligns[i] = 0.0 if nri < 1e-10 else abs(r @ (ri / nri))
        s[j] = aligns.mean()
    return s


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def stab_pava_loo(X: np.ndarray) -> np.ndarray:
    """StabPAVA-LOO: stability-weighted PAVA on production LOO eigenvalues.

    w_j = max(eps, s_j). With s_j == 1 everywhere this reduces exactly to
    `estimators_v2.pava_loo`.
    """
    loo_eigs, _var, V, _pca, loo_basis = _loo_eigvals_with_variance(
        X, return_loo_basis=True)
    s = _conditional_stability(V, loo_basis)
    w = np.clip(s, EPS, 1.0)
    v = _pava_nonneg(loo_eigs, weights=w)
    return _reconstruct(V, v)


def stab_gap_pava_loo(X: np.ndarray) -> np.ndarray:
    """StabGapPAVA-LOO: stability weight combined with gap-based pooling.

    w_j = max(eps, s_j) / (1 + rho_{j-1}),
    rho_{j-1} = exp(-|gap_{j-1}| / median_gap),
    with gaps taken from the full-sample (PCA) eigenvalues. Setting s_j == 1
    everywhere leaves a purely gap-weighted variant; setting rho == 0
    everywhere recovers stab_pava_loo.
    """
    loo_eigs, _var, V, pca_eigs, loo_basis = _loo_eigvals_with_variance(
        X, return_loo_basis=True)
    s = _conditional_stability(V, loo_basis)
    gaps = np.abs(np.diff(pca_eigs))
    median_gap = np.median(gaps)
    s_g = median_gap if median_gap > 0 else 1.0
    rho = np.exp(-gaps / s_g)
    w = np.clip(s, EPS, 1.0)
    for j in range(1, len(w)):
        w[j] /= (1.0 + rho[j - 1])
    v = _pava_nonneg(loo_eigs, weights=w)
    return _reconstruct(V, v)
