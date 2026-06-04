"""
MP-informed extensions to the QP-shrinkage / PAVA-LOO family.

Two estimators are implemented here, following the §7.2 sketch in the tutorial:

  mp_weighted_pava_loo
      Heteroskedastic isotonic projection of LOO eigenvalues. The squared-
      deviation fidelity term is reweighted by per-position weights derived
      from the Marchenko-Pastur density at each sample eigenvalue. Where the
      MP density is high (deep inside the bulk, eigendirections unstable),
      the LOO estimate is given low weight and the projection pools that
      region heavily. Where the density is low (bulk edges, supra-bulk
      spikes, sub-bulk modes when c < 1), the LOO estimate is given high
      weight and the projection follows it closely.

  mp_bulk_pooling
      Three-region treatment of LOO eigenvalues based on MP edges:
        - above bulk  (lambda > b * sigma^2):     preserve LOO (stable spike)
        - inside bulk (a*sigma^2 <= lambda <= b*sigma^2): pool to bulk mean
        - below bulk  (lambda < a*sigma^2, c<1):  shrink to lower bulk edge
      A soft (sigmoid) variant smooths the transitions; a hard variant
      partitions at the MP edges. A final monotone-non-increasing PAVA pass
      enforces v_{j-1} >= v_j >= 0 so the reconstruction is coherent.

Both estimators call into helpers in `estimators_v2`:
  _loo_eigvals_with_variance(X)  -> loo_eigs, var_loo, V, pca_eigs
  _pava_nonneg(target)           -> closed-form non-increasing projection
  _reconstruct(V, v)             -> V diag(v) V^T

Data convention matches the rest of the codebase: X has shape (n, p),
observations in rows, true zero mean. Returned matrix is (p, p) symmetric
PSD.

NOT yet registered in `NEW_ESTIMATORS`. To activate in the benchmark:
  from estimators_mp import mp_weighted_pava_loo, mp_bulk_pooling
  NEW_ESTIMATORS["MP-Weighted-PAVA"] = mp_weighted_pava_loo
  NEW_ESTIMATORS["MP-Bulk-Pooling"]  = mp_bulk_pooling
Activating mid-run will mix new-estimator rep counts (start at 0) with old
ones (existing partial counts). Wait until the active multivariate-t render
finishes before adding to the live sweep.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.isotonic import IsotonicRegression

from estimators_v2 import (
    _loo_eigvals_with_variance,
    _pava_nonneg,
    _reconstruct,
)


# ---------------------------------------------------------------------------
# MP helpers
# ---------------------------------------------------------------------------

def _mp_edges(c: float) -> tuple[float, float]:
    """Marchenko-Pastur bulk edges in normalised lambda / sigma^2 space.

    For c <= 1:  bulk = [(1 - sqrt(c))^2, (1 + sqrt(c))^2].
    For c >  1:  the lower edge would be negative; we clip to 0 so the
                  bulk = [0, (1 + sqrt(c))^2] and the "below bulk" region
                  is empty (consistent with the rank-deficient sample
                  spectrum at c > 1 having a delta at 0).
    """
    sqc = math.sqrt(c)
    upper = (1.0 + sqc) ** 2
    if c > 1.0:
        return 0.0, upper
    return (1.0 - sqc) ** 2, upper


def _robust_sigma2(pca_eigs_desc: np.ndarray) -> float:
    """Robust scale estimator for the MP normalisation.

    sigma^2 is the noise variance under the white-noise null. The trace
    estimator tr(S) / p is unbiased for sigma^2 only when the population
    is isotropic; on populations with spikes the spikes inflate it. We
    instead use the mean of the middle half of the spectrum, which is
    insensitive to a small number of spike eigenvalues at either end.
    """
    sorted_eigs = np.sort(pca_eigs_desc)  # ascending
    p = sorted_eigs.size
    lo = p // 4
    hi = max(lo + 1, 3 * p // 4)
    return max(float(np.mean(sorted_eigs[lo:hi])), 1e-12)


def _mp_density(normed_eigs: np.ndarray, c: float, a: float, b: float) -> np.ndarray:
    """Marchenko-Pastur density f_MP(x) at each normalised eigenvalue.

        f_MP(x) = sqrt((b - x)(x - a)) / (2 pi c x)      for x in [a, b]
                = 0                                       outside [a, b]

    Inputs that fall outside the bulk (or with c <= 0) are returned with
    density 0.
    """
    out = np.zeros_like(normed_eigs, dtype=float)
    if c <= 0.0:
        return out
    in_bulk = (normed_eigs >= a) & (normed_eigs <= b)
    if in_bulk.any():
        x = normed_eigs[in_bulk]
        radicand = np.maximum((b - x) * (x - a), 0.0)
        denom = 2.0 * np.pi * c * np.maximum(x, 1e-12)
        out[in_bulk] = np.sqrt(radicand) / denom
    return out


def _mp_soft_membership(
    normed_eigs: np.ndarray,
    a: float,
    b: float,
    width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Soft (sigmoid) memberships in (above, in_bulk, below).

    P(above) = sigmoid( (x - b) / width )           monotone increasing in x
    P(below) = sigmoid( (a - x) / width )           monotone decreasing in x
    P(in_bulk) = max(1 - P(above) - P(below), 0)

    When a <= 0 (i.e. c >= 1), P(below) is set to 0 since the sample
    spectrum has no sub-bulk region (only the delta at 0).
    """
    if width <= 0.0:
        width = 1e-6
    above = 1.0 / (1.0 + np.exp(-(normed_eigs - b) / width))
    if a > 0.0:
        below = 1.0 / (1.0 + np.exp(-(a - normed_eigs) / width))
    else:
        below = np.zeros_like(normed_eigs)
    in_bulk = np.maximum(1.0 - above - below, 0.0)
    return above, in_bulk, below


# ---------------------------------------------------------------------------
# Estimator 1: MP-weighted isotonic regression on LOO eigenvalues
# ---------------------------------------------------------------------------

def mp_weighted_pava_loo(
    X: np.ndarray,
    density_floor: float = 0.05,
) -> np.ndarray:
    """MP-weighted heteroskedastic isotonic projection of LOO eigenvalues.

    Solves
        minimise   sum_j w_j (v_j - lambda_j^LOO)^2
        subject to v_{j-1} >= v_j >= 0

    where w_j is derived from the Marchenko-Pastur density at the j-th
    sample (PCA) eigenvalue. Internally:

        sigma^2  = mean of middle half of sample eigenvalues (robust scale)
        x_j      = lambda_j^PCA / sigma^2                       (normalised)
        f_j      = f_MP(x_j; c)                       MP density at x_j
        w_j      = 1 / (f_j + density_floor),    normalised to mean 1

    `density_floor` caps the dynamic range of the weights. With density_floor
    = 0.05, supra-bulk spikes (density 0) have weight ~ 1/0.05 = 20 times
    the heaviest bulk weight; reducing density_floor toward 0 sharpens the
    bulk-vs-spike distinction at the cost of unstable weights in nearly-flat
    bulk regions.

    Returns
    -------
    Sigma_hat : (p, p) symmetric PSD covariance estimate.
    """
    n, p = X.shape
    c = p / n
    loo_eigs, _var, V, pca_eigs = _loo_eigvals_with_variance(X)

    sigma2 = _robust_sigma2(pca_eigs)
    a, b = _mp_edges(c)
    normed = pca_eigs / sigma2
    f = _mp_density(normed, c, a, b)

    weights = 1.0 / (f + density_floor)
    weights = weights / float(np.mean(weights))

    ir = IsotonicRegression(increasing=False, y_min=0.0)
    v = ir.fit_transform(np.arange(p), loo_eigs, sample_weight=weights)
    v = np.asarray(v, dtype=float)

    return _reconstruct(V, v)


# ---------------------------------------------------------------------------
# Estimator 2: MP bulk-aware pooling
# ---------------------------------------------------------------------------

def mp_bulk_pooling(
    X: np.ndarray,
    soft: bool = True,
    transition: float = 0.1,
) -> np.ndarray:
    """Three-region MP-bulk-aware pooling of LOO eigenvalues.

    Partition the sample spectrum by Marchenko-Pastur edges (a, b) and
    treat each region differently:
        above bulk  (x > b):     v_j = lambda_j^LOO            (preserve)
        inside bulk (a <= x <= b): v_j = mean of LOO in bulk   (pool)
        below bulk  (x < a, c<1): v_j = a * sigma^2            (shrink to edge)
    where x = lambda_j^PCA / sigma^2 is the normalised sample eigenvalue.

    A final non-increasing non-negative isotonic projection enforces
    v_{j-1} >= v_j >= 0 so V diag(v) V^T is a coherent covariance estimate.

    Parameters
    ----------
    soft : bool, default True
        If True, region memberships are smooth sigmoid transitions; the
        target is a convex combination of the three region values weighted
        by membership. If False, a hard partition is used at the MP edges.
    transition : float, default 0.1
        Width of the soft transition as a fraction of (b - a). Ignored if
        soft=False. Smaller values approach the hard partition; larger
        values smear the regions together.

    Returns
    -------
    Sigma_hat : (p, p) symmetric PSD covariance estimate.

    Notes
    -----
    The "bulk mean of LOO" target collapses the entire bulk to a single
    plateau. This matches the §7.2 prescription "pool aggressively" and is
    the mode-collapsed limit of weighted isotonic regression with very
    small weights inside the bulk. For populations whose true bulk
    eigenvalues are not actually constant (e.g. AR(1), Smooth) this is
    biased but low-variance; for plateau populations (Bai-Silverstein)
    it is approximately correct in expectation.

    Multi-plateau limitation. If the population spectrum has more than one
    plateau inside the MP bulk -- e.g. on Bai-Silverstein at moderate c
    where both the population-3 plateau and the population-1 plateau land
    inside [a, b] -- the estimator collapses both into a single shared
    bulk mean. The two plateaus fuse. This is intentional under the
    "noise-dominated bulk: pool aggressively" rule but trades resolution
    for variance reduction. For multi-plateau populations whose plateaus
    are well-separated by sample MP spread, the regular GapPAVA-LOO is
    more appropriate.
    """
    n, p = X.shape
    c = p / n
    loo_eigs, _var, V, pca_eigs = _loo_eigvals_with_variance(X)

    sigma2 = _robust_sigma2(pca_eigs)
    a, b = _mp_edges(c)
    normed = pca_eigs / sigma2
    a_eig = a * sigma2  # lower MP edge in eigenvalue (not normalised) scale
    b_eig = b * sigma2  # upper MP edge in eigenvalue scale

    if soft:
        width = max(transition * (b - a), 1e-6)
        above_w, in_bulk_w, below_w = _mp_soft_membership(normed, a, b, width)
    else:
        above_w   = (normed > b).astype(float)
        in_bulk_w = ((normed >= a) & (normed <= b)).astype(float)
        below_w   = (normed < a).astype(float) if c < 1.0 else np.zeros(p)
        # In the hard case, ensure exactly one region per eigenvalue.
        # (Numerical equality at edges resolves to in_bulk by construction.)

    # Bulk-mean target value, weighted by bulk membership.
    bulk_mass = float(in_bulk_w.sum())
    if bulk_mass > 1e-12:
        bulk_value = float((in_bulk_w * loo_eigs).sum() / bulk_mass)
    else:
        bulk_value = float(np.mean(loo_eigs))

    target = (
        above_w   * loo_eigs
        + in_bulk_w * bulk_value
        + below_w * a_eig
    )

    # Non-increasing non-negative projection
    v = _pava_nonneg(target)
    return _reconstruct(V, v)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Two new estimators ready for registration. Not added to the active
# benchmark NEW_ESTIMATORS dict here; activate via:
#
#   from estimators_v2 import NEW_ESTIMATORS
#   from estimators_mp import mp_weighted_pava_loo, mp_bulk_pooling
#   NEW_ESTIMATORS["MP-Weighted-PAVA"] = mp_weighted_pava_loo
#   NEW_ESTIMATORS["MP-Bulk-Pooling"]  = mp_bulk_pooling
#
# This keeps the active multivariate-t render free of new estimator entries
# while it is mid-flight; otherwise rep counts for the new estimators would
# start from zero on every cell already at 500 reps for the existing ones.

MP_ESTIMATORS = {
    "MP-Weighted-PAVA": mp_weighted_pava_loo,
    "MP-Bulk-Pooling":  mp_bulk_pooling,
}
