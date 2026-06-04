"""
New covariance estimators for the comparison run.

All estimators take X of shape (n, p) -- observations in rows -- and return
a (p, p) symmetric positive semi-definite estimate of the covariance.
Data are assumed to have true zero mean (matches existing harness convention).

Estimators implemented here:

  pava_loo                         monotone projection of LOO eigenvalues
                                   (closed form via PAVA; same as `PAVA` in
                                   the legacy `estimators.py` -- kept here
                                   to keep the new comparison self-contained)

  monotone_sample_anchor           weighted blend of sample (PCA) eigenvalues
                                   and LOO eigenvalues, with global weight
                                   chosen by a Ledoit-Wolf 2004 style
                                   bias-variance rule, then PAVA + non-neg

  hybrid_nlw_anchor                weighted blend of NLW (analytical 2020)
                                   eigenvalues and LOO eigenvalues, with the
                                   analogous LW-style global weight, then
                                   PAVA + non-neg

  gap_informed_pava_loo            PAVA on LOO with the monotone constraint
                                   replaced by a gap-weighted total-variation
                                   penalty (small sample gap -> large penalty
                                   for v_{j-1} - v_j, encouraging within-block
                                   flatness; large gap -> small penalty,
                                   permitting jumps)

  gap_informed_hybrid              hybrid_nlw_anchor with the same gap-weighted
                                   TV machinery in place of vanilla PAVA

  rerank_loo                       sort LOO descending, permute the columns
                                   of V to match, reconstruct.  No PAVA
                                   needed: the sorted sequence is already
                                   monotone non-increasing, so PAVA is a
                                   no-op.

The shared LOO + variance estimator and the LW-style alpha computation are
factored into helpers at the top of the file.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression

# NLW (2020) analytical shrinker — patched variant.
# The original nlw_analytical.py re-centres X internally; for n <= p this
# induces a spurious zero eigenvalue (the rank loss from removing the mean
# direction), which the shrinker's p<=n branch cannot distinguish from a
# real small eigenvalue and which propagates into NLW-anchored estimators
# (Hybrid(NLW+LOO), GapHybrid) as a near-singular anchor near c = 1. The
# canonical NLW (2020) R column in the benchmark uses `nlshrink::
# nlshrink_cov`, which expects zero-mean input and does NOT re-centre — so
# the benchmark's "NLW (2020)" row never saw this bug, but the in-module
# Python NLW used by GapHybrid did. nlw_analytical_patched.py drops the
# internal re-centring (the benchmark's `sample_mvn` produces zero-mean
# data already) and is the correct anchor for the hybrid estimators.
from nlw_analytical_patched import _analytical_shrink_eigenvalues


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _sample_eig(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (S, sample_eigvals_desc, sample_eigvecs_desc).

    Data are zero-mean; S = X'X / n with 1/n normalisation.
    """
    n = X.shape[0]
    S = (X.T @ X) / n
    S = 0.5 * (S + S.T)
    eigvals, eigvecs = np.linalg.eigh(S)        # ascending
    order = np.argsort(-eigvals)
    return S, eigvals[order], eigvecs[:, order]


# ---------------------------------------------------------------------------
# LOO cache — avoids redundant n-fold eigendecompositions when multiple
# estimators call _loo_eigvals_with_variance on the same X in the same rep.
# Key: (X.data.tobytes(), X.shape).  The cache holds at most one entry and
# is automatically invalidated when X changes.  A full-basis entry (from a
# return_loo_basis=True call) also services subsequent return_loo_basis=False
# calls on the same X.
# ---------------------------------------------------------------------------
_loo_cache: dict = {}
_loo_cache_stats: dict = {"hits": 0, "misses": 0}


def clear_loo_cache():
    """Flush the LOO cache.  Call between reps if desired, though stale
    entries are harmless — they just consume memory until the next X
    replaces them."""
    _loo_cache.clear()


def loo_cache_stats():
    """Return (hits, misses) since last clear_loo_cache_stats()."""
    return _loo_cache_stats["hits"], _loo_cache_stats["misses"]


def clear_loo_cache_stats():
    _loo_cache_stats["hits"] = 0
    _loo_cache_stats["misses"] = 0


def _loo_eigvals_with_variance(
    X: np.ndarray,
    return_loo_basis: bool = False,
):
    """Compute LOO eigenvalues and per-position variance across LOO replicates.

    For each held-out point i, drop it, eigen-decompose the remaining n-1
    rows, align the LOO eigenvectors to the full-sample V by greedy
    |inner-product| matching, and project the held-out point. The squared
    projection on aligned axis j is the rank-i contribution to position j.

    Parameters
    ----------
    X : (n, p) data matrix, assumed zero-mean.
    return_loo_basis : if True, also return the list of n per-fold
        eigenvector matrices, each already column-permuted into alignment
        with the full-sample V (i.e. column j of loo_basis[i] is the
        fold-i eigenvector matched to full-sample axis j). This is the
        "Object 3" byproduct that the stability-weighted estimators need;
        ordinary callers leave it False and the behaviour is unchanged.

    Returns
    -------
    loo_eigs : (p,) mean of squared projections per position
    var_loo  : (p,) sample variance (1/n) of squared projections per position
    V        : (p, p) full-sample eigenvectors, sorted by descending sample eigenvalue
    pca_eigs : (p,) full-sample eigenvalues, descending
    loo_basis : list of n (p, p) aligned per-fold eigenvector matrices
        (only when return_loo_basis=True)
    """
    # --- cache lookup ---------------------------------------------------
    # Match on a data FINGERPRINT only: shape + a few element values + the
    # sum. Do NOT short-circuit on id(X): Python reuses the memory address
    # of a garbage-collected array, so a *different* X (e.g. a different
    # c-value under the reticulate R->Python bridge) can land at the same
    # id as a previously-cached array and wrongly hit the cache, returning
    # a stale LOO result for the wrong data. The fingerprint distinguishes
    # genuinely different X (different shape and/or sum) reliably, while
    # still giving an O(1) hit when several estimators run on the same X
    # within one replicate.
    _xid = id(X)
    _fingerprint = (X.shape, X[0, 0], X[-1, -1], X[0, -1], float(np.sum(X)))
    cached = _loo_cache.get("result")
    if cached is not None:
        c_id, c_fp, c_loo, c_var, c_V, c_pca, c_basis = cached
        if _fingerprint == c_fp:
            _loo_cache_stats["hits"] += 1
            if return_loo_basis:
                return c_loo, c_var, c_V, c_pca, c_basis
            return c_loo, c_var, c_V, c_pca

    _loo_cache_stats["misses"] += 1

    # --- full computation -----------------------------------------------
    n, p = X.shape
    S, pca_eigs, V = _sample_eig(X)

    # Precompute X^T X once; each fold's scatter is a rank-1 downdate:
    #   (n-1) * S_{-i} = n*S - x_i x_i^T
    # This is O(p^2) per fold instead of O(np^2).
    XtX = X.T @ X                          # = n * S

    contribs = np.zeros((n, p))
    # Always compute loo_basis when running from scratch so the cached
    # entry can service both return_loo_basis=True and False callers.
    loo_basis = []
    nm = n - 1
    for i in range(n):
        xi = X[i]
        Sm = (XtX - np.outer(xi, xi)) / nm
        Sm = 0.5 * (Sm + Sm.T)
        ew, ev = np.linalg.eigh(Sm)
        order_m = np.argsort(-ew)
        Vm = ev[:, order_m]
        # Greedy alignment of Vm columns to V columns by |inner product|.
        sim = np.abs(V.T @ Vm)
        assigned = -np.ones(p, dtype=int)
        used = np.zeros(p, dtype=bool)
        pairs = np.array(np.unravel_index(np.argsort(-sim, axis=None), sim.shape)).T
        for a, b in pairs:
            if assigned[a] == -1 and not used[b]:
                assigned[a] = b
                used[b] = True
                if (assigned != -1).all():
                    break
        Vm_aligned = Vm[:, assigned]       # (p, p) aligned to full-sample V
        proj = Vm_aligned.T @ X[i]         # (p,)
        contribs[i] = proj ** 2
        loo_basis.append(Vm_aligned)

    loo_eigs = contribs.mean(axis=0)
    # Variance of the n squared-projection values per position.  Using ddof=1
    # gives an unbiased estimate of Var across replicates; we then divide by
    # n to get the variance of the *mean*.  This is the right variance to
    # plug into the LW alpha formula because loo_eigs is itself the mean.
    var_loo = contribs.var(axis=0, ddof=1) / n

    # --- store in cache (single entry, auto-evicts previous) ------------
    _loo_cache.clear()
    _loo_cache["result"] = (_xid, _fingerprint, loo_eigs, var_loo, V, pca_eigs, loo_basis)

    if return_loo_basis:
        return loo_eigs, var_loo, V, pca_eigs, loo_basis
    return loo_eigs, var_loo, V, pca_eigs


def _lw_alpha(target_anchor: np.ndarray,
              loo_eigs: np.ndarray,
              var_loo: np.ndarray) -> float:
    """Ledoit-Wolf 2004 style global weight.

    alpha = sum(Var(loo_j)) / ||anchor - loo||^2

    Interpretation: weight on the (biased, low-variance) anchor.
      large LOO noise         -> alpha ~ 1, lean on anchor
      anchor far from LOO     -> alpha ~ 0, lean on LOO

    Clipped to [0, 1].
    """
    num = float(var_loo.sum())
    den = float(np.sum((target_anchor - loo_eigs) ** 2))
    if den <= 1e-12:
        return 1.0
    return float(np.clip(num / den, 0.0, 1.0))


def _pava_nonneg(target: np.ndarray,
                 weights: np.ndarray | None = None) -> np.ndarray:
    """Closed-form monotone non-increasing projection with v >= 0.

    sklearn's IsotonicRegression with increasing=False, y_min=0 gives
    exactly this.

    Parameters
    ----------
    target  : (p,) sequence to project.
    weights : optional (p,) per-position weights for a heteroskedastic
        (weighted) isotonic fit. When None the fit is unweighted and the
        result is identical to the original behaviour; pooled blocks then
        use simple means. With weights, pooled blocks use weighted means
        sum(w_j t_j) / sum(w_j) — this is what the stability-weighted
        estimators rely on. Passing weights of all ones is equivalent to
        passing None.
    """
    p = target.size
    ir = IsotonicRegression(increasing=False, y_min=0.0)
    return ir.fit_transform(np.arange(p), target, sample_weight=weights)


def _reconstruct(V: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Σ̂ = V diag(v) V^T, symmetrised."""
    Sigma_hat = (V * v[None, :]) @ V.T
    return 0.5 * (Sigma_hat + Sigma_hat.T)


def _nlw_eigvals(pca_eigs_desc: np.ndarray, n: int) -> np.ndarray:
    """Run the LW2020 analytical nonlinear shrinker on sample eigenvalues.

    Input is descending; the shrinker expects ascending. Returns the shrunk
    eigenvalues in descending order (aligned to V).
    """
    asc = pca_eigs_desc[::-1]
    d_asc = _analytical_shrink_eigenvalues(asc, n=n)
    return d_asc[::-1].copy()


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def pava_loo(X: np.ndarray) -> np.ndarray:
    """PAVA on LOO eigenvalues (no anchor)."""
    loo_eigs, _var, V, _pca = _loo_eigvals_with_variance(X)
    v = _pava_nonneg(loo_eigs)
    return _reconstruct(V, v)


def monotone_sample_anchor(X: np.ndarray) -> np.ndarray:
    """Sample-anchored monotone shrinkage with LW-style global weight.

    target = alpha * lambda_PCA + (1 - alpha) * lambda_LOO,
    alpha  = sum(Var(loo_j)) / ||PCA - LOO||^2,
    v      = PAVA(target, monotone non-increasing, v >= 0).
    """
    loo_eigs, var_loo, V, pca_eigs = _loo_eigvals_with_variance(X)
    alpha = _lw_alpha(pca_eigs, loo_eigs, var_loo)
    target = alpha * pca_eigs + (1.0 - alpha) * loo_eigs
    v = _pava_nonneg(target)
    return _reconstruct(V, v)


def hybrid_nlw_anchor(X: np.ndarray) -> np.ndarray:
    """NLW-anchored monotone shrinkage with LW-style global weight.

    target = gamma * lambda_NLW + (1 - gamma) * lambda_LOO,
    gamma  = sum(Var(loo_j)) / ||NLW - LOO||^2,
    v      = PAVA(target, monotone non-increasing, v >= 0).
    """
    n = X.shape[0]
    loo_eigs, var_loo, V, pca_eigs = _loo_eigvals_with_variance(X)
    nlw_eigs = _nlw_eigvals(pca_eigs, n=n)
    gamma = _lw_alpha(nlw_eigs, loo_eigs, var_loo)
    target = gamma * nlw_eigs + (1.0 - gamma) * loo_eigs
    v = _pava_nonneg(target)
    return _reconstruct(V, v)


def rerank_loo(X: np.ndarray) -> np.ndarray:
    """Rerank: sort LOO descending, permute V columns to match, reconstruct.

    No PAVA: the sorted sequence is already monotone non-increasing, so
    PAVA is a no-op on it.  Useful as an alternative to PAVA's pooling --
    pooling is robust to LOO noise; reranking trusts the LOO ordering.
    """
    loo_eigs, _var, V, _pca = _loo_eigvals_with_variance(X)
    order = np.argsort(-loo_eigs)
    v_sorted = loo_eigs[order]
    V_perm = V[:, order]
    # Non-negativity hygiene.
    v_sorted = np.maximum(v_sorted, 0.0)
    return _reconstruct(V_perm, v_sorted)


# ---------------------------------------------------------------------------
# Gap-informed solvers
# ---------------------------------------------------------------------------

def _gap_informed_solve(target: np.ndarray, gap_eigs: np.ndarray) -> np.ndarray:
    """Solve

        minimize  ||v - target||^2 + lambda_reg * sum_j rho_j (v_{j-1} - v_j)
        subject to v_{j-1} >= v_j >= 0

    rho is the gap-aware penalty weight,

        rho_j = exp(-g_j / s_g),       s_g = median(|gaps|)

    where g_j = gap_eigs[j] - gap_eigs[j+1]. The gaps are computed from
    whichever eigenvalue sequence the caller passes (LOO eigenvalues by
    default). Unlike sample eigengaps, LOO gaps can be negative
    (monotonicity violations). The exponential handles this naturally:
    negative g_j -> rho_j > 1 -> extra pooling pressure at violations,
    which is correct behaviour (a violation signals the two positions
    belong to the same spectral block). Positive g_j -> rho_j < 1 ->
    less pooling, preserving genuine spectral breaks.

    lambda_reg is a small fraction of std(target) so the TV term refines
    plateau boundaries without dominating the L2 fit.

    Implementation: the KKT conditions of this QP reduce to ordinary PAVA
    on a shifted target. The shift absorbs the TV penalty gradient:
        shift_j = eta * (rho_j - rho_{j-1}) / 2
    with rho_0 = rho_p = 0 by convention. This is O(p) vs O(p^3) for a
    general QP solver, giving ~1000x speedup with identical solutions.
    """
    p = target.size
    gaps = gap_eigs[:-1] - gap_eigs[1:]               # (p-1,), can be negative
    if gaps.size == 0:
        return np.maximum(target, 0.0)

    s_g = float(np.median(np.abs(gaps))) + 1e-12
    rho = np.exp(-gaps / s_g)                         # > 1 at violations, < 1 at breaks
    rho = np.clip(rho, None, 5.0)                     # cap extreme values

    eta = 0.1 * float(np.std(target))

    # Shifted-target PAVA: absorb the TV penalty into the target
    shift = np.zeros(p)
    for j in range(p):
        rj = rho[j] if j < p - 1 else 0.0
        rjm1 = rho[j - 1] if j > 0 else 0.0
        shift[j] = eta * (rj - rjm1) / 2.0
    return _pava_nonneg(target - shift)


def gap_informed_pava_loo(X: np.ndarray) -> np.ndarray:
    """Gap-informed monotone projection of LOO eigenvalues.

    Same target as PAVA (LOO directly), but PAVA's hard pooling is
    replaced by a gap-weighted soft penalty: small sample gap -> large
    penalty for v_{j-1} - v_j, encouraging within-block flatness; large
    gap -> small penalty, permitting jumps.  Solved via shifted-target
    PAVA (see `_gap_informed_solve`).

    Gap weights use sample (PCA) eigengaps.
    """
    loo_eigs, _var, V, pca_eigs = _loo_eigvals_with_variance(X)
    v = _gap_informed_solve(loo_eigs, pca_eigs)
    return _reconstruct(V, v)


def newgappava(X: np.ndarray) -> np.ndarray:
    """NewGapPAVA: gap-weighted PAVA using LOO eigengaps.

    Identical to GapPAVA-LOO except gap weights are computed from the
    LOO eigenvalue sequence rather than the sample eigenvalues. LOO
    eigengaps can be negative (monotonicity violations); the exponential
    weight exp(-gap/s_g) naturally produces rho > 1 at violations,
    applying extra pooling pressure. This keeps the entire pipeline
    within the LOO framework, avoiding the Marchenko-Pastur spreading
    bias that distorts sample eigengaps.

    Benchmark name: "NewGapPAVA".
    """
    loo_eigs, _var, V, pca_eigs = _loo_eigvals_with_variance(X)
    v = _gap_informed_solve(loo_eigs, loo_eigs)
    return _reconstruct(V, v)


def gap_informed_hybrid(X: np.ndarray,
                        nlw_eigs_override: np.ndarray | None = None) -> np.ndarray:
    """Gap-informed NLW-anchored hybrid.

    Same EB-style weighted target as `hybrid_nlw_anchor`, but solved
    with the gap-aware soft TV penalty instead of vanilla PAVA.

    Parameters
    ----------
    X : (n, p) data matrix, zero-mean.
    nlw_eigs_override : optional length-p array of NLW-shrunk eigenvalues
        in *descending* order, aligned to the sample-V used inside this
        function. When supplied, this array is used as the NLW anchor and
        the in-module Python `_nlw_eigvals` is bypassed entirely. The R
        wrapper `est_gaphybrid_py` in simulations.qmd passes the
        eigenvalues of `nlshrink::nlshrink_cov(X)` here so the GapHybrid
        anchor matches the canonical "NLW (2020)" benchmark column
        numerically. When None, falls back to the in-module Python NLW
        (`_nlw_eigvals` via `nlw_analytical_patched`) — this preserves
        the function's standalone usability outside the benchmark.

        Caller's responsibility: ensure `nlw_eigs_override` is aligned to
        the sample-eigenvector basis V that this function will compute
        from X. NLW is rotation-equivariant, so the canonical pipeline
        (compute S = X'X/n, eigendecompose, shrink eigenvalues, leave
        eigenvectors untouched) produces a shrunk covariance whose
        eigendecomposition has the same V as the sample's — the override
        eigenvalues should come from that path.
    """
    n = X.shape[0]
    loo_eigs, var_loo, V, pca_eigs = _loo_eigvals_with_variance(X)
    if nlw_eigs_override is None:
        nlw_eigs = _nlw_eigvals(pca_eigs, n=n)
    else:
        nlw_eigs = np.asarray(nlw_eigs_override, dtype=float).ravel()
        if nlw_eigs.size != pca_eigs.size:
            raise ValueError(
                f"nlw_eigs_override length {nlw_eigs.size} does not match "
                f"p = {pca_eigs.size}"
            )
    gamma = _lw_alpha(nlw_eigs, loo_eigs, var_loo)
    target = gamma * nlw_eigs + (1.0 - gamma) * loo_eigs
    v = _gap_informed_solve(target, pca_eigs)
    return _reconstruct(V, v)


# ---------------------------------------------------------------------------
# Comparator estimators added for the JMLR paper: OAS and POET.
# ---------------------------------------------------------------------------

def oas_estimator(X: np.ndarray) -> np.ndarray:
    """Oracle-Approximating Shrinkage (Chen, Wiesel, Eldar, Hero 2010, eq 23).

    Linear shrinkage toward (tr(S)/p) * I with a Gaussian-derived intensity
    that approximates the oracle shrinkage value. Closed form, no iteration
    needed (the iterative formulation in the paper has a fixed point with
    this closed-form expression).

    Sigma_hat = (1 - rho) * S + rho * (tr(S)/p) * I,
    rho       = min{1, num/den},
    num       = (1 - 2/p) * tr(S^2) + tr(S)^2,
    den       = (n + 1 - 2/p) * (tr(S^2) - tr(S)^2 / p).
    """
    n, p = X.shape
    S = (X.T @ X) / n
    S = 0.5 * (S + S.T)

    trace_S = float(np.trace(S))
    trace_S2 = float(np.sum(S * S))   # tr(S^2) for symmetric S
    mu = trace_S / p

    num = (1.0 - 2.0 / p) * trace_S2 + trace_S ** 2
    den = (n + 1.0 - 2.0 / p) * (trace_S2 - trace_S ** 2 / p)
    if den <= 1e-12:
        rho = 1.0
    else:
        rho = min(num / den, 1.0)
        rho = max(rho, 0.0)

    Sigma_hat = (1.0 - rho) * S + rho * mu * np.eye(p)
    return 0.5 * (Sigma_hat + Sigma_hat.T)


def _eigenvalue_ratio_K(eigvals_desc: np.ndarray, k_max: int) -> int:
    """Ahn-Horenstein (2013) eigenvalue ratio test for the number of factors.

    K = argmax_{k <= k_max} lambda_k / lambda_{k+1}.

    Using 1-indexed ranks for clarity in the docstring; here eigvals_desc
    is 0-indexed.
    """
    k_max = max(1, min(k_max, eigvals_desc.size - 1))
    ratios = eigvals_desc[:k_max] / np.maximum(eigvals_desc[1:k_max + 1], 1e-12)
    return int(np.argmax(ratios)) + 1


def poet_estimator(X: np.ndarray, K: int | None = None,
                   threshold_C: float = 0.5,
                   k_max_frac: float = 0.4) -> np.ndarray:
    """POET: Principal Orthogonal complEment Thresholding.

    Fan, Liao, Mincheva (2013), JRSS-B. Approximate-factor-model estimator:

      1. Eigendecompose S; identify the K leading eigenvalues as the factor
         spikes and the remaining (p-K) as the residual bulk.
      2. Reconstruct the low-rank factor part F = U_K Lambda_K U_K^T.
      3. Compute residual R = S - F, then apply elementwise adaptive
         soft-thresholding to off-diagonal entries:
            tau_ij    = C * sqrt(R_ii * R_jj * log(p) / n)
            R_thr_ij  = sign(R_ij) * max(|R_ij| - tau_ij, 0)   (i != j)
            R_thr_ii  = R_ii                                   (diagonals untouched)
      4. POET estimator = F + R_thr.

    Parameters
    ----------
    K : int or None
        Number of factors. If None, selected by the eigenvalue-ratio test
        of Ahn-Horenstein (2013) over the top floor(k_max_frac * p) ranks.
    threshold_C : float
        Thresholding constant C in tau_ij. Fan et al. recommend C = 0.5
        as the default; can be tuned by cross-validation.
    k_max_frac : float
        Cap for the K search, expressed as a fraction of p.

    Notes
    -----
    POET is *not* rotation-equivariant; it explicitly assumes a sparse
    plus low-rank structure. We project the output onto the PSD cone if
    soft-thresholding produced a non-PSD result (rare but possible).
    """
    n, p = X.shape
    S = (X.T @ X) / n
    S = 0.5 * (S + S.T)

    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    if K is None:
        k_max = max(1, int(p * k_max_frac))
        K = _eigenvalue_ratio_K(eigvals, k_max)
    K = int(np.clip(K, 0, p - 1))

    # Low-rank factor part.
    if K > 0:
        U_K = eigvecs[:, :K]
        Lambda_K = eigvals[:K]
        F = (U_K * Lambda_K) @ U_K.T
    else:
        F = np.zeros((p, p))

    # Residual covariance.
    R = S - F

    # Adaptive thresholds. We need positive variances on the diagonal of R;
    # if a residual variance is non-positive (numerical noise on a tiny
    # eigenvalue), clip to a small positive value.
    R_diag = np.maximum(np.diag(R), 1e-12)
    tau = threshold_C * np.sqrt(np.outer(R_diag, R_diag) * np.log(max(p, 2)) / n)

    R_thr = np.sign(R) * np.maximum(np.abs(R) - tau, 0.0)
    # Keep diagonals untouched (don't threshold the residual variances).
    np.fill_diagonal(R_thr, np.diag(R))

    Sigma_hat = F + R_thr
    Sigma_hat = 0.5 * (Sigma_hat + Sigma_hat.T)

    # Project onto PSD cone if soft-thresholding produced a non-PSD result.
    eig_h, vec_h = np.linalg.eigh(Sigma_hat)
    if eig_h.min() < 1e-10:
        eig_h = np.maximum(eig_h, 1e-10)
        Sigma_hat = (vec_h * eig_h) @ vec_h.T
        Sigma_hat = 0.5 * (Sigma_hat + Sigma_hat.T)

    return Sigma_hat


# ---------------------------------------------------------------------------
# Robust baseline: regularised Tyler M-estimator
# ---------------------------------------------------------------------------

def tyler_lw(X: np.ndarray, max_iter: int = 200, tol: float = 1e-8) -> np.ndarray:
    """Regularised Tyler M-estimator with trace-rescaling to covariance scale.

    Tyler's M-estimator is the unique (up to scale) fixed point of

        M = (p/n) sum_i  x_i x_i^T / (x_i^T M^{-1} x_i)

    normalised to tr(M) = p.  It depends only on the directions
    x_i / ||x_i||_M, making it completely invariant to the radial
    distribution — hence robust to heavy tails by construction.

    For p/n >= 1 the unregularised estimator is not defined.  Following
    Chen, Wiesel & Hero (2011, IEEE TSP), we regularise the fixed-point
    iteration toward scaled identity:

        M_{k+1} = (1 - beta) * [(p/n) sum_i x_i x_i^T / d_i] + beta * I

    with beta chosen per the concentration ratio c = p/n:

        c < 1 :  beta = 0.01   (light stabilisation)
        c >= 1:  beta = 1 - 1/c + 0.01   (above the theoretical minimum
                 1 - 1/c needed for identifiability)

    After convergence the shape matrix (tr = p) is rescaled so that
    tr(M_hat) = tr(S), bringing it to covariance scale.

    References
    ----------
    Tyler (1987). A Distribution-Free M-Estimator of Multivariate Scatter.
        Ann. Statist.
    Chen, Wiesel, Hero (2011). Robust Shrinkage Estimation of
        High-Dimensional Covariance Matrices. IEEE TSP 59(9).
    """
    n, p = X.shape
    S = (X.T @ X) / n
    S = 0.5 * (S + S.T)
    trace_S = float(np.trace(S))

    # Regularisation intensity
    c_ratio = p / n
    if c_ratio >= 1.0:
        beta = 1.0 - 1.0 / c_ratio + 0.01
    else:
        beta = 0.01
    beta = min(beta, 0.99)

    # Initialise with identity (trace = p)
    M = np.eye(p, dtype=float)

    for _ in range(max_iter):
        # Mahalanobis distances: d_i = x_i^T M^{-1} x_i
        # Solve M z_i = x_i^T via Cholesky for speed + stability
        try:
            L = np.linalg.cholesky(M)
            Z = np.linalg.solve(L, X.T)        # (p, n)
            d = np.sum(Z ** 2, axis=0)          # (n,)
        except np.linalg.LinAlgError:
            M += 1e-6 * np.eye(p)
            M_inv = np.linalg.inv(M)
            d = np.sum((X @ M_inv) * X, axis=1)

        d = np.maximum(d, 1e-12)

        # Weighted scatter: (p/n) sum_i x_i x_i^T / d_i
        W = X / np.sqrt(d[:, None])             # (n, p)
        scatter = (p / n) * (W.T @ W)

        # Regularise toward identity
        M_new = (1.0 - beta) * scatter + beta * np.eye(p)
        M_new = 0.5 * (M_new + M_new.T)

        # Normalise to trace = p (shape matrix convention)
        M_new *= p / np.trace(M_new)

        # Convergence check
        rel_change = np.linalg.norm(M_new - M, 'fro') / max(
            np.linalg.norm(M, 'fro'), 1e-12
        )
        M = M_new
        if rel_change < tol:
            break

    # Rescale from shape (trace = p) to covariance scale (trace = trace(S))
    M_cov = M * (trace_S / p)
    return 0.5 * (M_cov + M_cov.T)


# ---------------------------------------------------------------------------
# Registry for the benchmark runner
# ---------------------------------------------------------------------------

NEW_ESTIMATORS = {
    "PAVA-LOO":           pava_loo,
    "Mono(PCA+LOO)":      monotone_sample_anchor,
    "Hybrid(NLW+LOO)":    hybrid_nlw_anchor,
    "GapPAVA-LOO":        gap_informed_pava_loo,
    "NewGapPAVA":         newgappava,
    "GapHybrid":          gap_informed_hybrid,
    "Rerank":             rerank_loo,
    "OAS":                oas_estimator,
    "POET":               poet_estimator,
    "Tyler-LW":           tyler_lw,
}
