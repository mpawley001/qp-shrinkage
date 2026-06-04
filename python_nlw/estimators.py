"""
Covariance estimators used in the Bai-Silverstein benchmark.

All estimators take X of shape (n, p) -- observations in rows -- and return
a (p, p) symmetric positive semi-definite estimate of the covariance.

Conventions:
  * The data are assumed to have true zero mean. We do NOT internally
    re-centre (to match Ledoit-Wolf's reference convention and avoid an
    artificial zero eigenvalue at p == n).
  * Sample covariance uses 1/n normalisation.
"""

from __future__ import annotations

import numpy as np

from nlw_analytical import nlw_analytical_cov


# --- pure-numpy antitonic PAVA (replaces sklearn.isotonic) -----------------

def _antitonic_pava(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators for non-increasing regression (pure numpy).

    Returns the largest non-increasing sequence that minimises the sum of
    squared deviations from y, clipped to be non-negative.
    """
    y = np.maximum(y, 0.0)
    # Each block stores [sum_of_values, count].
    blocks: list[list[float]] = [[float(v), 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] < blocks[i + 1][0] / blocks[i + 1][1]:
            # Violation: merge with right neighbour.
            blocks[i][0] += blocks[i + 1][0]
            blocks[i][1] += blocks[i + 1][1]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1  # check the newly merged block against its left neighbour
        else:
            i += 1
    # Expand blocks back to p values.
    result: list[float] = []
    for s, c in blocks:
        result.extend([s / c] * int(c))
    return np.array(result)


# --- sample covariance ------------------------------------------------------

def sample_cov(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    S = (X.T @ X) / n
    return 0.5 * (S + S.T)


# --- linear Ledoit-Wolf (2004) ---------------------------------------------

def linear_lw_cov(X: np.ndarray) -> np.ndarray:
    """Linear Ledoit-Wolf 2004 toward the scaled identity target
    T = (trace(S)/p) I.

    This is the closed-form oracle: alpha is the ratio of estimated
    noise in S to estimated distance of S from T, computed from the
    fourth moments of the data (no resampling). Implements the Schafer
    & Strimmer notation with the canonical LW2004 target.
    """
    n, p = X.shape
    S = (X.T @ X) / n
    S = 0.5 * (S + S.T)
    mu = np.trace(S) / p
    # Frobenius norm squared of S - mu*I
    d2 = np.linalg.norm(S - mu * np.eye(p), ord="fro") ** 2

    # Estimated variance of the sample covariance entries:
    # b2_hat = (1/n^2) sum_k ||x_k x_k^T - S||_F^2
    # Vectorised: for each observation compute outer product residual.
    XX = X[:, :, None] * X[:, None, :]  # (n, p, p)
    diffs = XX - S[None, :, :]
    b2 = (diffs ** 2).sum(axis=(1, 2)).mean() / n
    b2 = min(b2, d2)  # clip to honest Frobenius bound

    alpha = b2 / d2 if d2 > 0 else 1.0
    alpha = float(np.clip(alpha, 0.0, 1.0))
    Sigma_hat = (1.0 - alpha) * S + alpha * mu * np.eye(p)
    return 0.5 * (Sigma_hat + Sigma_hat.T)


# --- Schafer-Strimmer (2005): shrink correlations toward zero, leave
#     diagonals alone. Implements target T = diag(var) in covariance terms.

def schafer_strimmer_cov(X: np.ndarray) -> np.ndarray:
    n, p = X.shape
    # Work on centred data for correlations, but keep 1/n normalisation
    # consistent with our other estimators.
    Xc = X - X.mean(axis=0, keepdims=True)
    # Sample standard deviations (1/(n-1)) for correlation scaling.
    sd = np.sqrt(np.sum(Xc ** 2, axis=0) / (n - 1))
    sd = np.where(sd > 0, sd, 1.0)
    Z = Xc / sd  # standardised data
    # Sample correlation matrix.
    R = (Z.T @ Z) / (n - 1)
    np.fill_diagonal(R, 1.0)

    # Estimate shrinkage intensity for correlations.
    # lambda_hat = sum_{i!=j} Var(r_ij) / sum_{i!=j} r_ij^2
    W = Z[:, :, None] * Z[:, None, :]  # (n, p, p)  per-obs standardised outer
    W_bar = W.mean(axis=0)              # (p, p)
    W_dev = W - W_bar[None, :, :]
    var_r = (W_dev ** 2).sum(axis=0) * (n / (n - 1) ** 3)
    off = ~np.eye(p, dtype=bool)
    num = var_r[off].sum()
    den = (R[off] ** 2).sum()
    lam = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 1.0

    R_shrunk = (1.0 - lam) * R + lam * np.eye(p)
    Sigma_hat = R_shrunk * sd[:, None] * sd[None, :]
    return 0.5 * (Sigma_hat + Sigma_hat.T)


# --- QP shrinkage (monotone-only, PAVA) ------------------------------------

def _loo_eigenvalues(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute leave-one-out eigenvalues and the full-sample eigenvectors.

    Returns (loo_eigs, V) where loo_eigs is (p,) sorted by full-sample
    eigenvalue rank (so rank i corresponds to the i-th largest full-sample
    eigenvalue), and V is the full-sample eigenvector matrix with the same
    column order.
    """
    n, p = X.shape
    # Full-sample eigen-decomposition.
    S_full = (X.T @ X) / n
    S_full = 0.5 * (S_full + S_full.T)
    eigvals_full, eigvecs_full = np.linalg.eigh(S_full)
    # Sort descending.
    order = np.argsort(-eigvals_full)
    V = eigvecs_full[:, order]

    # For each held-out observation, compute leave-one-out PCA axes and
    # project the held-out point. Accumulate variance per axis.
    rank_sums = np.zeros(p)
    rank_counts = np.zeros(p)
    for i in range(n):
        mask = np.arange(n) != i
        Xm = X[mask]
        nm = n - 1
        Sm = (Xm.T @ Xm) / nm
        Sm = 0.5 * (Sm + Sm.T)
        ew, ev = np.linalg.eigh(Sm)
        order_m = np.argsort(-ew)
        Vm = ev[:, order_m]
        # Align Vm columns to V columns by |inner product| matching.
        sim = np.abs(V.T @ Vm)  # (p, p)
        assigned = -np.ones(p, dtype=int)
        used = np.zeros(p, dtype=bool)
        pairs = np.array(np.unravel_index(np.argsort(-sim, axis=None), sim.shape)).T
        for (a, b) in pairs:
            if assigned[a] == -1 and not used[b]:
                assigned[a] = b
                used[b] = True
                if (assigned != -1).all():
                    break
        x_held = X[i]
        proj = Vm[:, assigned].T @ x_held  # (p,)
        rank_sums += proj ** 2
        rank_counts += 1.0

    loo_eigs = rank_sums / rank_counts
    return loo_eigs, V


def qp_shrunk_cov(X: np.ndarray) -> np.ndarray:
    """QP shrinkage (monotone-only) via PAVA on LOO eigenvalues."""
    loo_eigs, V = _loo_eigenvalues(X)
    v_shrunk = _antitonic_pava(loo_eigs)
    Sigma_hat = (V * v_shrunk[None, :]) @ V.T
    return 0.5 * (Sigma_hat + Sigma_hat.T)


# --- Nonlinear Ledoit-Wolf 2020 analytical (wrapper) -----------------------

def nlw_analytical(X: np.ndarray) -> np.ndarray:
    return nlw_analytical_cov(X)


ESTIMATORS = {
    "Sample": sample_cov,
    "Linear LW": linear_lw_cov,
    "Strimmer": schafer_strimmer_cov,
    "NLW (2020)": nlw_analytical,
    "QP": qp_shrunk_cov,
}
