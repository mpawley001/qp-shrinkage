"""
Bai-Silverstein 20/40/40 benchmark in the Ledoit-Wolf conventions.

Two loss functions:
  * Frobenius loss (LW2012 eq 2.2):  L^FR = (1/p) * ||Sigma_hat - Sigma||_F^2
  * MV loss       (LW2020 eq 2.1):  L^MV = Tr(S_h^-1 S S_h^-1)/p /
                                           (Tr(S_h^-1)/p)^2 - 1/(Tr(S^-1)/p)

For both losses the PRIAL denominator is the *finite-sample* rotation-
equivariant oracle S*_n defined in (LW2020 eq 2.3):
    S*_n = sum_i (u_i' Sigma u_i) u_i u_i'
where u_i are the sample eigenvectors. By construction PRIAL(S*_n) = 100%.

For c >= 1 the sample covariance is singular. The MV loss uses a Moore-
Penrose pseudoinverse in that regime; the column is flagged in the
caption. Frobenius loss is well-defined at all c.
"""

from __future__ import annotations

import json
import time

import numpy as np

from estimators import ESTIMATORS


# ------------------------------------------------------------------
# Losses
# ------------------------------------------------------------------

def frob_loss(Sigma_hat: np.ndarray, Sigma: np.ndarray) -> float:
    """Scaled Frobenius loss (LW2012 eq 2.2 / LW2020 eq 2.4)."""
    diff = Sigma_hat - Sigma
    p = Sigma.shape[0]
    return float(np.sum(diff * diff) / p)


def mv_loss(Sigma_hat: np.ndarray, Sigma: np.ndarray, Sigma_inv: np.ndarray) -> float:
    """Minimum-variance loss (LW2020 eq 2.1).
    Uses pseudoinverse for Sigma_hat (handles rank-deficient case).
    """
    p = Sigma.shape[0]
    Sigma_hat = 0.5 * (Sigma_hat + Sigma_hat.T)
    try:
        S_hat_inv = np.linalg.inv(Sigma_hat)
    except np.linalg.LinAlgError:
        S_hat_inv = np.linalg.pinv(Sigma_hat)
    num = np.trace(S_hat_inv @ Sigma @ S_hat_inv) / p
    den = (np.trace(S_hat_inv) / p) ** 2
    term1 = num / den if den > 0 else np.nan
    term2 = 1.0 / (np.trace(Sigma_inv) / p)
    return float(term1 - term2)


# ------------------------------------------------------------------
# Oracle and population
# ------------------------------------------------------------------

def oracle_star(X: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    S = (X.T @ X) / n
    S = 0.5 * (S + S.T)
    _, U = np.linalg.eigh(S)
    d_star = np.einsum("ji,jk,ki->i", U, Sigma, U)
    return (U * d_star[None, :]) @ U.T


def make_bs_pop(p: int, seed: int) -> np.ndarray:
    k20 = int(round(0.20 * p))
    k40a = int(round(0.40 * p))
    k40b = p - k20 - k40a
    eigs = np.array([1.0] * k20 + [3.0] * k40a + [10.0] * k40b)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    Sigma = (Q * eigs) @ Q.T
    return 0.5 * (Sigma + Sigma.T)


def make_ar1_pop(p: int, seed: int, rho: float = 0.7) -> np.ndarray:
    """AR(1) covariance with correlation parameter rho, rotated by a
    Haar-random orthogonal matrix to defeat coordinate-aligned targets.

    Sigma_ij (pre-rotation) = rho ** |i - j|. Eigenvalues decay smoothly
    from a large top mass to a long tail of small values, which
    complements the discrete 20/40/40 Bai-Silverstein spectrum used in
    the main benchmark.
    """
    idx = np.arange(p)
    base = rho ** np.abs(idx[:, None] - idx[None, :])
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    Sigma = Q @ base @ Q.T
    return 0.5 * (Sigma + Sigma.T)


def make_linear_pop(p: int, seed: int, lo: float = 1.0, hi: float = 10.0) -> np.ndarray:
    """Linear-ramp population: eigenvalues linearly spaced from `hi` down to
    `lo`, rotated by a Haar-random orthogonal matrix.

    Strictly monotone, zero ties, no spikes. The cleanest foil to the
    Bai-Silverstein staircase: if QP still works here, its mechanism is more
    general than "plateau-exploiter"; if it collapses, the plateau
    assumption was load-bearing.
    """
    eigs = np.linspace(hi, lo, p)  # descending
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Q, _ = np.linalg.qr(A)
    Sigma = (Q * eigs) @ Q.T
    return 0.5 * (Sigma + Sigma.T)


def sample_mvn(Sigma: np.ndarray, n: int, rng: np.random.Generator):
    p = Sigma.shape[0]
    L = np.linalg.cholesky(Sigma + 1e-12 * np.eye(p))
    Z = rng.standard_normal((n, p))
    return Z @ L.T


def sample_mvt(Sigma: np.ndarray, n: int, df: int, rng: np.random.Generator):
    """Multivariate-t with `df` degrees of freedom and population covariance Sigma.

    A standard multivariate-t with scale matrix S has covariance S * df/(df - 2).
    To make the population covariance equal Sigma we use scale = Sigma * (df-2)/df,
    so the comparison across distributions is "same Sigma, heavier tails" rather
    than "same scale matrix, different scaling". Requires df > 2.
    """
    if df <= 2:
        raise ValueError(f"sample_mvt requires df > 2 (got df={df}); covariance is undefined.")
    p = Sigma.shape[0]
    scale = (df - 2) / df * Sigma
    L = np.linalg.cholesky(scale + 1e-12 * np.eye(p))
    Z = rng.standard_normal((n, p))
    chi2 = rng.chisquare(df, size=n)
    # X_i = (mu) + sqrt(df / chi2_i) * L Z_i
    return (Z @ L.T) * np.sqrt(df / chi2)[:, None]


def sample_contam(
    Sigma: np.ndarray, n: int, eps: float, k: float, rng: np.random.Generator
):
    """Tukey-Huber contamination: (1-eps) of obs from N(0, Sigma_clean), eps from
    N(0, k * Sigma_clean). Sigma_clean is chosen so that the *population covariance
    of the mixture* equals Sigma exactly.

    Population covariance of the mixture is (1 - eps + eps * k) * Sigma_clean,
    so set Sigma_clean = Sigma / (1 - eps + eps * k). Standard "outlier inflation"
    parameterisation: eps in (0, 1), k > 1.
    """
    if not 0.0 < eps < 1.0:
        raise ValueError(f"sample_contam requires 0 < eps < 1 (got eps={eps}).")
    if k <= 0:
        raise ValueError(f"sample_contam requires k > 0 (got k={k}).")
    p = Sigma.shape[0]
    factor = 1.0 - eps + eps * k
    Sigma_clean = Sigma / factor
    L = np.linalg.cholesky(Sigma_clean + 1e-12 * np.eye(p))
    is_outlier = rng.binomial(1, eps, size=n).astype(bool)
    Z = rng.standard_normal((n, p))
    X = Z @ L.T
    # Outlier rows get an extra sqrt(k) scaling so their cov is k * Sigma_clean.
    if is_outlier.any():
        X[is_outlier] *= np.sqrt(k)
    return X


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------

def run(
    p: int = 40,
    c_values=(0.10, 0.30, 0.50, 0.95, 1.00, 1.10, 2.00),
    n_reps: int = 150,
    pop_seed: int = 0,
    master_seed: int = 1,
    verbose: bool = True,
):
    Sigma = make_bs_pop(p=p, seed=pop_seed)
    Sigma_inv = np.linalg.inv(Sigma)

    names = list(ESTIMATORS.keys())
    # "FSOPT" (= S*_n) tracked separately.
    columns = names + ["FSOPT"]
    prial_fr = {c: {name: 0.0 for name in columns} for c in c_values}
    prial_mv = {c: {name: 0.0 for name in columns} for c in c_values}
    mean_fr = {c: {name: 0.0 for name in columns} for c in c_values}
    mean_mv = {c: {name: 0.0 for name in columns} for c in c_values}

    for c in c_values:
        n = int(round(p / c))
        if verbose:
            print(f"\n--- c = {c:.2f}  (p={p}, n={n}) ---", flush=True)
        t0 = time.time()
        fr = {name: np.zeros(n_reps) for name in columns}
        mv = {name: np.zeros(n_reps) for name in columns}
        rng = np.random.default_rng(master_seed * 10000 + int(c * 1000))
        for r in range(n_reps):
            X = sample_mvn(Sigma, n, rng)
            # Oracle S*_n
            Sstar = oracle_star(X, Sigma)
            fr["FSOPT"][r] = frob_loss(Sstar, Sigma)
            mv["FSOPT"][r] = mv_loss(Sstar, Sigma, Sigma_inv)
            for name, est in ESTIMATORS.items():
                S_hat = est(X)
                fr[name][r] = frob_loss(S_hat, Sigma)
                mv[name][r] = mv_loss(S_hat, Sigma, Sigma_inv)
        dt = time.time() - t0
        if verbose:
            print(f"  ({n_reps} reps in {dt:.1f}s)", flush=True)
        # PRIAL with S*_n denominator.
        fr_sample = fr["Sample"].mean()
        fr_star = fr["FSOPT"].mean()
        mv_sample = mv["Sample"].mean()
        mv_star = mv["FSOPT"].mean()
        for name in columns:
            mean_fr[c][name] = float(fr[name].mean())
            mean_mv[c][name] = float(mv[name].mean())
            df_fr = fr_sample - fr_star
            df_mv = mv_sample - mv_star
            prial_fr[c][name] = (
                100.0 * (fr_sample - mean_fr[c][name]) / df_fr if abs(df_fr) > 1e-12 else np.nan
            )
            prial_mv[c][name] = (
                100.0 * (mv_sample - mean_mv[c][name]) / df_mv if abs(df_mv) > 1e-12 else np.nan
            )
        if verbose:
            print("  Frob PRIAL (%):",
                  "  ".join(f"{name}={prial_fr[c][name]:6.2f}" for name in columns))
            print("  MV   PRIAL (%):",
                  "  ".join(f"{name}={prial_mv[c][name]:6.2f}" for name in columns))

    return {
        "names": columns,
        "c_values": list(c_values),
        "prial_fr": prial_fr,
        "prial_mv": prial_mv,
        "mean_fr": mean_fr,
        "mean_mv": mean_mv,
    }


def jsonify(d):
    return {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in d.items()}


if __name__ == "__main__":
    result = run(n_reps=1000)
    with open("benchmark_lw_results.json", "w") as f:
        json.dump(
            {
                "names": result["names"],
                "c_values": result["c_values"],
                "prial_fr": jsonify(result["prial_fr"]),
                "prial_mv": jsonify(result["prial_mv"]),
                "mean_fr": jsonify(result["mean_fr"]),
                "mean_mv": jsonify(result["mean_mv"]),
            },
            f,
            indent=2,
        )
    print("\nSaved benchmark_lw_results.json")
