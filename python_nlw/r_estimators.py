"""R-backed wrappers for the canonical reference estimators (alternative path).

NOTE: the canonical pipeline for the paper is in `paper/simulations.qmd`,
which orchestrates the benchmark from R chunks (calling R packages
directly for canonical comparators and Python via reticulate's `py$`
for the novel methods). That path avoids any rpy2 dependency and is
recommended.

This module exists as an *alternative*: if you'd rather drive the
benchmark from Python and call R via rpy2, the wrappers below have
the same `(X) -> Sigma_hat` signature as the rest of the pipeline and
can be plugged into `benchmark_v2.ALL_ESTIMATORS` directly. Same
numerical results either way; pick whichever toolchain you prefer.

For comparators with maintained R packages by the original authors, we
call the R implementation directly via rpy2 rather than reimplementing
in Python. This eliminates "is your reimplementation correct?" as a
reviewer question for the canonical comparators (LW2004, Strimmer, NLW,
POET).

Each wrapper has the signature (X: np.ndarray) -> np.ndarray matching
the existing `python_nlw/estimators.py` API, so they are drop-in
replacements in the benchmark registry.

Setup (one time):

    pip install rpy2

The user must also have R installed plus the three reference packages:

    install.packages(c("nlshrink", "corpcor", "POET"))

If rpy2 cannot find R, set R_HOME to the install path:

    export R_HOME=/path/to/R/install   # macOS/Linux
    set R_HOME=C:\Program Files\R\R-4.x.x   # Windows

Estimators wrapped here:
  linshrink_r  - LW2004 linear shrinkage; R nlshrink::linshrink_cov
  nlshrink_r   - LW2020 analytical nonlinear; R nlshrink::nlshrink_cov
  strimmer_r   - Schaefer-Strimmer; R corpcor::cov.shrink
  poet_r       - Fan-Liao-Mincheva POET; R POET::POET

Estimators NOT wrapped here (no canonical R implementation; remain
Python, in estimators_v2.py):
  OAS          - Chen et al. 2010 closed form (eq.~23)
  PAVA-LOO, GapPAVA-LOO, GapHybrid - novel methods of this paper
"""

from __future__ import annotations

import numpy as np

# rpy2 is the gateway to R from Python. Imports are guarded so the
# benchmark module can decide whether to register the R-backed estimators
# (they're only available if rpy2 + R + the three packages are present).
try:
    from rpy2.robjects import r, numpy2ri
    from rpy2.robjects.packages import importr
    numpy2ri.activate()

    _nlshrink = importr("nlshrink")
    _corpcor = importr("corpcor")
    _POET = importr("POET")

    R_AVAILABLE = True
    R_IMPORT_ERROR: Exception | None = None
except Exception as e:
    R_AVAILABLE = False
    R_IMPORT_ERROR = e
    _nlshrink = None
    _corpcor = None
    _POET = None


# ---------------------------------------------------------------------------
# Wrappers
# ---------------------------------------------------------------------------

def _require_r() -> None:
    if not R_AVAILABLE:
        raise RuntimeError(
            "rpy2 / R / required R packages not available. "
            "Install rpy2 (`pip install rpy2`) and R packages "
            "(`install.packages(c(\"nlshrink\",\"corpcor\",\"POET\"))`). "
            f"Original import error: {R_IMPORT_ERROR!r}"
        )


def linshrink_r(X: np.ndarray) -> np.ndarray:
    """LW2004 linear shrinkage via R `nlshrink::linshrink_cov`.

    Wraps the canonical implementation by Christian Yao (CRAN), which is
    benchmarked against Ledoit's published MATLAB code.
    """
    _require_r()
    out = _nlshrink.linshrink_cov(X)
    arr = np.asarray(out, dtype=float)
    return 0.5 * (arr + arr.T)


def nlshrink_r(X: np.ndarray) -> np.ndarray:
    """LW2020 analytical nonlinear shrinkage via R `nlshrink::nlshrink_cov`."""
    _require_r()
    out = _nlshrink.nlshrink_cov(X)
    arr = np.asarray(out, dtype=float)
    return 0.5 * (arr + arr.T)


def strimmer_r(X: np.ndarray) -> np.ndarray:
    """Schaefer-Strimmer shrinkage via R `corpcor::cov.shrink`.

    `cov.shrink` in corpcor is maintained by Korbinian Strimmer himself,
    so this is the definitive reference. By default it uses the diagonal-
    target form with both intensity and variance-shrinkage parameters
    estimated by the LW2004-style minimum-MSE rules in @schafer2005shrinkage.
    """
    _require_r()
    # `verbose=FALSE` suppresses the per-call lambda printout.
    out = _corpcor.cov_shrink(X, verbose=False)
    arr = np.asarray(out, dtype=float)
    return 0.5 * (arr + arr.T)


def poet_r(X: np.ndarray,
           K: int | None = None,
           threshold_C: float = 0.5,
           k_max_frac: float = 0.4) -> np.ndarray:
    """POET via R `POET::POET`.

    K is selected by the Ahn-Horenstein eigenvalue ratio test (the same
    rule the Python `poet_estimator` uses) to keep R and Python K choices
    aligned and avoid the `LamPCA not found` error that triggers when
    POET's built-in auto-selection (`K = -1`) returns 0 on weak factor
    structure.
    """
    _require_r()
    n, p = X.shape

    # Same K-selection rule as our Python implementation, computed here
    # in Python and passed to R as an explicit integer.
    if K is None:
        S = (X.T @ X) / n
        eig_desc = np.sort(np.linalg.eigvalsh(S))[::-1]
        k_max = max(1, int(p * k_max_frac))
        ratios = eig_desc[:k_max] / np.maximum(eig_desc[1:k_max + 1], 1e-12)
        K = max(1, int(np.argmax(ratios)) + 1)

    # POET expects Y as (p x n).
    Y = X.T
    out = _POET.POET(Y, K=int(K), C=float(threshold_C), thres="soft")
    sigma_y = np.asarray(out.rx2("SigmaY"), dtype=float)
    arr = 0.5 * (sigma_y + sigma_y.T)

    # POET output may be near-PSD but slightly indefinite from the soft
    # thresholding. Project onto the PSD cone if needed.
    eig_h, vec_h = np.linalg.eigh(arr)
    if eig_h.min() < 1e-10:
        eig_h = np.maximum(eig_h, 1e-10)
        arr = (vec_h * eig_h) @ vec_h.T
        arr = 0.5 * (arr + arr.T)
    return arr


# ---------------------------------------------------------------------------
# Registry. Empty if R is unavailable, so importers can check.
# ---------------------------------------------------------------------------

R_ESTIMATORS = (
    {
        "Linear LW (R)":  linshrink_r,
        "NLW (R)":        nlshrink_r,
        "Strimmer (R)":   strimmer_r,
        "POET (R)":       poet_r,
    }
    if R_AVAILABLE
    else {}
)
