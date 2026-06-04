"""Pilot test for OAS and POET.

Verifies the two new estimators run without errors on all six benchmark
populations at small rep count, and that their PRIAL values are sensible:
  * OAS should be roughly comparable to Linear LW (both are linear shrinkage
    toward the same target with slightly different intensities).
  * POET should clearly dominate on Factor (its home turf) and lose
    substantially on AR(1)/Smooth (no factor structure).

Run:
    cd python_nlw && python pilot_oas_poet.py
"""

from __future__ import annotations

import time

import numpy as np

from benchmark_lw import frob_loss, mv_loss, oracle_star, sample_mvn
from estimators import ESTIMATORS as LEGACY_ESTIMATORS
from estimators_v2 import oas_estimator, poet_estimator
from populations import POPULATIONS

P = 40
C_VALUES = (0.30, 1.00, 2.00)        # quick sweep
N_REPS = 50                          # pilot count, not paper count
SEED = 1234


def prial(losses_method: np.ndarray,
          losses_sample: np.ndarray,
          losses_star: np.ndarray) -> float:
    num = np.nanmean(losses_sample) - np.nanmean(losses_method)
    den = np.nanmean(losses_sample) - np.nanmean(losses_star)
    return float("nan") if abs(den) < 1e-12 else 100.0 * num / den


def run_one(pop_name: str) -> None:
    Sigma = POPULATIONS[pop_name](p=P, seed=0)
    Sigma_inv = np.linalg.inv(Sigma)
    eigs = np.sort(np.linalg.eigvalsh(Sigma))[::-1]
    print(f"\n{pop_name:10s}  top eigs={eigs[:3].round(2)}  "
          f"bot eigs={eigs[-3:].round(2)}  cond={eigs[0]/max(eigs[-1],1e-9):.1f}")

    # Estimators to try (just OAS, POET, and Linear LW + NLW for context).
    methods = {
        "Linear LW":  LEGACY_ESTIMATORS["Linear LW"],
        "NLW (2020)": LEGACY_ESTIMATORS["NLW (2020)"],
        "OAS":        oas_estimator,
        "POET":       poet_estimator,
    }

    for c in C_VALUES:
        n = int(round(P / c))
        rng = np.random.default_rng(SEED * 1000 + int(c * 1000))
        loss_fr = {name: np.zeros(N_REPS) for name in methods}
        loss_mv = {name: np.zeros(N_REPS) for name in methods}
        loss_fr["Sample"] = np.zeros(N_REPS)
        loss_mv["Sample"] = np.zeros(N_REPS)
        loss_fr["FSOPT"] = np.zeros(N_REPS)
        loss_mv["FSOPT"] = np.zeros(N_REPS)

        t0 = time.time()
        for r in range(N_REPS):
            X = sample_mvn(Sigma, n, rng)
            S_sample = (X.T @ X) / n
            loss_fr["Sample"][r] = frob_loss(S_sample, Sigma)
            loss_mv["Sample"][r] = mv_loss(S_sample, Sigma, Sigma_inv)
            Sstar = oracle_star(X, Sigma)
            loss_fr["FSOPT"][r] = frob_loss(Sstar, Sigma)
            loss_mv["FSOPT"][r] = mv_loss(Sstar, Sigma, Sigma_inv)
            for name, est in methods.items():
                try:
                    S_hat = est(X)
                    loss_fr[name][r] = frob_loss(S_hat, Sigma)
                    loss_mv[name][r] = mv_loss(S_hat, Sigma, Sigma_inv)
                except Exception as e:
                    loss_fr[name][r] = np.nan
                    loss_mv[name][r] = np.nan
                    if r == 0:
                        print(f"    {name} ERROR: {e!r}")
        dt = time.time() - t0

        prials_fr = {name: prial(loss_fr[name], loss_fr["Sample"],
                                 loss_fr["FSOPT"]) for name in methods}
        prials_mv = {name: prial(loss_mv[name], loss_mv["Sample"],
                                 loss_mv["FSOPT"]) for name in methods}
        print(f"  c={c:.2f} n={n}  ({N_REPS} reps in {dt:.1f}s)")
        print("    Frob: " + "  ".join(f"{name}={prials_fr[name]:6.2f}"
                                       for name in methods))
        print("    MV  : " + "  ".join(f"{name}={prials_mv[name]:6.2f}"
                                       for name in methods))


def main() -> None:
    print(f"Pilot: OAS + POET on six populations, p={P}, "
          f"c in {C_VALUES}, {N_REPS} reps each")
    print("=" * 78)
    for pop in ["BS", "AR1", "Linear", "Block", "Factor", "Smooth"]:
        run_one(pop)
    print("\n" + "=" * 78)
    print("Pilot complete.")
    print("\nSanity checks to eyeball:")
    print("  * OAS PRIAL should track Linear LW (often within a few points).")
    print("  * POET should be the top method on Factor.")
    print("  * POET should be the worst (or near-worst) on AR(1) and Smooth.")


if __name__ == "__main__":
    main()
