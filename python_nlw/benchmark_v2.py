"""
Comparison benchmark: existing baselines + new estimators across multiple
populations and n/p regimes.

Baselines:
  Sample, Linear LW, Strimmer, NLW
New methods:
  PAVA-LOO, Mono(PCA+LOO), Hybrid(NLW+LOO), GapPAVA-LOO, GapHybrid, Rerank

Populations:
  BS, AR1, Linear, Block, Factor, Smooth

PRIAL is computed against the finite-sample rotation-equivariant oracle
S*_n with the Sample-vs-S*_n loss difference as the denominator (matches
benchmark_lw.py convention).

Loss functions: Frobenius (LW2012 eq 2.2) and MV (LW2020 eq 2.1), both
scaled by p.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Iterable

import numpy as np

from estimators import ESTIMATORS as LEGACY_ESTIMATORS
from estimators_v2 import NEW_ESTIMATORS
from populations import POPULATIONS
from benchmark_lw import frob_loss, mv_loss, oracle_star, sample_mvn


# Order of estimators in output: baselines first, then new methods,
# then the JMLR-paper additions (OAS, POET).
ALL_ESTIMATORS = {
    # Baselines from legacy estimators.py.
    "Sample":      LEGACY_ESTIMATORS["Sample"],
    "Linear LW":   LEGACY_ESTIMATORS["Linear LW"],
    "Strimmer":    LEGACY_ESTIMATORS["Strimmer"],
    "NLW (2020)":  LEGACY_ESTIMATORS["NLW (2020)"],
    # New methods from estimators_v2.py.
    "PAVA-LOO":         NEW_ESTIMATORS["PAVA-LOO"],
    "Mono(PCA+LOO)":    NEW_ESTIMATORS["Mono(PCA+LOO)"],
    "Hybrid(NLW+LOO)":  NEW_ESTIMATORS["Hybrid(NLW+LOO)"],
    "GapPAVA-LOO":      NEW_ESTIMATORS["GapPAVA-LOO"],
    "GapHybrid":        NEW_ESTIMATORS["GapHybrid"],
    "Rerank":           NEW_ESTIMATORS["Rerank"],
    # JMLR-paper comparators (added 2026-05-02).
    "OAS":              NEW_ESTIMATORS["OAS"],
    "POET":             NEW_ESTIMATORS["POET"],
}


def run_population(
    pop_name: str,
    p: int,
    c_values: Iterable[float],
    n_reps: int,
    pop_seed: int,
    master_seed: int,
    estimator_subset: Iterable[str] | None = None,
    verbose: bool = True,
    save_reps: bool = False,
):
    """Run one population at multiple c = p/n values."""
    estimators = (
        ALL_ESTIMATORS if estimator_subset is None
        else {k: ALL_ESTIMATORS[k] for k in estimator_subset}
    )
    Sigma = POPULATIONS[pop_name](p=p, seed=pop_seed)
    Sigma_inv = np.linalg.inv(Sigma)
    if verbose:
        eigs = np.sort(np.linalg.eigvalsh(Sigma))[::-1]
        print(f"\n=== Population: {pop_name}  (p={p}) ===")
        print(f"  eigvals[0..2]={eigs[:3]}, eigvals[-3:]={eigs[-3:]}, "
              f"condition={eigs[0]/max(eigs[-1], 1e-12):.1f}")

    columns = list(estimators.keys()) + ["FSOPT"]
    prial_fr = {c: {name: 0.0 for name in columns} for c in c_values}
    prial_mv = {c: {name: 0.0 for name in columns} for c in c_values}
    mean_fr = {c: {name: 0.0 for name in columns} for c in c_values}
    mean_mv = {c: {name: 0.0 for name in columns} for c in c_values}
    # Per-rep loss storage (only populated when save_reps=True).
    reps_fr: dict = {c: {} for c in c_values} if save_reps else {}
    reps_mv: dict = {c: {} for c in c_values} if save_reps else {}

    for c in c_values:
        n = int(round(p / c))
        if verbose:
            print(f"\n  --- c = {c:.2f}  (n={n}) ---", flush=True)
        t0 = time.time()
        fr = {name: np.zeros(n_reps) for name in columns}
        mv = {name: np.zeros(n_reps) for name in columns}
        rng = np.random.default_rng(master_seed * 100000 + int(c * 1000) +
                                    hash(pop_name) % 1000)
        for r in range(n_reps):
            X = sample_mvn(Sigma, n, rng)
            Sstar = oracle_star(X, Sigma)
            fr["FSOPT"][r] = frob_loss(Sstar, Sigma)
            mv["FSOPT"][r] = mv_loss(Sstar, Sigma, Sigma_inv)
            for name, est in estimators.items():
                try:
                    S_hat = est(X)
                    fr[name][r] = frob_loss(S_hat, Sigma)
                    mv[name][r] = mv_loss(S_hat, Sigma, Sigma_inv)
                except Exception as e:
                    fr[name][r] = np.nan
                    mv[name][r] = np.nan
                    if r == 0 and verbose:
                        print(f"    {name} ERROR: {e!r}", flush=True)
        if verbose:
            print(f"    ({n_reps} reps in {time.time() - t0:.1f}s)", flush=True)
        fr_sample = np.nanmean(fr["Sample"])
        fr_star = np.nanmean(fr["FSOPT"])
        mv_sample = np.nanmean(mv["Sample"])
        mv_star = np.nanmean(mv["FSOPT"])
        for name in columns:
            mean_fr[c][name] = float(np.nanmean(fr[name]))
            mean_mv[c][name] = float(np.nanmean(mv[name]))
            df_fr = fr_sample - fr_star
            df_mv = mv_sample - mv_star
            prial_fr[c][name] = (
                100.0 * (fr_sample - mean_fr[c][name]) / df_fr
                if abs(df_fr) > 1e-12 else float("nan")
            )
            prial_mv[c][name] = (
                100.0 * (mv_sample - mean_mv[c][name]) / df_mv
                if abs(df_mv) > 1e-12 else float("nan")
            )
        if verbose:
            print("    Frob PRIAL (%):  " +
                  "  ".join(f"{name}={prial_fr[c][name]:6.2f}" for name in columns))
            print("    MV   PRIAL (%):  " +
                  "  ".join(f"{name}={prial_mv[c][name]:6.2f}" for name in columns))
        if save_reps:
            # Cast to lists for JSON.
            reps_fr[c] = {name: fr[name].tolist() for name in columns}
            reps_mv[c] = {name: mv[name].tolist() for name in columns}

    out = {
        "population": pop_name,
        "p": p,
        "c_values": list(c_values),
        "names": columns,
        "prial_fr": prial_fr,
        "prial_mv": prial_mv,
        "mean_fr": mean_fr,
        "mean_mv": mean_mv,
    }
    if save_reps:
        out["reps_fr"] = reps_fr
        out["reps_mv"] = reps_mv
    return out


def jsonify_inner(d):
    return {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in d.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true",
                        help="quick pilot: 1 population, fewer reps and fewer c values")
    parser.add_argument("--n_reps", type=int, default=200)
    parser.add_argument("--p", type=int, default=40)
    parser.add_argument("--out", type=str, default="benchmark_v2_results.json")
    parser.add_argument("--populations", type=str, nargs="+", default=None,
                        help="subset of populations to run")
    parser.add_argument("--save_reps", action="store_true",
                        help="also persist per-rep Frob/MV loss arrays "
                             "(needed for paired-difference statistical tests)")
    args = parser.parse_args()

    if args.pilot:
        c_values = (0.30, 1.00, 2.00)
        n_reps = 20
        pops = args.populations or ["BS", "Block"]
    else:
        c_values = (0.10, 0.30, 0.50, 0.95, 1.10, 2.00)
        n_reps = args.n_reps
        pops = args.populations or list(POPULATIONS.keys())

    # Resume support: if --out already exists, load and skip completed pops.
    # If --save_reps is requested, also drop pops that lack per-rep arrays
    # so they get re-run.
    import os
    results = {}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                results = json.load(f)
            if args.save_reps:
                bad = [p for p, payload in results.items()
                       if "reps_fr" not in payload or "reps_mv" not in payload]
                for p in bad:
                    del results[p]
                if bad:
                    print(f"--save_reps requested; dropping pops missing "
                          f"per-rep arrays: {bad}")
            done = [p for p in pops if p in results]
            if done:
                print(f"Resuming: skipping already-complete populations {done}")
        except Exception as e:
            print(f"Couldn't load existing {args.out} ({e!r}); starting fresh.")
            results = {}

    overall_t0 = time.time()
    for pop in pops:
        if pop in results:
            continue
        res = run_population(
            pop_name=pop,
            p=args.p,
            c_values=c_values,
            n_reps=n_reps,
            pop_seed=0,
            master_seed=1,
            verbose=True,
            save_reps=args.save_reps,
        )
        # JSON-friendly form.
        payload = {
            "p": res["p"],
            "c_values": res["c_values"],
            "names": res["names"],
            "prial_fr": jsonify_inner(res["prial_fr"]),
            "prial_mv": jsonify_inner(res["prial_mv"]),
            "mean_fr": jsonify_inner(res["mean_fr"]),
            "mean_mv": jsonify_inner(res["mean_mv"]),
        }
        if "reps_fr" in res:
            # reps_*[c][name] -> list of n_reps floats; stringify c keys.
            payload["reps_fr"] = {str(c): res["reps_fr"][c]
                                  for c in res["c_values"]}
            payload["reps_mv"] = {str(c): res["reps_mv"][c]
                                  for c in res["c_values"]}
        results[pop] = payload
        # Incremental save after each population so a crash doesn't waste compute.
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  saved {args.out} ({len(results)}/{len(pops)} populations)")
    print(f"\n\nTotal wall-time: {time.time() - overall_t0:.1f}s")
    print(f"Final saved: {args.out}")


if __name__ == "__main__":
    main()
