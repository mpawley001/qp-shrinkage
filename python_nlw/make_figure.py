"""Produce the updated Section-10 figure:

  Left  : eigenvalue recovery at c = 0.5 (p=40, n=80), one realisation,
          with NLW added alongside Sample, Linear LW, Strimmer, QP, and truth.
  Right : PRIAL on Σ across the five concentration ratios c = p/n, one
          line per estimator.
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import make_bai_silverstein_pop, sample_mvn
from estimators import ESTIMATORS


def left_panel(ax, seed=7):
    p = 40
    n = 80  # c = 0.5
    Sigma = make_bai_silverstein_pop(p=p, seed=0)
    true_eigs = np.sort(np.linalg.eigvalsh(Sigma))[::-1]
    rng = np.random.default_rng(seed)
    X = sample_mvn(Sigma, n, rng)

    # Compute each estimator and its eigenvalues.
    ordered_names = ["Sample", "Linear LW", "Strimmer", "NLW (2020)", "QP"]
    colors = {
        "Sample": "#888888",
        "Linear LW": "#1f77b4",
        "Strimmer": "#ff7f0e",
        "NLW (2020)": "#2ca02c",
        "QP": "#d62728",
    }

    ranks = np.arange(1, p + 1)
    ax.plot(ranks, true_eigs, color="black", lw=2.0, label="Truth", zorder=10)

    for name in ordered_names:
        S_hat = ESTIMATORS[name](X)
        ev = np.sort(np.linalg.eigvalsh(S_hat))[::-1]
        style = "--" if name == "Sample" else "-"
        ax.plot(ranks, ev, style, color=colors[name], lw=1.5, label=name, alpha=0.95)

    ax.set_title("Eigenvalue recovery (p = 40, n = 80, c = 0.5)", fontsize=11)
    ax.set_xlabel("Eigenvalue rank")
    ax.set_ylabel("Eigenvalue")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)


def right_panel(ax, results):
    c_values = results["c_values"]
    names = results["names"]
    colors = {
        "Sample": "#888888",
        "Linear LW": "#1f77b4",
        "Strimmer": "#ff7f0e",
        "NLW (2020)": "#2ca02c",
        "QP": "#d62728",
    }
    for name in names:
        if name == "Sample":
            continue
        ys = [results["prial_cov"][str(c)][name] for c in c_values]
        ax.plot(c_values, ys, "-o", color=colors[name], label=name, lw=1.8, markersize=5)

    ax.axhline(0, color="black", lw=0.5)
    ax.set_title("Frobenius PRIAL on Σ across c = p/n", fontsize=11)
    ax.set_xlabel("Concentration ratio c = p/n")
    ax.set_ylabel("PRIAL")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xticks(c_values)
    ax.set_xticklabels([f"{c:.2f}" for c in c_values])


def main():
    with open("benchmark_results.json") as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    left_panel(axes[0])
    right_panel(axes[1], results)
    fig.tight_layout()
    out = "bai_silverstein_updated.png"
    fig.savefig(out, dpi=160)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
