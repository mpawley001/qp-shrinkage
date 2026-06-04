"""Generate the population-spectrum figure for §9.

Renders a 2x3 grid of scree plots: one panel per population, all on a
shared y-axis so the reader can compare shapes at a glance.

Saves to /sessions/confident-nifty-galileo/population_spectra.png and
copies into the workspace for the build script to pick up.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import shutil

P = 40
np.random.seed(0)


def bs_spectrum() -> np.ndarray:
    # 20% at 10, 40% at 3, 40% at 1 (Note v15 §9.1 says 20%@1, 40%@3, 40%@10)
    # Re-reading: "20% of them equal to 1, 40% equal to 3, and 40% equal to 10"
    # Sorted descending: 16 at 10, 16 at 3, 8 at 1.
    return np.concatenate([np.full(16, 10.0), np.full(16, 3.0), np.full(8, 1.0)])


def ar1_spectrum(rho: float = 0.7) -> np.ndarray:
    Sigma = np.fromfunction(lambda i, j: rho ** np.abs(i - j), (P, P))
    eigs = np.linalg.eigvalsh(Sigma)[::-1]  # descending
    return eigs


def linear_spectrum() -> np.ndarray:
    return np.linspace(10.0, 1.0, P)


def block_spectrum() -> np.ndarray:
    # 20% at 12, 30% at 6, 50% at 1 with p=40 -> 8, 12, 20
    return np.concatenate([np.full(8, 12.0), np.full(12, 6.0), np.full(20, 1.0)])


def factor_spectrum() -> np.ndarray:
    # 5 spikes at level 10 (1 + 9), 35 at level 1
    return np.concatenate([np.full(5, 10.0), np.full(P - 5, 1.0)])


def smooth_spectrum() -> np.ndarray:
    # eig_j proportional to exp(-3j/(p-1)), top eigenvalue = 10
    j = np.arange(P)
    s = np.exp(-3.0 * j / (P - 1))
    return 10.0 * s / s[0]


PANELS = [
    ("Bai-Silverstein", bs_spectrum(),     "16 at 10, 16 at 3, 8 at 1"),
    ("AR(1)",           ar1_spectrum(),    r"$\Sigma_{ij}=\rho^{|i-j|},\ \rho=0.7$"),
    ("Linear ramp",     linear_spectrum(), r"evenly spaced 10 $\to$ 1"),
    ("Block",           block_spectrum(),  "8 at 12, 12 at 6, 20 at 1"),
    ("Factor + noise",  factor_spectrum(), "5 eigenvalues at 10, 35 at 1"),
    ("Smooth",          smooth_spectrum(), r"$10\cdot e^{-3j/39}$"),
]


def plot():
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.0), sharey=True)
    axes = axes.flatten()
    rank = np.arange(1, P + 1)

    for ax, (name, eigs, subtitle) in zip(axes, PANELS):
        ax.plot(rank, eigs, marker="o", markersize=4.5, linewidth=1.4,
                color="#1f4e79", markerfacecolor="#1f4e79",
                markeredgecolor="white", markeredgewidth=0.5)
        ax.set_title(name, fontsize=12, fontweight="bold", pad=4)
        ax.text(0.97, 0.94, subtitle,
                ha="right", va="top", transform=ax.transAxes,
                fontsize=9, color="#444444")
        ax.set_xlim(0, P + 1)
        ax.set_ylim(-0.5, 13.0)
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # Shared axis labels
    for ax in axes[3:]:
        ax.set_xlabel("Rank j", fontsize=10)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("Population eigenvalue λⱼ", fontsize=10)

    fig.tight_layout()
    out = "/sessions/confident-nifty-galileo/population_spectra.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    workspace = "/sessions/confident-nifty-galileo/mnt/QP Shrinkage/population_spectra.png"
    try:
        shutil.copyfile(out, workspace)
        print(f"Copied to {workspace}")
    except (PermissionError, OSError) as e:
        print(f"workspace copy failed: {e}")


if __name__ == "__main__":
    plot()
