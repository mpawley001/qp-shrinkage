"""
Paired statistical tests on benchmark_v2 per-rep losses.

Reads per-rep loss arrays produced by `benchmark_v2.py --save_reps` and
answers: which method differences are real signal vs Monte-Carlo noise?

Methodology
-----------
Within each (population, c, loss) cell we have n_reps loss values per
estimator, all evaluated on the same rep-r data X.  Paired tests are
the right tool: per-rep differences D_ij[r] = loss_i[r] - loss_j[r] are
much less noisy than the marginal losses because the Monte-Carlo seed
cancels.

Three layers of analysis:

1. Per-cell paired t-tests on every pair (i, j) of estimators in the
   focus set.  Holm-Bonferroni correction within the cell across the
   ~ k(k-1)/2 pairs.  Report effect size (paired Cohen's d_z =
   mean(D) / sd(D)) alongside corrected p-value.

2. Pairwise dominance matrix across cells: for each ordered pair (i, j),
   count cells where i is *significantly better* than j (i.e. mean(D)
   < 0 at corrected alpha).  Diagonal = 0; row sum = how often i beats
   the field; col sum = how often i is beaten.

3. Per-cell "best cluster": the set of methods not significantly worse
   than the best method in that cell.  Reports the size of this cluster
   per cell — small clusters mean clear winners, large means the methods
   are statistically indistinguishable on that cell.

Two-sided alpha = 0.05 throughout (Holm-controlled within each cell).
"""
from __future__ import annotations

import argparse
import json
from typing import Iterable

import numpy as np
from scipy import stats


# Methods to compare. Sample is uninformative (always last) and FSOPT is
# the oracle (always first); both excluded from the comparison set.
FOCUS_METHODS = [
    "Linear LW",
    "Strimmer",
    "NLW (2020)",
    "PAVA-LOO",
    "Mono(PCA+LOO)",
    "Hybrid(NLW+LOO)",
    "GapPAVA-LOO",
    "GapHybrid",
    "Rerank",
]


def holm_correct(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down correction. Returns adjusted p-values
    matched to the input order. Adjusted p_i = max over j with rank<=i
    of ((m - rank_j + 1) * p_j), clipped to [0, 1].
    """
    m = pvals.size
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    # Holm step-down: adj_(i) = max over j<=i of ((m - j + 1) * p_(j)),
    # capped at 1.  np.maximum.accumulate gives the running max.
    adj_sorted = np.maximum.accumulate(
        np.minimum(1.0, (m - np.arange(m)) * sorted_p)
    )
    out = np.empty_like(adj_sorted)
    out[order] = adj_sorted
    return out


def paired_test_cell(reps: dict[str, list[float]],
                     methods: list[str],
                     alpha: float = 0.05,
                     ) -> dict:
    """Run paired t-tests on every pair (i, j), Holm within cell."""
    losses = {m: np.asarray(reps[m], dtype=float) for m in methods}
    pairs = []
    means = []
    sds = []
    ts = []
    ps = []
    dzs = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            mi, mj = methods[i], methods[j]
            d = losses[mi] - losses[mj]
            d = d[np.isfinite(d)]
            if d.size < 5:
                pairs.append((mi, mj))
                means.append(np.nan); sds.append(np.nan)
                ts.append(np.nan); ps.append(np.nan); dzs.append(np.nan)
                continue
            res = stats.ttest_rel(losses[mi], losses[mj], nan_policy="omit")
            mu = float(np.nanmean(d))
            sd = float(np.nanstd(d, ddof=1))
            dz = mu / sd if sd > 0 else np.nan
            pairs.append((mi, mj))
            means.append(mu); sds.append(sd)
            ts.append(float(res.statistic))
            ps.append(float(res.pvalue))
            dzs.append(dz)
    pvals = np.asarray(ps)
    p_adj = holm_correct(pvals)
    sig = p_adj < alpha
    # Direction: positive mean(D) means i has *higher* loss than j, i.e.
    # j is BETTER (lower loss is better). Encode winner explicitly.
    winners = []
    for k, (mi, mj) in enumerate(pairs):
        if not sig[k]:
            winners.append(None)
        else:
            winners.append(mj if means[k] > 0 else mi)
    return {
        "pairs": pairs,
        "mean_diff": means,
        "sd_diff": sds,
        "t": ts,
        "p_raw": ps,
        "p_holm": p_adj.tolist(),
        "sig": sig.tolist(),
        "winner": winners,
        "cohen_dz": dzs,
    }


def best_cluster(reps: dict[str, list[float]], methods: list[str],
                 alpha: float = 0.05) -> list[str]:
    """Return methods not significantly worse than the best (lowest mean
    loss).  Holm within (k - 1) tests against the empirical leader.
    """
    losses = {m: np.asarray(reps[m], dtype=float) for m in methods}
    means = {m: float(np.nanmean(losses[m])) for m in methods}
    leader = min(means, key=means.get)
    others = [m for m in methods if m != leader]
    pvals = []
    for o in others:
        d = losses[o] - losses[leader]
        d = d[np.isfinite(d)]
        if d.size < 5:
            pvals.append(1.0)
            continue
        res = stats.ttest_rel(losses[o], losses[leader], nan_policy="omit")
        pvals.append(float(res.pvalue))
    p_adj = holm_correct(np.asarray(pvals))
    cluster = [leader] + [o for o, pa in zip(others, p_adj) if pa >= alpha]
    return cluster


def dominance_matrix(results: dict, prial_key_to_loss_key: dict[str, str],
                     methods: list[str], alpha: float = 0.05
                     ) -> dict[str, np.ndarray]:
    """For each loss, count cells where row-method is significantly better
    than column-method (= produces a smaller loss).  Diagonal = 0.
    """
    n = len(methods)
    out = {}
    for loss_label, key in prial_key_to_loss_key.items():
        wins = np.zeros((n, n), dtype=int)
        cells = 0
        for pop, payload in results.items():
            for c in payload["c_values"]:
                reps = payload[key][str(c)]
                cell_res = paired_test_cell(reps, methods, alpha=alpha)
                cells += 1
                for k, (mi, mj) in enumerate(cell_res["pairs"]):
                    if not cell_res["sig"][k]:
                        continue
                    # mean(D) = mean(loss_i - loss_j) > 0  =>  j wins
                    md = cell_res["mean_diff"][k]
                    if md > 0:
                        # j beats i
                        wins[methods.index(mj), methods.index(mi)] += 1
                    else:
                        wins[methods.index(mi), methods.index(mj)] += 1
        out[loss_label] = {"wins": wins, "cells": cells}
    return out


def friedman_nemenyi(results: dict, key: str,
                     methods: list[str]) -> dict:
    """Friedman test on per-cell ranks of mean loss; return mean ranks
    and Nemenyi critical difference at alpha=0.05.
    """
    cells = []
    for pop, payload in results.items():
        for c in payload["c_values"]:
            reps = payload[key][str(c)]
            means = [float(np.nanmean(np.asarray(reps[m]))) for m in methods]
            cells.append(means)
    cells = np.asarray(cells)        # (n_cells, n_methods)
    # Lower loss = better => rank ascending so rank 1 = best.
    ranks = np.apply_along_axis(stats.rankdata, 1, cells)
    mean_ranks = ranks.mean(axis=0)
    # Friedman test
    fr = stats.friedmanchisquare(*[cells[:, j] for j in range(cells.shape[1])])
    # Nemenyi critical difference (alpha=0.05): q_alpha * sqrt(k(k+1)/(6N))
    # q_alpha for k methods is the studentised-range quantile divided by sqrt(2).
    # Hard-code q_0.05 for k up to 12 from the standard CD table.
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
           8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}
    k = len(methods)
    N = cells.shape[0]
    q = q05.get(k, 3.0)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
    return {
        "mean_ranks": dict(zip(methods, mean_ranks.tolist())),
        "friedman_chi2": float(fr.statistic),
        "friedman_p": float(fr.pvalue),
        "n_cells": int(N),
        "k_methods": int(k),
        "critical_difference": float(cd),
    }


def render_table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for r in rows:
        cells = [r[0].ljust(widths[0])] + [r[i].rjust(widths[i])
                                            for i in range(1, len(r))]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def render_md_table(rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(rows[0]) + " |",
           "| " + " | ".join("---" for _ in rows[0]) + " |"]
    for r in rows[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="benchmark_v2_reps.json")
    ap.add_argument("--out_md", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    with open(args.inp) as f:
        results = json.load(f)
    print(f"Loaded {len(results)} populations from {args.inp}")

    md_lines: list[str] = []

    # ---- Per-cell best cluster ----
    print("\n" + "#" * 70)
    print(f"# Per-cell BEST CLUSTER (paired t + Holm, alpha={args.alpha})")
    print("# Methods listed are not significantly worse than the leader.")
    print("#" * 70)
    md_lines.append(f"# Statistical tests on benchmark v2 (alpha={args.alpha})\n")
    md_lines.append("## Per-cell BEST CLUSTER\n")
    md_lines.append("Methods listed are not significantly worse than the cell's "
                    "leader (paired t-test on per-rep losses, Holm correction).\n")

    for loss_label, key in [("Frobenius", "reps_fr"), ("MV", "reps_mv")]:
        print(f"\n--- {loss_label} ---")
        md_lines.append(f"\n### {loss_label}\n")
        rows = [["pop", "c", "leader", "tied with leader", "cluster size"]]
        for pop, payload in results.items():
            for c in payload["c_values"]:
                reps = payload[key][str(c)]
                cluster = best_cluster(reps, FOCUS_METHODS, args.alpha)
                lead = cluster[0]
                tied = ", ".join(cluster[1:]) if len(cluster) > 1 else "—"
                rows.append([pop, f"{c:.2f}", lead, tied, str(len(cluster))])
        print(render_table(rows))
        md_lines.append(render_md_table(rows))

    # ---- Pairwise dominance matrix ----
    print("\n\n" + "#" * 70)
    print(f"# Pairwise DOMINANCE matrix (count of cells where row sig. beats column)")
    print(f"# Total cells per loss: {sum(len(p['c_values']) for p in results.values())}")
    print("#" * 70)
    md_lines.append("\n## Pairwise DOMINANCE matrix\n")
    md_lines.append("Each entry = number of (population, c) cells where the row "
                    "method is significantly better than the column method "
                    f"(paired t + Holm within cell, alpha={args.alpha}).\n")
    dom = dominance_matrix(results,
                           {"Frobenius": "reps_fr", "MV": "reps_mv"},
                           FOCUS_METHODS, alpha=args.alpha)
    for loss_label, payload in dom.items():
        wins = payload["wins"]
        cells = payload["cells"]
        print(f"\n--- {loss_label}  (cells = {cells}) ---")
        md_lines.append(f"\n### {loss_label} (cells = {cells})\n")
        # Header
        header = [""] + [m[:9] for m in FOCUS_METHODS] + ["row sum"]
        rows = [header]
        for i, m in enumerate(FOCUS_METHODS):
            row = [m] + [str(wins[i, j]) if i != j else "—"
                          for j in range(len(FOCUS_METHODS))]
            row.append(str(int(wins[i].sum())))
            rows.append(row)
        col_sums = [""] + [str(int(wins[:, j].sum()))
                            for j in range(len(FOCUS_METHODS))] + [""]
        col_sums[0] = "col sum"
        rows.append(col_sums)
        print(render_table(rows))
        md_lines.append(render_md_table(rows))

    # ---- Friedman / Nemenyi across cells ----
    print("\n\n" + "#" * 70)
    print("# Friedman test + mean ranks across all (pop, c) cells")
    print("#" * 70)
    md_lines.append("\n## Friedman test + mean ranks (across all cells)\n")
    md_lines.append("Lower mean rank = better. Methods whose mean ranks differ "
                    "by more than the Nemenyi critical difference (CD) are "
                    "significantly different at alpha=0.05.\n")
    for loss_label, key in [("Frobenius", "reps_fr"), ("MV", "reps_mv")]:
        fn = friedman_nemenyi(results, key, FOCUS_METHODS)
        print(f"\n--- {loss_label} ---")
        print(f"  Friedman chi2 = {fn['friedman_chi2']:.2f}, "
              f"p = {fn['friedman_p']:.2e}, "
              f"N = {fn['n_cells']}, k = {fn['k_methods']}, "
              f"CD = {fn['critical_difference']:.3f}")
        md_lines.append(f"\n### {loss_label}\n")
        md_lines.append(f"- Friedman chi2 = {fn['friedman_chi2']:.2f}, "
                         f"p = {fn['friedman_p']:.2e}, "
                         f"N = {fn['n_cells']}, k = {fn['k_methods']}\n")
        md_lines.append(f"- Critical difference (alpha=0.05): {fn['critical_difference']:.3f}\n")
        rows = [["method", "mean rank"]]
        ranked = sorted(fn["mean_ranks"].items(), key=lambda x: x[1])
        for m, r in ranked:
            rows.append([m, f"{r:.2f}"])
        print(render_table(rows))
        md_lines.append(render_md_table(rows))

    if args.out_md:
        with open(args.out_md, "w") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f"\nWrote {args.out_md}")


if __name__ == "__main__":
    main()
