"""
Summarize benchmark_v2 results.

Reads benchmark_v2_full.json and prints / saves:
  - Per-population PRIAL tables (Frobenius and MV), one row per c, one
    column per estimator.
  - Per-loss summary across populations: mean PRIAL by estimator,
    averaged over populations and c-values.
  - Winners count: number of (pop, c) cells where each estimator is the
    overall best (highest PRIAL) and where it is in the top three.

Usage:
  python summarize_v2.py [--in benchmark_v2_full.json] [--out_md summary.md]
"""
from __future__ import annotations

import argparse
import json
from typing import Iterable

import numpy as np


# Display order: baselines first, then new methods. FSOPT (oracle) excluded
# from competition stats but shown in tables for reference.
DISPLAY_ORDER = [
    "Sample",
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


def fmt_table(c_values: list[float], names: list[str],
              cell: dict[str, dict[str, float]]) -> list[list[str]]:
    """Build a 2D string table: header row + one row per c."""
    header = ["c"] + names
    rows = [header]
    for c in c_values:
        c_key = str(c)
        row = [f"{c:.2f}"]
        for n in names:
            v = cell[c_key].get(n, float("nan"))
            row.append("nan" if not np.isfinite(v) else f"{v:6.1f}")
        rows.append(row)
    return rows


def render_table(rows: list[list[str]]) -> str:
    """Right-align all but the first cell in each row."""
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for r in rows:
        cells = [r[0].ljust(widths[0])] + [r[i].rjust(widths[i]) for i in range(1, len(r))]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def render_md_table(rows: list[list[str]]) -> str:
    """Markdown pipe-table render. Header in row 0."""
    out = ["| " + " | ".join(rows[0]) + " |",
           "| " + " | ".join("---" for _ in rows[0]) + " |"]
    for r in rows[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def per_population_tables(results: dict, names: list[str]) -> dict[str, dict[str, list[list[str]]]]:
    """For each population, build (Frob, MV) string tables."""
    out: dict[str, dict[str, list[list[str]]]] = {}
    for pop, payload in results.items():
        c_values = list(payload["c_values"])
        out[pop] = {
            "frob": fmt_table(c_values, names, payload["prial_fr"]),
            "mv":   fmt_table(c_values, names, payload["prial_mv"]),
        }
    return out


def cell_iter(results: dict, prial_key: str,
              names: Iterable[str]) -> list[tuple[str, float, dict[str, float]]]:
    """Yield (pop, c, {name: prial}) for every cell."""
    out = []
    names = list(names)
    for pop, payload in results.items():
        for c in payload["c_values"]:
            cell = payload[prial_key][str(c)]
            sub = {n: float(cell.get(n, float("nan"))) for n in names}
            out.append((pop, float(c), sub))
    return out


def winner_counts(results: dict, prial_key: str, names: list[str], top_k: int = 3) -> dict:
    """For each estimator, count (a) outright wins, (b) top_k appearances."""
    wins = {n: 0 for n in names}
    topk = {n: 0 for n in names}
    cells = 0
    for pop, c, sub in cell_iter(results, prial_key, names):
        finite = {n: v for n, v in sub.items() if np.isfinite(v)}
        if not finite:
            continue
        cells += 1
        sorted_names = sorted(finite, key=lambda n: -finite[n])
        wins[sorted_names[0]] += 1
        for n in sorted_names[:top_k]:
            topk[n] += 1
    return {"wins": wins, "topk": topk, "cells": cells, "k": top_k}


def mean_prial_by_estimator(results: dict, prial_key: str,
                            names: list[str]) -> dict[str, float]:
    """Mean PRIAL across all (pop, c) cells, ignoring NaNs."""
    accum = {n: [] for n in names}
    for _pop, _c, sub in cell_iter(results, prial_key, names):
        for n in names:
            v = sub.get(n, float("nan"))
            if np.isfinite(v):
                accum[n].append(v)
    return {n: float(np.mean(accum[n])) if accum[n] else float("nan") for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="benchmark_v2_full.json")
    ap.add_argument("--out_md", default=None,
                    help="optional markdown report path")
    args = ap.parse_args()

    with open(args.inp) as f:
        results = json.load(f)
    print(f"Loaded {len(results)} populations: {list(results)}")

    names = [n for n in DISPLAY_ORDER if any(
        n in payload["prial_fr"][str(c)]
        for payload in results.values()
        for c in payload["c_values"]
    )]

    # ---- Per-population tables ----
    print("\n\n" + "#" * 70)
    print("# Per-population PRIAL tables (Frobenius)")
    print("#" * 70)
    for pop, payload in results.items():
        print(f"\n## {pop}  (p={payload['p']})")
        tab = fmt_table(list(payload["c_values"]), names, payload["prial_fr"])
        print(render_table(tab))

    print("\n\n" + "#" * 70)
    print("# Per-population PRIAL tables (MV)")
    print("#" * 70)
    for pop, payload in results.items():
        print(f"\n## {pop}  (p={payload['p']})")
        tab = fmt_table(list(payload["c_values"]), names, payload["prial_mv"])
        print(render_table(tab))

    # ---- Cross-population mean PRIAL ----
    print("\n\n" + "#" * 70)
    print("# Mean PRIAL across all populations and c-values")
    print("#" * 70)

    mfr = mean_prial_by_estimator(results, "prial_fr", names)
    mmv = mean_prial_by_estimator(results, "prial_mv", names)
    rows = [["", "Frob", "MV"]]
    for n in names:
        rows.append([n, f"{mfr[n]:6.1f}", f"{mmv[n]:6.1f}"])
    print(render_table(rows))

    # ---- Winners ----
    print("\n\n" + "#" * 70)
    print("# Winner counts (Frobenius)")
    print("#" * 70)
    w_fr = winner_counts(results, "prial_fr", names, top_k=3)
    print(f"  total cells: {w_fr['cells']}, top-{w_fr['k']} count")
    rows = [["estimator", "wins", "top-3"]]
    for n in names:
        rows.append([n, str(w_fr["wins"][n]), str(w_fr["topk"][n])])
    print(render_table(rows))

    print("\n\n" + "#" * 70)
    print("# Winner counts (MV)")
    print("#" * 70)
    w_mv = winner_counts(results, "prial_mv", names, top_k=3)
    print(f"  total cells: {w_mv['cells']}, top-{w_mv['k']} count")
    rows = [["estimator", "wins", "top-3"]]
    for n in names:
        rows.append([n, str(w_mv["wins"][n]), str(w_mv["topk"][n])])
    print(render_table(rows))

    # ---- Optional markdown report ----
    if args.out_md:
        md = ["# Benchmark v2 results", ""]
        md.append("## Per-population PRIAL — Frobenius")
        for pop, payload in results.items():
            md.append(f"\n### {pop} (p={payload['p']})\n")
            md.append(render_md_table(fmt_table(list(payload["c_values"]),
                                                names, payload["prial_fr"])))
        md.append("\n## Per-population PRIAL — MV")
        for pop, payload in results.items():
            md.append(f"\n### {pop} (p={payload['p']})\n")
            md.append(render_md_table(fmt_table(list(payload["c_values"]),
                                                names, payload["prial_mv"])))
        md.append("\n## Mean PRIAL across all populations and c-values\n")
        rows = [["", "Frob", "MV"]]
        for n in names:
            rows.append([n, f"{mfr[n]:.1f}", f"{mmv[n]:.1f}"])
        md.append(render_md_table(rows))

        md.append(f"\n## Winner counts — Frobenius (cells = {w_fr['cells']})\n")
        rows = [["estimator", "wins", "top-3"]]
        for n in names:
            rows.append([n, str(w_fr["wins"][n]), str(w_fr["topk"][n])])
        md.append(render_md_table(rows))

        md.append(f"\n## Winner counts — MV (cells = {w_mv['cells']})\n")
        rows = [["estimator", "wins", "top-3"]]
        for n in names:
            rows.append([n, str(w_mv["wins"][n]), str(w_mv["topk"][n])])
        md.append(render_md_table(rows))

        with open(args.out_md, "w") as f:
            f.write("\n".join(md) + "\n")
        print(f"\nWrote {args.out_md}")


if __name__ == "__main__":
    main()
