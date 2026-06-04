# JMLR paper: Cross-Validated Eigenvalue Targets

A self-contained Quarto source for the JMLR submission.

## What's here

```
paper/
├── paper.qmd                # Quarto source (prose + Python code chunks)
├── simulations.qmd          # Verification log: side-by-side R/Python
│                            # validation of every comparator, plus
│                            # pilot + full benchmark orchestration
├── paper.bib                # BibTeX references
├── make_spectrum_figure.py  # Standalone script for the spectrum figure
├── data/                    # Cached benchmark outputs
│   ├── benchmark_v2_full.json      # 1000-rep PRIAL across 6 populations × 6 c
│   └── lw_validation_results.json  # Reproduction of LW2012 / LW2020 tables
├── figures/                 # Generated figures (created on render)
└── README.md                # This file
```

## simulations.qmd

A polyglot Quarto document that validates every estimator in the paper
against its canonical reference implementation:

* Linear LW (LW2004) ↔ `nlshrink::linshrink_cov`
* NLW analytical (LW2020) ↔ `nlshrink::nlshrink_cov`
* Schäfer-Strimmer ↔ `corpcor::cov.shrink`
* POET ↔ `POET::POET`
* OAS ↔ direct against Chen et al. 2010 eq.~23 (no R package)
* PAVA-LOO / GapPAVA-LOO / GapHybrid ↔ structural property checks
  (trace preservation, monotonicity, non-negativity)

Plus reproduces LW2012 Table 1 and LW2020 Table 2, runs a small pilot
benchmark, and orchestrates the full 1000-rep sweep.

To render: `quarto render simulations.qmd`. The first chunk auto-installs
any missing R packages (`nlshrink`, `corpcor`, `POET`, `reticulate`) and
any missing Python packages (`numpy`, `pandas`, `matplotlib`,
`scikit-learn`, `tabulate`, `ipython`, `cvxpy`) into the
reticulate-managed Python environment. Subsequent renders skip the
install step.

Prerequisites: R, Quarto, and some Python interpreter on PATH (reticulate
will use it; if no Python is found it offers to install miniconda).

If you'd rather install the R deps manually first:

```r
install.packages(c("nlshrink", "corpcor", "POET", "reticulate"))
```

## Reproducing the rendered paper

### 1. Install dependencies

```bash
# Quarto CLI (https://quarto.org/docs/get-started/)
# Anything 1.4+ works; current as of 2025: 1.5+

# Python deps
pip install numpy pandas matplotlib jupyter

# LaTeX (any modern distribution)
# macOS:  brew install --cask mactex
# Ubuntu: sudo apt install texlive-full
# Windows: install MiKTeX or TeX Live
```

### 2. Render

```bash
cd paper/
quarto render paper.qmd
```

This produces `paper.pdf` (the typeset paper) and `paper.tex` (the
intermediate LaTeX, which is what JMLR wants for submission).

### 3. Iterating

Edit `paper.qmd`, save, and re-render. Code chunks re-execute against
the JSON files in `data/`. Figures regenerate into `figures/` on every
render.

## Re-running the benchmarks

The JSON files in `data/` were produced by `benchmark_full.py` at the
project root. To regenerate from scratch:

```bash
cd ..  # back to project root
python benchmark_full.py --reps 1000 --out paper/data/benchmark_v2_full.json
python lw_validation.py  --out paper/data/lw_validation_results.json
```

A full 1000-rep run across six populations and six concentration ratios
takes a few hours on a single core. The benchmark script supports
parallelism via `--workers N`.

## Outstanding placeholders (search for `[PLACEHOLDER`)

Resolved in 2026-05-02 update:

* **OAS and POET integration** — both estimators implemented in
  `python_nlw/estimators_v2.py`, registered in `NEW_ESTIMATORS`, and
  added to `benchmark_v2.py`'s `ALL_ESTIMATORS`. Pilot script
  `python_nlw/pilot_oas_poet.py` verifies they run cleanly across all
  six populations. The cached `data/benchmark_v2_full.json` predates
  the integration; OAS and POET columns will populate after the next
  benchmark rerun.
* **Factor spike level** — `populations.py` now defaults to
  `factor_strength=19.0`, giving spike eigenvalues at level 20 (was 9).
  Spectrum figure caption updated. Cached JSON predates this; rerun
  needed.
* **Full QP-PAVA proof** — Appendix A now has the complete proof with
  three lemmas (PAVA = $L_2$ projection onto monotone cone, mass
  preservation, non-negativity preservation).
* **Robertson-Wright-Dykstra reference** — added to `paper.bib`.
* **MV loss tables** — six per-population MV tables and one MV
  cross-population summary added.

Still outstanding:

1. **Benchmark rerun at 1000 reps** — needed to populate OAS, POET, and
   the new Factor results in the JSON. From `python_nlw/`:
   ```
   python benchmark_v2.py --n_reps 1000 --out ../paper/data/benchmark_v2_full.json
   ```
   Several hours on a single core. The paper auto-incorporates the new
   columns on the next render.
2. **Asymptotic rate result** in §6 — left as future work.
3. **Author names, affiliations, GitHub URL, acknowledgements.**
4. **Statistical-significance table** in §experiments (data in
   `data/benchmark_v2_reps.json` once you copy it across).
5. **Pseudocode** for `GapPAVA-LOO` and `GapHybrid` in Appendix B.

## Notes on style

The paper avoids the kind of "writerly" connective tissue that creeps
into long-form drafts ("Three things change", "How to read this",
"Bottom line:" etc). If you find yourself reaching for one of those
phrases, cut it. Sentences that exist to summarise or transition rather
than to make a claim should usually be removed.

Math notation uses Unicode where the rendered output reads better and
LaTeX where it doesn't. Tables and figures cross-reference via Quarto's
`@fig-…` and `@tbl-…` syntax — never write "Figure 7" by hand.
