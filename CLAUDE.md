# QP Shrinkage — project guide

Research project (multi-year) on **PAVA-LOO covariance shrinkage**: leave-one-out (LOO)
eigenvalues as an unbiased rotation-equivariant target; PAVA on LOO solves a constrained
monotone QP at O(p log p). Outputs: two journal papers, a conference paper, and a
long-form tutorial.

## Publication plan

### Paper 1 — the method (JMLR)

**Scope:** LOO eigenvalue construction (unbiasedness, trace preservation), QP-PAVA
equivalence theorem, **one novel estimator (PAVA-LOO)**, full benchmark across all three
distributions (Gaussian, multivariate-t df=5, Tukey-Huber contamination). Eigenvalue
spectrum diagnostic panels alongside PRIAL curves. (Constraint ablation removed earlier.
Gap-weighting and parametric anchoring removed as contributions 2026-06-03 — see scope note.)

**Core narrative:** A nonparametric rotation-equivariant estimator that matches NLW under
Gaussian sampling and dominates under distributional misspecification. The robustness
result (NLW collapses from ~83 to ~38 PRIAL under heavy tails; PAVA-LOO stays at ~87) is
the headline finding and belongs in the introduction, not an appendix.

**Estimator scope — strict (revised 2026-06-03):** **PAVA-LOO is the single method.**
Decision on should-do item 9 resolved: gap-weighting is empirically inert (≤0.1 PRIAL vs
plain PAVA-LOO at p=40 AND p=100), so GapPAVA-LOO / NewGapPAVA / GapHybrid are demoted out
of the contributions. They now live ONLY in Appendix "Variants Considered but Not Adopted"
(`#sec-app-ablations`) as an honest negative result (gap-weighting does nothing; parametric
anchoring trades robustness for a small Gaussian gain). Mono(PCA+LOO)/Hybrid(NLW+LOO)/Rerank
references were deleted entirely (Gaussian-only data, undefined jargon). `ESTIMATORS_ALL`
(main figs/tables) no longer includes GapPAVA-LOO; `ESTIMATORS_ABLATION` =
[GapPAVA-LOO, NewGapPAVA, GapHybrid] drives the appendix table only. Data columns remain in
the JSONs (no rerun needed) — they're just not reported in the body. MP-weighted and
stability-weighted variants belong to Paper 2.

**Status (2026-06-03):** Canonical draft is now **`paper/paperv4.qmd`** (supersedes
`paper.qmd`/`paperv3.qmd`). Covers all distributions; intro leads with robustness; constraint
ablation removed; Tyler-LW wired in; §3.4 rewritten; §6 bias–variance risk decomposition and
Discussion robustness-mechanism paragraph added. Figure/plot state: eigenspectrum panels now
draw p025/p975 error bands; PRIAL grids use a single shared legend (`prial_grid()` helper) and
have MV-PRIAL companion grids (MV defined for c<1). Population truth draws as a step for
BS/Factor and a smooth line for AR1/Linear/Smooth. **Gap-variant decision RESOLVED
(2026-06-03):** PAVA-LOO is now the single method; gap-weighting/anchoring demoted to the
negative-result appendix (see Estimator scope note + item 9). Render caveats: clear
`paper/.quarto/_freeze/`; repair truncated JSONs first (`py status.py --repair`); legend
`bbox_to_anchor` positions are eyeballed, may need a nudge.

**Note on paperv3→paperv4:** paperv3.qmd once failed to knit because every code chunk had lost
its ```` ```{python} ```` / closing fences (only the gap-rationale chunk retained, misplaced).
Fences were reconstructed (15 chunks); a `pandoc … withFile: permission denied` on the `.tex`
afterwards is a Windows/OneDrive file lock, not a content error (close PDF/TeX viewers, delete
stale `.tex`/`.aux`/`.log`/`_files`, pause OneDrive).

**File:** `paper/paperv4.qmd`

### Paper 2 — spectral reliability + downstream application (journal, venue TBD)

**Scope:** Heteroskedastic isotonic regression for covariance shrinkage. MP-weighted PAVA
(§7.2 of tutorial), stability-weighted extensions (StabPAVA-LOO, StabGapPAVA-LOO, §7.3
of tutorial), the conditional stability score, and a downstream application demonstrating
real-world impact.

**Core narrative:** Once you have the LOO target (Paper 1), how should you weight the
isotonic projection across the spectrum? Three signals — eigengaps (already in Paper 1),
MP bulk distance, and data-driven eigenvector consistency — answer the same question from
different information sources. The stability score measures directional reliability
directly from the LOO byproduct (per-fold eigenvectors) rather than inferring it from
the sample spectrum.

**Downstream application:** Portfolio optimisation (leading candidate). The MV loss in the
benchmark is the Markowitz minimum-variance objective — the connection is an identity, not
an analogy. The robustness angle (heavy-tailed returns) maps directly to a problem
practitioners have. Finance/econometrics citation network is large and active. Alternative
candidates if portfolio doesn't work out: Hotelling T² control charts, LDA classification.

**Status:** Tutorial material (§7.2, §7.3) provides the methodology. Benchmark data for
MP-Weighted-PAVA and StabPAVA-LOO exists at partial rep counts. Paper draft does not yet
exist.

**File:** TBD (not yet created)

### Conference paper — compact robustness result (venue TBD: AISTATS, ICML, NeurIPS)

**Scope:** A short, focused empirical contribution. Takes the three-distribution benchmark
from Paper 1 and distils it into a conference-length argument: LOO-based eigenvalue
shrinkage is distribution-free by construction; existing nonlinear shrinkage depends on
Gaussian asymptotics; here's what happens when that assumption fails.

**Status:** No draft. Content is a subset of Paper 1's empirical results. Could be
written after Paper 1 is submitted, or in parallel targeting a submission deadline.

**File:** TBD (not yet created)

## First thing, every session

Run:

```
python status.py
```

It prints ground truth **from the files**: rep counts per cell, which JSONs are valid,
which tutorial is canonical, whether the render is stale, data-integrity warnings.

**Do not trust prose for volatile facts.** Rep counts, run progress, render freshness, and
"what's done" are NOT recorded in this file or in any handoff note — they go stale within
days (they already have, repeatedly). `status.py` is the only source of truth for them.
This file holds only things that rarely change.

## Canonical files (everything else is history)

- `QP_Shrinkage_Tutorialv4.qmd` — the live tutorial (2251 lines). Renders to PDF (xelatex)
  and HTML. The v3 `.qmd` source is deleted (only its PDF survives). Older tutorial qmds
  (`v3_fixed`, `_gpt`, `PAVA_LOO_Tutorial_v4`) are superseded.
- `paper/paperv4.qmd` — Paper 1 (JMLR) draft, **canonical** (supersedes `paper.qmd`,
  `paperv3.qmd`). Env-overridable grid; single-legend `prial_grid()`; eig panels with error
  bands; MV-PRIAL companion grids.
- `paper/simulations.qmd` — the **master** simulation pipeline (benchmark + eigenspectrum
  sweeps + validation/pilot chunks). Still the single source of truth for the full pipeline.
  The lean per-distribution files below were extracted from it.
- **Parallel benchmark runners (production):**
  - `paper/benchmark_setup.R` — shared R definitions sourced by all 4 lean files. Contains
    all estimator wrappers, loss functions, ESTIMATORS list, NLW cache, POET K-selection,
    population/sampler/oracle helpers. ~140 lines.
  - `paper/benchmark_gaussian.qmd` — lean benchmark, Gaussian only.
  - `paper/benchmark_t5.qmd` — lean benchmark, multivariate-t df=5 only.
  - `paper/benchmark_t3.qmd` — lean benchmark, multivariate-t df=3 only.
  - `paper/benchmark_contam.qmd` — lean benchmark, Tukey-Huber contamination only.
  - `paper/run_benchmarks.bat` — launches all 4 in parallel (separate cmd windows).
    Editable parameters: `BENCH_N_PER_RUN`, `BENCH_P`. Uses full Quarto path since
    `quarto` is not on PATH for spawned cmd windows.
  - `paper/run_benchmarks.R` — sequential alternative (runs from RStudio console).
- `python_nlw/` — `benchmark_lw.py` (losses, oracle, samplers), `estimators_v2.py`
  (methods + OAS + Python POET + Tyler-LW), `estimators_mp.py` (MP-weighted, Paper 2),
  `estimators_stab.py` (stability-weighted, Paper 2), `populations.py`.
- `paper/data/` — **canonical** benchmark + eigenspectrum JSONs. The `benchmark_*.json`
  files at the project root are stale legacy artifacts; ignore them.
- `HANDOFF_*.md` — superseded by this file + `status.py`. Safe to archive.

## Running benchmarks (parallel workflow)

The production benchmark uses 4 lean `.qmd` files, one per distribution. Each sources
`benchmark_setup.R` for shared R definitions and runs only its benchmark loop. They write
to separate JSON files, so there are no write conflicts.

**Quick start (Windows, from `paper/` directory):**

1. Edit `run_benchmarks.bat`: set `BENCH_N_PER_RUN` (reps per render pass) and `BENCH_P`.
2. Double-click `run_benchmarks.bat` (or run from cmd).
3. Four cmd windows open, each running `quarto render benchmark_<dist>.qmd`.
4. Each window stays open after completion (`cmd /k`) so you can see errors.

**Environment variables** read by the lean qmd files (with defaults):

- `BENCH_N_PER_RUN` — reps to add this pass (default: 10).
- `BENCH_N_TARGET` — stop once cell reaches this (default: 3000).
- `BENCH_P` — number of variables (default: 40). When P ≠ 40, JSON filenames get a
  `_p{P}` suffix (e.g. `benchmark_v2_t5_p100.json`) to avoid cross-dimension corruption.
- `BENCH_POPS` — comma-separated population subset (e.g. `BS,AR1`). Empty/unset ⇒ full
  grid (BS, AR1, Linear, Factor, Smooth). Same deterministic seeds as the full grid, so a
  subset run stays directly comparable and backfill-extends cleanly.
- `BENCH_CS` — comma-separated c-value subset (e.g. `0.30,0.95,1.10`). Empty/unset ⇒ full
  grid (0.10, 0.30, 0.50, 0.95, 1.10, 2.00).

**High-p convergence runs (`run_highp.bat`).** Targeted subset for the gap-vs-p
experiment (does the NLW→PAVA-LOO gap close with p under Gaussian but persist under heavy
tails — the refutation of the "just finite-sample MP edge effects" critique). Defaults:
`BENCH_P=100`, `BENCH_POPS=BS,AR1`, `BENCH_CS=0.30,0.95,1.10`, `BENCH_RUN_EIG=0`, and it
launches **only** the gaussian + t5 windows. Writes to P-suffixed JSONs, so p=40 production
data is untouched. Bump `BENCH_P` to 200/500 for further points on the curve; keep the full
estimator set (incl. Tyler-LW — the high-p t5 PAVA-LOO-vs-Tyler-LW comparison is what
defends "nonparametric, no tuning" against the "just use a robust estimator" rebuttal).

**Adding a new estimator:** add to `benchmark_setup.R`'s ESTIMATORS list, to the
Python `estimators_v2.py` (or new file), and to the Python import line in each lean
qmd file (so `py$<func>` resolves). The lean qmd files pick up the ESTIMATORS list
from the sourced R file. Cells already at N_TARGET are **backfilled automatically**:
the loop replays existing deterministic seeds and runs only the missing estimator(s),
skipping all others. No need to bump N_TARGET.

**Single pipeline: `run_benchmarks.bat` does BOTH the benchmark and the eigenspectrum
sweep.** Each lean `benchmark_<dist>.qmd` sources `paper/eig_sweep.R` (`local = TRUE`) as
its final chunk, AFTER the benchmark loop. So one `run_benchmarks.bat` pass accrues both
the PRIAL data (`benchmark_v2_<dist>.json`) and the eigenvalue-panel data
(`eigenspectrum_<dist>.json` + `_raw.rds`) for that distribution, in lockstep at the same
`BENCH_N_PER_RUN` rate, each per-estimator and stopping at `EIG_N_TARGET` (default 1000).
The eig step runs after the benchmark save, so a failure there never costs benchmark
progress. Disable the eig step for a benchmark-only render with `BENCH_RUN_EIG=0`.
`eig_sweep.R` is the single source of the sweep logic; do not re-run the now-redundant
copy in `simulations.qmd` for routine accrual (it remains only as a one-shot all-distribution
fallback, gated by `RUN_EIG_SWEEP`).

**Relationship to simulations.qmd:** The lean files were extracted from `simulations.qmd`,
which still holds validation chunks and pilot smoke tests (all `eval: false` by default) and
a redundant copy of the eigenspectrum sweep. Routine eigenspectrum accrual now happens via
the lean files (above), not by rendering `simulations.qmd`.

**Eigenspectrum sweep (incremental).** Raw per-rep eigenvalue matrices are saved in
`data/eigenspectrum_<dist>_raw.rds` with per-estimator rep counts. Each render adds up to
`EIG_N_PER_RUN` (defaults to `BENCH_N_PER_RUN`) reps per cell, skipping estimators already
at `EIG_N_TARGET` (default 1000); new estimators start from rep 1. After each cell the
companion `eigenspectrum_<dist>.json` is regenerated with aggregated stats (mean, p025,
p975) — compatible with the tutorial's `eigenspectrum_panel()` reader.

## Conventions and invariants (do not break mid-run)

- **Distributions:** `gaussian` (file `benchmark_v2_full.json`), `t5` (multivariate-t df=5,
  `benchmark_v2_t5.json`), `t3` (multivariate-t df=3, `benchmark_v2_t3.json`),
  `contam` (Tukey-Huber ε=0.1 k=9, `benchmark_v2_contam.json`).
  All samplers rescale so the population covariance equals Σ exactly. t3 has infinite 4th
  moments (kurtosis undefined), providing a cleaner theoretical separation for NLW failure
  than t5 (which has finite 4th moments).
- **Populations (5 active):** BS, AR1, Linear, Factor, Smooth. Block is retired (still in
  `populations.py`, present only in legacy `benchmark_v2_full.json`).
- **c-grid:** 0.10, 0.30, 0.50, 0.95, 1.10, 2.00. MV loss defined only for c < 1.
- **Seed:** `round(c_val*1000) + (utf8ToInt(pop_name)[1] %% 1000)*100000 + rep_global`.
  Deterministic across renders. Changing populations or the seed convention while a
  distribution is partially run invalidates seed alignment — don't.
- **JSON schema (running sums):** each (pop, c) cell stores `n_reps`, `sum_fr`/`sum_mv`,
  `n_success_*`, and derived `mean_fr`/`mean_mv`/`prial_fr`/`prial_mv`. `mean_*` includes
  every estimator **plus** `Sample` and `FSOPT` (the oracle). No per-rep arrays and no
  sum-of-squares (so no variances/CIs without a rerun). Keep this schema.
- **Loss & PRIAL:** losses are measured against the true population Σ. `PRIAL =
  100·(loss_sample − loss_method)/(loss_sample − loss_FSOPT)`, FSOPT = finite-sample oracle
  S*_n (LW2020 eq 2.3). Because losses are already vs Σ and FSOPT is stored, swapping the
  oracle denominator for any other normalisation is **post-processing on stored means — no
  rerun needed**. A different loss function (Stein's, etc.) does need a rerun.

## Estimator-to-paper mapping

| Estimator | Paper | Notes |
|-----------|-------|-------|
| PAVA-LOO | 1 | Core method |
| GapPAVA-LOO | 1 | Gap-weighted extension. **Uses sample/PCA eigengaps** (`gap_informed_pava_loo` → `_gap_informed_solve(loo_eigs, pca_eigs)`). Empirically ≈ PAVA-LOO at p=40 (gap-weighting inert — see should-do item 9); positioning under review. |
| NewGapPAVA | 1 (under review) | Same as GapPAVA-LOO but **LOO eigengaps** (`newgappava` → `_gap_informed_solve(loo_eigs, loo_eigs)`). LOO gaps can go negative → flag monotonicity violations; sample gaps cannot. ≈ GapPAVA-LOO at p=40 (≤0.4 PRIAL). Full data in all 4 canonical JSONs. The principled gap choice if a gap variant is kept. |
| GapHybrid | 1 (supplement) | Ablation: NLW-anchored gap-weighted; gains 1-4 PRIAL Gaussian, degrades non-Gaussian |
| Mono(PCA+LOO) | 1 (supplement) | Ablation: PCA anchor instead of NLW |
| Hybrid(NLW+LOO) | 1 (supplement) | Ablation: NLW anchor without gap-weighting |
| Rerank | 1 (supplement) | Ablation: reorder eigenvectors instead of pooling |
| MP-Weighted-PAVA | 2 | Heteroskedastic isotonic via MP bulk distance |
| MP-Bulk-Pooling | 2 | Hard three-region partition; known to fail cross-population |
| StabPAVA-LOO | 2 | Data-driven eigenvector consistency weights |
| StabGapPAVA-LOO | 2 | Stability + gap weights combined |
| Tyler-LW | 1 | Robust baseline: regularised Tyler M-estimator (Chen, Wiesel, Hero 2011) + trace rescaling |

Established comparators (all papers): Sample, Linear LW, OAS, Strimmer, NLW (2020), POET,
Tyler-LW.

## Paper 1 — must-do before submission (JMLR)

Ordered by leverage. Each needs simulation work on Mat's machine.

1. **~~Tyler–LW robust baseline.~~** DONE. Implemented in `estimators_v2.py` as
   `tyler_lw()`: regularised Tyler M-estimator (Chen, Wiesel, Hero 2011) with
   identity shrinkage (β = 0.01 for c < 1; β = 1−1/c+0.01 for c ≥ 1) and
   trace-rescaling to covariance scale. Added to `benchmark_setup.R` ESTIMATORS list,
   `simulations.qmd`, and all 4 lean benchmark files (Python import + R wrapper).
   Benchmark loop now backfills new estimators into completed cells automatically
   (replays deterministic seeds, runs only missing estimators). Smoke-tested across
   all c-values under Gaussian and t5: under heavy tails Tyler-LW cuts Sample loss
   by 55–82%, confirming it is a genuinely strong robust baseline. Benchmark data
   collection is running via `run_benchmarks.bat`. For the paper: if Tyler-LW
   also performs well under heavy tails, position PAVA-LOO's advantage as
   nonparametric + no tuning rather than pure robustness.

2. **Higher dimensions (targeted, not full grid).** Full replication at p=100/200/500
   across all populations × c-values × distributions is infeasible and too much for the
   paper to show. Instead: pick 2 populations (BS + AR1), 2–3 c-values (0.3, 0.95,
   maybe 1.1), gaussian + t5 only, run at p=100 and p=200. That's ~48 cells instead of
   240+. Show a PRIAL-vs-p convergence plot. The batch runner already supports `BENCH_P`.
   P-aware JSON paths (`benchmark_v2_*_p100.json`) prevent cross-dimension corruption.

3. **Wire non-Gaussian results into paper.qmd.** The draft covers Gaussian only. t5,
   contam, and t3 PRIAL tables and eigenspectrum panels need to be added to the
   Experiments section. Data exists or is currently being generated by the parallel
   benchmark runners.

4. **Rewrite introduction to lead with robustness.** The headline finding (NLW collapses
   from ~83 to ~38 PRIAL under heavy tails; PAVA-LOO stays at ~87) belongs in the
   introduction, not buried in results. Current intro doesn't mention it.

5. **GapPAVA-LOO pseudocode (Appendix B).** Placeholder exists. Formulas are in the
   body; the pseudocode just needs to be written to match.

6. **t3 benchmark + eigenspectrum sweep.** Pipeline ready, benchmark currently running
   via parallel batch runner. Eigenspectrum sweep runs via `simulations.qmd`.

## Paper 1 — should-do (strengthens paper, not blocking)

7. **Statistical significance (Friedman ranks).** Running-sum schema doesn't store
   per-rep losses. Options: (a) fresh small-scale experiment storing per-rep arrays,
   (b) compute ranks from cell-level PRIALs (less rigorous but defensible for a
   methods paper with clear dominance patterns).

8. **Eigenvector mismatch formal bound.** Perturbation-theory discussion already in
   paper (O(1/n) LOO perturbation vs O(1) MP spreading bias). A formal resolvent
   bound would strengthen but is not blocking.

9. **Gap-weighting is empirically inert at p=40 — reposition GapPAVA-LOO (DECISION
   PENDING).** Head-to-head from the canonical JSONs (2026-06-03): grand-mean Frobenius
   PRIAL for GapPAVA-LOO (sample/PCA gaps, `gap_informed_pava_loo`), NewGapPAVA (LOO gaps,
   `newgappava`), and plain PAVA-LOO are indistinguishable — all within ~0.1 PRIAL on
   every distribution (gaussian 81.9/81.8/81.9; t5 86.86/86.84/86.85; t3 all 90.98;
   contam 85.66/85.63/85.65). Sample-vs-LOO gaps differ by ≤0.4 PRIAL per-population
   (noise). So: (a) sample-vs-LOO gap source does not matter at p=40; (b) more important,
   **neither gap variant beats plain PAVA-LOO**, which contradicts the paper's current
   claim that GapPAVA-LOO "reduces unnecessary pooling." Do NOT ship that sentence. Two
   options, Mat to choose: demote the gap variant to an ablation and headline plain
   PAVA-LOO, OR find a regime where gaps bite (see item 10) before promoting it. If a gap
   variant is kept for narrative coherence, use **LOO gaps** (NewGapPAVA mechanism): it
   matches the "LOO spectrum is the unbiased object" story and can signal monotonicity
   violations (negative gaps), which sorted sample gaps cannot. Choice is for consistency,
   not performance. NewGapPAVA now has full data in all 4 canonical JSONs.

10. **Targeted test: do gaps help at high p? (the right way).** Mat's hypothesis: at
    large p the spectrum resolves and pooling structure is clearer, so gaps may finally
    help. Counter-argument (record so we don't re-derive it): the number of plateau
    boundaries is a property of the population, not p (BS is 40/40/20% at any p → always 2
    boundaries), while ranks grow — so the *fraction* of ranks where gaps can act is 2/p
    and SHRINKS with p; grand-mean PRIAL dilutes the boundary effect, not amplifies it.
    And higher p (n=p/c grows) lowers LOO variance, which helps plain PAVA too. The one
    regime where the hypothesis can hold: **closely-spaced plateaus** (e.g. levels 3.0/2.5)
    that are noise-buried at low p/n but resolve at high p. To actually answer it: (i) add
    a close-plateau population to `populations.py` (current 5 all have large well-separated
    or fully smooth spectra — none stress this); (ii) wire NewGapPAVA into the high-p
    runner (`run_highp.bat`); (iii) measure a **boundary-localized loss** (loss restricted
    to ±2 ranks around each true break), NOT grand-mean PRIAL, which averages the effect
    away. Even a positive result is likely a Paper 2 "weighting matters in regime X" story,
    not grounds for "recommended default" in Paper 1.

## Paper 1 — done items (for reference)

- **Tyler-LW robust baseline.** DONE — `tyler_lw()` in `estimators_v2.py`, wired into
  all benchmark files. Regularised Tyler M-estimator (Chen et al. 2011) + trace rescaling.
  Benchmark backfill loop added to replay seeds for new estimators without bumping N_TARGET.
- **Eigenspectrum sweep incremental.** DONE — sweep now saves raw per-rep eigenvalue
  matrices in `.rds`, resumes per-estimator, regenerates `.json` aggregates automatically.
- **Eigenspectrum diagnostic panels.** DONE — `eigenspectrum_panel()` function for all
  distributions. Shows BS and AR(1) at c=0.5. Data in `eigenspectrum_*.json`.
- **t3 distribution pipeline.** DONE — added to `simulations.qmd` and lean benchmark files.
- **Rep cap.** DONE — N_TARGET caps reps per cell (default 3000 in batch runner).

## Paper 2 — pivot to eigenvector improvement

Paper 2 has been reframed. The original scope (heteroskedastic isotonic / MP-weighted /
stability-weighted variants) was a collection of estimator variants. The new scope is
**eigenvector improvement using the LOO byproduct**:

- Paper 1 keeps sample eigenvectors, fixes eigenvalues (rotation-equivariant).
- Paper 2 breaks rotation equivariance: uses the per-fold eigenvectors $\{w_{-i,j}\}$
  from the LOO computation to diagnose and correct unreliable eigenvectors.
- The stability score (consistency of $w_{-i,j}$ across folds) is the key diagnostic.
- MP bulk distance provides a complementary spectral-domain signal.
- The correction mechanism (eigenvector averaging, subspace shrinkage, etc.) is TBD.
- Downstream application (portfolio optimisation) may be in Paper 2 or Paper 3.

This directly addresses Paper 1's stated limitation ("eigenvalue shrinkage alone cannot
recover the population covariance when eigenvectors are inconsistent"). The narrative arc
is clean: Paper 1 says "we fixed eigenvalues"; Paper 2 says "now we fix eigenvectors
too, using the same LOO machinery."

## Don't do

- Don't run the full benchmark in the sandbox (CRAN/sudo blocked, multi-hour). It runs on
  Mat's machine.
- Don't install R or rpy2 in the sandbox; the polyglot (R knitr + Python via reticulate) path
  is deliberate.
- Don't store volatile state (rep counts, progress) as prose. Let `status.py` compute it.
- Don't claim something is tested when only syntax was checked — say which.
- Don't keep the live JSONs in OneDrive during long runs (see gotchas).

## Gotchas

- **OneDrive corruption.** The project lives under `D:\OneDrive - AUT University\...`. The
  simulation save is atomic locally (tmp + rename, validated, keeps a `.bak`), but OneDrive
  can still truncate a file *after* a clean write while syncing. This already corrupted all
  three benchmark JSONs once. Pause sync, or write live data to a non-synced dir during
  multi-hour runs. `status.py --repair` salvages a truncated benchmark JSON (backs up first).
- **Quarto freeze cache.** If a re-render shows stale numbers/figures, delete
  `paper/.quarto/_freeze/` (and `paper/simulations_cache/`). Chunk caches serve old output
  even after the source changed.
- **CRLF.** The qmd files use CRLF line endings. Tools that rewrite them must preserve CRLF.
- **Render engine.** Tutorial PDF uses xelatex (Latin Modern handles the unicode).
- **Quarto PATH.** Quarto ships inside RStudio at
  `C:\Program Files\RStudio\resources\app\bin\quarto\bin\quarto.exe` and is NOT on the
  system PATH for spawned cmd windows. `run_benchmarks.bat` uses the full path. If Quarto
  is installed elsewhere, update the `QUARTO` variable in the batch file.
- **Lean qmd files are extractions, not originals.** If the benchmark loop logic changes,
  edit `simulations.qmd` first, then regenerate the lean files (or edit all 4 + the setup
  file in sync). The only differences between the 4 lean files are the title,
  `DISTRIBUTION` string, and `JSON_PATH` default.
- Tables/figures in the tutorial render **live** from the JSONs; prose numbers are
  hand-maintained and updated only periodically (deliberate — they may lag the live tables).
