# What the QP-Shrinkage simulation code does — description for cross-checking

This document describes, in plain language, what `simulation_code_bundle.txt` is
supposed to do. Hand both files to an LLM and ask it to verify that the code
matches each claim below, and to flag any discrepancy. Function and file names
are given so claims can be checked against specific code.

## 0. Purpose of the simulation

The benchmark compares covariance-matrix estimators ("shrinkers") against the
sample covariance and against a finite-sample oracle, across several population
covariance structures, several sample/dimension ratios, and several sampling
distributions. For each estimator it reports **PRIAL** (Percentage Relative
Improvement in Average Loss) under two loss functions (Frobenius and
minimum-variance). The headline scientific question is whether the new
LOO-based estimators (PAVA-LOO and variants) match the established nonlinear
shrinker under Gaussian sampling and beat it under heavy-tailed / contaminated
sampling.

## 1. The estimand and the loss functions  (`benchmark_lw.py`)

All losses are measured against the **true population covariance** `Sigma`, not
against the sample.

- `frob_loss(Sigma_hat, Sigma)` = ‖Σ̂ − Σ‖²_F / p  (squared Frobenius, divided
  by dimension p). Lower is better.
- `mv_loss(Sigma_hat, Sigma, Sigma_inv)` = the Ledoit–Wolf minimum-variance
  (Markowitz) loss: with A = Σ̂⁻¹, it computes tr(AΣA)/p ÷ (tr(A)/p)² −
  1/(tr(Σ⁻¹)/p). It uses the matrix inverse of Σ̂ (pseudo-inverse fallback in
  the Python version; the R version returns NA if Σ̂ is singular). This loss is
  dominated by the **smallest** eigenvalues (they enter as 1/λ), so it is only
  meaningful when Σ̂ is invertible — the benchmark only evaluates MV loss for
  concentration ratio c < 1.

## 2. The oracle  (`oracle_star` in `benchmark_lw.py`)

`oracle_star(X, Sigma)` builds the **finite-sample rotation-equivariant oracle**
S*_n (Ledoit–Wolf 2020, eq 2.3): it takes the sample eigenvectors U of
S = XᵀX/n, then sets each oracle eigenvalue to dᵢ* = uᵢᵀ Σ uᵢ (the true variance
along the i-th *sample* eigenvector, computed by the einsum), and reconstructs
U diag(d*) Uᵀ. This is the best any estimator that keeps the sample eigenvectors
fixed could do; it "peeks" at Σ and is therefore unattainable in practice. It is
the denominator floor for PRIAL.

## 3. PRIAL

For each (population, c, estimator) cell, with losses averaged over replicates:

    PRIAL = 100 · (loss_Sample − loss_Method) / (loss_Sample − loss_FSOPT)

where FSOPT is `oracle_star`. PRIAL = 100 means the method reached the oracle;
0 means no better than the sample; **negative means worse than the sample.**
This is computed in the benchmark loop (R) from stored running-sum means, and
the same definition is used in the tutorial. NOTE: because losses are already
measured vs Σ and the oracle loss is stored per cell, the PRIAL denominator can
be changed in post-processing without re-running.

## 4. Population covariances  (`populations.py`)

`POPULATIONS` maps names to builder functions; each builds a covariance with a
prescribed eigenvalue spectrum and then applies a **Haar-random orthogonal
rotation** (`_rotate`, seed 0 in the benchmark) so the structure is not
axis-aligned. p = 40 throughout the main benchmark. The five **active**
populations:

- **BS** (Bai–Silverstein): three eigenvalue plateaus at 10 / 3 / 1 in
  proportions 40% / 40% / 20%.
- **AR1**: AR(1) correlation ρ = 0.7, Σ_ij = ρ^|i−j|, then rotated. Smooth
  exponentially-decaying spectrum, one dominant direction.
- **Linear**: eigenvalues evenly spaced from 10 down to 1.
- **Factor**: 5 spike eigenvalues at **20** (factor_strength 19 + noise_var 1)
  above a flat noise floor of 35 eigenvalues at **1**. ← verify the spikes are
  at 20, not 10; this is `make_factor_pop(k_factors=5, factor_strength=19,
  noise_var=1)`.
- **Smooth**: λ_j = exp(−3 j/(p−1)), rescaled so the top eigenvalue is 10;
  strictly monotone, no plateaus.

"Block" exists in `populations.py` but is **retired** (not in the active set).

IMPORTANT for the checker: `benchmark_lw.py` *also* contains its own
`make_bs_pop / make_ar1_pop / make_linear_pop`. These are **legacy duplicates
and are NOT used** by the production benchmark — the lean runner imports
`POPULATIONS` from `populations.py`. Verify which `make_*` actually feeds the
benchmark (it is `populations.py` via the `make_population` helper in the qmd).

## 5. Sampling distributions  (`benchmark_lw.py`)

Each sampler draws an n×p data matrix and is rescaled so the **population
covariance equals Σ exactly**, so cross-distribution comparisons are
"same Σ, different tail behaviour":

- `sample_mvn(Sigma, n, rng)`: Gaussian N(0, Σ) via Cholesky.
- `sample_mvt(Sigma, n, df, rng)`: multivariate-t with df degrees of freedom.
  Uses scale = Σ·(df−2)/df so the resulting covariance is Σ. Used with df = 5
  and df = 3. (df = 3 has infinite 4th moment.) Requires df > 2.
- `sample_contam(Sigma, n, eps, k, rng)`: Tukey–Huber contamination — a fraction
  (1−eps) of points from N(0, Σ_clean) and eps from N(0, k·Σ_clean), with
  Σ_clean = Σ/(1−eps+eps·k) so the mixture covariance is Σ. Benchmark uses
  eps = 0.1, k = 9.

## 6. The LOO eigenvalue construction  (`_loo_eigvals_with_variance` in `estimators_v2.py`)

This is the core novel object. Given X (n×p, treated as zero-mean — note the
code uses the **uncentered** second-moment scatter XᵀX/n, consistent with the
`Sample` estimator):

1. Compute the full-sample covariance S = XᵀX/n and its eigenvectors V
   (descending eigenvalues).
2. For each held-out point i: form the leave-one-out scatter S₋ᵢ by a rank-1
   downdate ((XᵀX − xᵢxᵢᵀ)/(n−1)), eigendecompose it, and **greedily align** the
   LOO eigenvectors to the full-sample V by maximum absolute inner product.
3. Project the held-out point xᵢ onto each aligned LOO eigenvector; the squared
   projection is that fold's contribution to position j.
4. The LOO eigenvalue at position j is the **mean over folds** of those squared
   projections; `var_loo` is the variance of that mean (used for the
   Ledoit–Wolf-style blend weight).

Claim to verify: because xᵢ is *not* used in S₋ᵢ, the squared projection is an
(approximately) unbiased estimate of the population variance along that
direction, and the estimator keeps the sample eigenvectors V (rotation-
equivariant). There is a module-level **cache** keyed by `id(X)` plus a
fingerprint (shape + a few elements + sum) to avoid recomputing the n-fold
decomposition when several estimators run on the same X; verify the fingerprint
cannot easily collide across genuinely different X.

## 7. The monotone projection  (`_pava_nonneg`)

`_pava_nonneg(target, weights=None)` is a monotone **non-increasing** isotonic
regression with a non-negativity floor (sklearn `IsotonicRegression(
increasing=False, y_min=0)`). This is the PAVA step. Reconstruction is
`_reconstruct(V, v) = V diag(v) Vᵀ`, symmetrised.

## 8. The estimators

LOO-based (the contributions):

- **PAVA-LOO** (`pava_loo`): PAVA applied directly to the LOO eigenvalues. No
  anchor, no tuning.
- **GapPAVA-LOO** (`gap_informed_pava_loo`): same LOO target, but PAVA's hard
  pooling is replaced by a gap-weighted soft total-variation penalty
  (`_gap_informed_solve`) whose weights ρ_j = exp(−gap_j/median|gap|) come from
  the **sample (PCA)** eigengaps; small gaps → more pooling, large gaps → freer
  jumps. Solved exactly by PAVA on a shifted target (KKT reduction).
- **NewGapPAVA** (`newgappava`): identical to GapPAVA-LOO but the gap weights are
  computed from the **LOO** eigengaps instead of the sample eigengaps.
- **GapHybrid** (`gap_informed_hybrid`): target is an empirical-Bayes blend
  γ·λ_NLW + (1−γ)·λ_LOO (γ from `_lw_alpha`), then the gap-weighted solve. In the
  benchmark the NLW anchor is passed in from R's `nlshrink::nlshrink_cov` via
  `nlw_eigs_override` so it matches the "NLW (2020)" column exactly.

Supplementary LOO ablations (Paper-1 supplement, not headline):
`monotone_sample_anchor` (Mono(PCA+LOO): blend of PCA and LOO eigenvalues, then
PAVA), `hybrid_nlw_anchor` (Hybrid(NLW+LOO): blend of NLW and LOO, then PAVA),
`rerank_loo` (sort LOO eigenvalues and permute eigenvectors instead of pooling).

Comparators:

- **Sample**: XᵀX/n (R: `crossprod(X)/nrow(X)`, uncentered).
- **Linear LW** (LW2004): R `nlshrink::linshrink_cov`.
- **OAS** (`oas_estimator`): closed-form linear shrinkage toward (tr S/p)·I with
  the Chen–Wiesel–Eldar–Hero 2010 intensity.
- **Strimmer**: R `corpcor::cov.shrink`.
- **NLW (2020)**: nonlinear shrinkage, R `nlshrink::nlshrink_cov` (the canonical
  comparator). An in-Python analytical version exists in `nlw_analytical.py`
  (`_analytical_shrink_eigenvalues`, used only for the standalone hybrids when
  no R override is supplied).
- **POET** (`est_poet_r` in `benchmark_setup.R`): factor-thresholding, with
  Ahn–Horenstein K-selection.
- **Tyler-LW** (`tyler_lw`): regularised Tyler M-estimator (Chen, Wiesel, Hero
  2011) — a fixed-point iteration on directions only (radial-invariant, hence
  robust to heavy tails), regularised toward identity with β = 0.01 for c < 1
  and β = 1 − 1/c + 0.01 for c ≥ 1, then **trace-rescaled** so tr(M̂) = tr(S) to
  bring the shape matrix to covariance scale.

## 9. The benchmark loop  (`benchmark_setup.R` + `benchmark_gaussian.qmd`)

- The qmd's `setup-py` chunk exposes `make_population`, `make_sample`,
  `make_sample_t`, `make_sample_contam`, and the loss/oracle helpers to R via
  reticulate. `make_population(name, p, 0)` builds the population once with
  **seed 0**.
- The R `benchmark-run` chunk sweeps the **c-grid** {0.10, 0.30, 0.50, 0.95,
  1.10, 2.00} (n = round(p/c)) for each population × estimator. MV loss is only
  defined/recorded for c < 1.
- **Deterministic seed convention** per replicate:
  `seed_base = round(c·1000) + (utf8ToInt(pop_name)[1] %% 1000)·100000`, and the
  data seed for replicate r is `seed_base + r`. The same seed regenerates the
  same X on any machine/run, so estimators are compared on identical datasets
  and re-runs are reproducible. ← verify this matches `seed_base` in the qmd.
- **Running-sum storage**: each (pop, c) cell stores, per estimator, the running
  `sum_fr` / `sum_mv` and success counts `n_success_fr` / `n_success_mv`; means
  and PRIALs are recomputed from these on each save. There are **no per-rep
  arrays and no sum-of-squares**, so the schema cannot produce variances/CIs
  without a re-run.
- **Per-estimator resume / backfill**: a cell is "done" only when *every*
  estimator in the registry has reached `N_TARGET` successes. Estimators added
  later (or reset) are detected as below target and either run on fresh seeds
  (if the cell hasn't hit its rep cap) or **backfilled by replaying the existing
  seeds** for only the missing estimators — so a newly added estimator is
  evaluated on the same datasets the others already used. `N_PER_RUN` caps how
  many reps are added per render. Verify that backfilled estimators reuse the
  same seeds as the previously-stored estimators.

## 10. Things worth scrutinising (candidate weak points)

These are not asserted to be correct — they are where the checker should look
hardest:

1. **Uncentered scatter.** `XᵀX/n` (not the mean-centred covariance) is used
   throughout (Sample, LOO, oracle). This is internally consistent but assumes
   the data are zero-mean; check whether any sampler introduces a non-zero mean
   that would bias all estimators equally or unequally.
2. **LOO eigenvector alignment** under near-degenerate spectra (Factor noise
   floor, Smooth): the greedy |inner-product| matching can mis-assign within a
   degenerate subspace. Check whether this can inflate the top LOO eigenvalues.
3. **LOO cache fingerprint** collisions (`id(X)` reuse across freed arrays;
   fingerprint = shape + 3 elements + sum).
4. **Tyler-LW** convergence/regularisation: β clipping, the c ≥ 1 branch, and
   the trace-rescaling step.
5. **MV loss singularity** handling near c = 1 (the grid uses 0.95 and 1.10 to
   bracket the Marchenko–Pastur edge and skips c = 1 exactly).
6. **GapHybrid NLW override alignment**: the R-supplied NLW eigenvalues must be
   in descending order aligned to the same sample eigenvectors V computed inside
   `gap_informed_hybrid`.

## 11. What is NOT in this bundle

The four lean runners differ only in the `DISTRIBUTION` string and JSON output
path; only `benchmark_gaussian.qmd` is included. The Paper-2 estimators
(MP-weighted, stability-weighted) live in `estimators_mp.py` /
`estimators_stab.py` and are not part of this Paper-1 benchmark bundle. The
eigenvalue-spectrum sweep (diagnostic panels) lives in `simulations.qmd` and is
separate from the PRIAL benchmark described here.
