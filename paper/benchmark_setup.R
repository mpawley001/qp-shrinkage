# =========================================================================
# benchmark_setup.R — shared definitions for per-distribution benchmark
# files (benchmark_gaussian.qmd, benchmark_t5.qmd, etc.).
#
# Source this file from an R chunk AFTER loading packages and setting up
# the Python bridge (reticulate + setup-py chunk).
#
# Provides: estimator wrappers, loss functions, ESTIMATORS registry,
#           NLW cache, POET K-selection, population/sampler/oracle helpers.
# =========================================================================

# ---------------------------------------------------------------------------
# Estimator wrappers
# ---------------------------------------------------------------------------

est_sample      <- function(X) crossprod(X) / nrow(X)
est_linshrink_r <- function(X) nlshrink::linshrink_cov(X)
est_nlshrink_r  <- function(X) nlshrink::nlshrink_cov(X)
est_strimmer_r  <- function(X) {
  as.matrix(corpcor::cov.shrink(X, verbose = FALSE))
}

# ---------------------------------------------------------------------------
# POET K-selection (Ahn-Horenstein argmax-of-ratios with gap gate)
# ---------------------------------------------------------------------------

poet_K_select <- function(eigs, p, n, ratio_floor = 1.5) {
  k_max  <- max(1L, as.integer(floor(0.4 * p)))
  ratios <- eigs[1:k_max] / pmax(eigs[2:(k_max + 1)], 1e-12)
  if (max(ratios) < ratio_floor) return(0L)
  as.integer(which.max(ratios))
}

est_poet_r <- function(X) {
  n <- nrow(X); p <- ncol(X)
  S <- crossprod(X) / n
  eigs <- sort(eigen(S, symmetric = TRUE, only.values = TRUE)$values,
               decreasing = TRUE)
  K <- poet_K_select(eigs, p, n)
  C_thres <- 0.5

  if (K == 0L) {
    omega       <- C_thres * sqrt(log(max(p, 2)) / max(n, 2))
    S_off       <- S
    diag(S_off) <- 0
    out         <- sign(S_off) * pmax(abs(S_off) - omega, 0)
    diag(out)   <- diag(S)
  } else {
    out <- POET::POET(t(X), K = K, C = C_thres, thres = "soft")$SigmaY
  }

  e <- eigen(out, symmetric = TRUE)
  if (min(e$values) < 1e-10) {
    e$values <- pmax(e$values, 1e-10)
    out <- e$vectors %*% diag(e$values) %*% t(e$vectors)
    out <- (out + t(out)) / 2
  }
  out
}

# ---------------------------------------------------------------------------
# Python novel methods + OAS via reticulate
# ---------------------------------------------------------------------------

est_oas_py        <- function(X) py$oas_estimator(X)
est_pava_py       <- function(X) py$pava_loo(X)
est_gappava_py    <- function(X) py$gap_informed_pava_loo(X)
est_newgappava_py <- function(X) py$newgappava(X)

# Per-rep NLW cache: est_nlshrink_cached stores its result here so
# est_gaphybrid_py can reuse it instead of calling nlshrink_cov twice.
.nlw_cache <- new.env(parent = emptyenv())
.nlw_cache$S <- NULL

est_nlshrink_cached <- function(X) {
  S_nlw <- nlshrink::nlshrink_cov(X)
  .nlw_cache$S <- S_nlw
  S_nlw
}

est_gaphybrid_py <- function(X) {
  S_nlw <- .nlw_cache$S
  if (is.null(S_nlw)) S_nlw <- nlshrink::nlshrink_cov(X)
  nlw_eigs_desc <- sort(
    eigen(S_nlw, symmetric = TRUE, only.values = TRUE)$values,
    decreasing = TRUE
  )
  py$gap_informed_hybrid(X, nlw_eigs_override = nlw_eigs_desc)
}

# Robust baseline (Paper 1)
est_tyler_lw_py   <- function(X) py$tyler_lw(X)

# Paper 2 estimator wrappers (kept for when needed):
# est_mp_weighted_py <- function(X) py$mp_weighted_pava_loo(X)
# est_mp_bulk_py     <- function(X) py$mp_bulk_pooling(X)
# est_stab_pava_py   <- function(X) py$stab_pava_loo(X)
# est_stab_gap_py    <- function(X) py$stab_gap_pava_loo(X)

# ---------------------------------------------------------------------------
# Loss functions (match Python definitions in benchmark_lw.py)
# ---------------------------------------------------------------------------

loss_frob <- function(S_hat, Sigma) {
  d <- S_hat - Sigma
  sum(d * d) / nrow(Sigma)
}

loss_mv <- function(S_hat, Sigma, Sigma_inv) {
  S_inv <- tryCatch(solve(S_hat), error = function(e) NULL)
  if (is.null(S_inv)) return(NA_real_)
  num <- sum(diag(S_inv %*% Sigma %*% S_inv))
  den <- sum(diag(S_inv))^2
  num / den - 1 / sum(diag(Sigma_inv))
}

# ---------------------------------------------------------------------------
# Population / sampler / oracle helpers (delegate to Python)
# ---------------------------------------------------------------------------

make_pop  <- function(pop_name, p) py$make_population(pop_name, as.integer(p), 0L)
sample_X  <- function(Sigma, n, seed) {
  py$make_sample(Sigma, as.integer(n), as.integer(seed))
}
oracle_Sn <- function(X, Sigma) py$oracle_star(X, Sigma)

# ---------------------------------------------------------------------------
# Estimator registry (Paper 1 scope)
# ---------------------------------------------------------------------------

ESTIMATORS <- list(
  "Sample"            = est_sample,
  "Linear LW"        = est_linshrink_r,
  "OAS"              = est_oas_py,
  "Strimmer"         = est_strimmer_r,
  "NLW (2020)"       = est_nlshrink_cached,
  "POET"             = est_poet_r,
  "PAVA-LOO"         = est_pava_py,
  "GapPAVA-LOO"      = est_gappava_py,
  "NewGapPAVA"       = est_newgappava_py,
  "GapHybrid"        = est_gaphybrid_py,
  "Tyler-LW"         = est_tyler_lw_py
)
