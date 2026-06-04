# =========================================================================
# eig_sweep.R — eigenspectrum sweep for ONE distribution, sourced at the end
# of each lean benchmark_<dist>.qmd so that run_benchmarks.bat is the single
# pipeline that accrues BOTH the PRIAL benchmark and the eigenvalue-panel data.
#
# Expects these to already exist in the calling environment (they do, once the
# setup-py chunk + benchmark_setup.R have run inside the lean file):
#   DISTRIBUTION   - "gaussian" | "t5" | "t3" | "contam"
#   ESTIMATORS     - named list of estimator functions (from benchmark_setup.R)
#   make_pop()     - population builder (from benchmark_setup.R)
#   .nlw_cache     - per-rep NLW cache env (from benchmark_setup.R)
#   py$make_sample / make_sample_t / make_sample_contam (from setup-py chunk)
#
# Source with local = TRUE from the lean file so it sees those objects:
#   source("eig_sweep.R", local = TRUE)
#
# Toggle: set BENCH_RUN_EIG=0 to skip the sweep (benchmark-only render).
# Rate:   adds EIG_N_PER_RUN reps per render (defaults to BENCH_N_PER_RUN),
#         per-estimator, stopping each estimator at EIG_N_TARGET. Once an
#         estimator hits the target it is skipped, so the sweep tapers off
#         and later renders speed up.
# Writes: data/eigenspectrum_<dist>_raw.rds (raw per-rep matrices) and
#         data/eigenspectrum_<dist>.json    (aggregated mean/p025/p975).
# =========================================================================

if (identical(Sys.getenv("BENCH_RUN_EIG", "1"), "0")) {
  cat("=== Eigenspectrum sweep SKIPPED (BENCH_RUN_EIG=0) ===\n")
} else {

EIG_P         <- 40L
EIG_N_TARGET  <- as.integer(Sys.getenv("EIG_N_TARGET",  "1000"))
EIG_N_PER_RUN <- as.integer(Sys.getenv("BENCH_N_PER_RUN", "50"))
EIG_POPS      <- c("BS", "AR1", "Linear", "Factor", "Smooth")
EIG_CS        <- c(0.10, 0.50, 1.00)
dist_name     <- DISTRIBUTION

# --- distribution-aware sampler ------------------------------------------
eig_sampler <- function(dn) {
  switch(dn,
    "gaussian" = function(Sigma, n, seed)
                   py$make_sample(Sigma, as.integer(n), as.integer(seed)),
    "t5"       = function(Sigma, n, seed)
                   py$make_sample_t(Sigma, as.integer(n), 5L, as.integer(seed)),
    "t3"       = function(Sigma, n, seed)
                   py$make_sample_t(Sigma, as.integer(n), 3L, as.integer(seed)),
    "contam"   = function(Sigma, n, seed)
                   py$make_sample_contam(Sigma, as.integer(n),
                                         0.1, 9.0, as.integer(seed)),
    stop("unknown distribution: ", dn)
  )
}

# --- aggregate a raw eigenvalue matrix into {mean, p025, p975} -----------
eig_agg <- function(M) {
  ok_rows <- rowSums(!is.na(M)) > 0
  M <- M[ok_rows, , drop = FALSE]
  if (nrow(M) == 0) return(list(mean = rep(NA_real_, ncol(M)),
                                p025 = rep(NA_real_, ncol(M)),
                                p975 = rep(NA_real_, ncol(M))))
  list(
    mean = apply(M, 2, mean, na.rm = TRUE),
    p025 = apply(M, 2, quantile, 0.025, na.rm = TRUE, names = FALSE),
    p975 = apply(M, 2, quantile, 0.975, na.rm = TRUE, names = FALSE)
  )
}

# --- regenerate the per-distribution JSON from raw .rds data -------------
eig_write_json <- function(raw, dn) {
  json_path <- sprintf("data/eigenspectrum_%s.json", dn)
  max_reps <- 0L
  for (ck in names(raw$n_reps))
    for (pn in names(raw$n_reps[[ck]]))
      for (en in names(raw$n_reps[[ck]][[pn]]))
        max_reps <- max(max_reps, raw$n_reps[[ck]][[pn]][[en]])

  out <- list(
    config = list(p = EIG_P, n_reps = max_reps,
                  c_values = as.list(EIG_CS),
                  distribution = dn),
    spectra = list()
  )
  for (c_key in names(raw$spectra)) {
    out$spectra[[c_key]] <- list()
    for (pop_name in names(raw$spectra[[c_key]])) {
      cell <- raw$spectra[[c_key]][[pop_name]]
      pop_payload <- list(population = as.list(cell$population))
      if (!is.null(cell$sample_raw))
        pop_payload$sample <- eig_agg(cell$sample_raw)
      for (mname in names(cell)) {
        if (mname %in% c("population", "sample_raw")) next
        M <- cell[[mname]]
        if (!is.null(M) && is.matrix(M))
          pop_payload[[mname]] <- eig_agg(M)
      }
      out$spectra[[c_key]][[pop_name]] <- pop_payload
    }
  }
  tmp <- paste0(json_path, ".tmp.", Sys.getpid())
  jsonlite::write_json(out, tmp, auto_unbox = TRUE, na = "null", digits = 10)
  file.rename(tmp, json_path)
}

cat(sprintf(
  "=== Eigenspectrum sweep [%s]: p=%d, target=%d, per_run=%d, %d c x %d pops ===\n",
  dist_name, EIG_P, EIG_N_TARGET, EIG_N_PER_RUN, length(EIG_CS), length(EIG_POPS)
))

eig_t0 <- Sys.time()
estimator_names <- names(ESTIMATORS)
sample_fn <- eig_sampler(dist_name)

rds_path <- sprintf("data/eigenspectrum_%s_raw.rds", dist_name)
if (file.exists(rds_path)) {
  raw <- readRDS(rds_path)
  cat(sprintf("  Loaded %s\n", rds_path))
} else {
  raw <- list(config = list(p = EIG_P, c_values = as.list(EIG_CS)),
              spectra = list(), n_reps = list())
}

dist_did_work <- FALSE

for (c_val in EIG_CS) {
  c_key <- as.character(c_val)
  EIG_N <- as.integer(round(EIG_P / c_val))

  for (pop_name in EIG_POPS) {
    Sigma    <- make_pop(pop_name, EIG_P)
    pop_eigs <- sort(
      eigen(Sigma, symmetric = TRUE, only.values = TRUE)$values,
      decreasing = TRUE
    )

    if (is.null(raw$spectra[[c_key]])) raw$spectra[[c_key]] <- list()
    if (is.null(raw$spectra[[c_key]][[pop_name]])) {
      raw$spectra[[c_key]][[pop_name]] <- list(population = pop_eigs)
    }
    cell <- raw$spectra[[c_key]][[pop_name]]
    cell$population <- pop_eigs

    if (is.null(raw$n_reps[[c_key]])) raw$n_reps[[c_key]] <- list()
    if (is.null(raw$n_reps[[c_key]][[pop_name]])) raw$n_reps[[c_key]][[pop_name]] <- list()

    needs_more <- character(0)
    for (est in estimator_names) {
      n_done <- raw$n_reps[[c_key]][[pop_name]][[est]]
      if (is.null(n_done)) n_done <- 0L
      if (as.integer(n_done) < EIG_N_TARGET) needs_more <- c(needs_more, est)
    }
    sample_n_done <- raw$n_reps[[c_key]][[pop_name]][["__sample__"]]
    if (is.null(sample_n_done)) sample_n_done <- 0L
    need_sample <- as.integer(sample_n_done) < EIG_N_TARGET

    if (length(needs_more) == 0L && !need_sample) next

    min_done <- EIG_N_TARGET
    if (need_sample) min_done <- min(min_done, as.integer(sample_n_done))
    for (est in needs_more) {
      nd <- raw$n_reps[[c_key]][[pop_name]][[est]]
      if (is.null(nd)) nd <- 0L
      min_done <- min(min_done, as.integer(nd))
    }
    n_to_run <- min(EIG_N_PER_RUN, EIG_N_TARGET - min_done)
    if (n_to_run <= 0L) next

    cat(sprintf("  c=%.2f %s: %d reps (from %d) for %d est%s\n",
                c_val, pop_name, n_to_run, min_done + 1L,
                length(needs_more),
                if (need_sample) " + sample" else ""))
    pop_t0 <- Sys.time()

    seed_base <- 50000L +
      (utf8ToInt(dist_name)[1] %% 1000) * 1000000L +
      (utf8ToInt(pop_name)[1]  %% 1000) * 1000L +
      as.integer(round(c_val * 100))

    for (rep_local in seq_len(n_to_run)) {
      rep_global <- min_done + rep_local
      X <- sample_fn(Sigma, EIG_N, seed_base + rep_global)

      if (need_sample && as.integer(sample_n_done) < rep_global) {
        S_sample <- crossprod(X) / EIG_N
        samp_eigs <- sort(eigen(S_sample, symmetric = TRUE,
                                only.values = TRUE)$values,
                          decreasing = TRUE)
        if (is.null(cell$sample_raw)) {
          cell$sample_raw <- matrix(NA_real_, 0, EIG_P)
        }
        if (nrow(cell$sample_raw) < rep_global) {
          extra <- matrix(NA_real_, rep_global - nrow(cell$sample_raw), EIG_P)
          cell$sample_raw <- rbind(cell$sample_raw, extra)
        }
        cell$sample_raw[rep_global, ] <- samp_eigs
        raw$n_reps[[c_key]][[pop_name]][["__sample__"]] <- rep_global
        sample_n_done <- rep_global
      }

      .nlw_cache$S <- NULL
      for (mname in needs_more) {
        est_n_done <- raw$n_reps[[c_key]][[pop_name]][[mname]]
        if (is.null(est_n_done)) est_n_done <- 0L
        if (as.integer(est_n_done) >= rep_global) next

        S_hat <- tryCatch(
          { out <- ESTIMATORS[[mname]](X)
            out <- as.matrix(out); (out + t(out)) / 2 },
          error = function(e) NULL
        )
        if (is.null(S_hat)) next
        est_eigs <- sort(eigen(S_hat, symmetric = TRUE,
                               only.values = TRUE)$values,
                         decreasing = TRUE)
        if (is.null(cell[[mname]])) {
          cell[[mname]] <- matrix(NA_real_, 0, EIG_P)
        }
        if (nrow(cell[[mname]]) < rep_global) {
          extra <- matrix(NA_real_, rep_global - nrow(cell[[mname]]), EIG_P)
          cell[[mname]] <- rbind(cell[[mname]], extra)
        }
        cell[[mname]][rep_global, ] <- est_eigs
        raw$n_reps[[c_key]][[pop_name]][[mname]] <- rep_global
      }
    }

    raw$spectra[[c_key]][[pop_name]] <- cell
    dist_did_work <- TRUE

    elapsed <- as.numeric(Sys.time() - pop_t0, units = "secs")
    cat(sprintf("    %.1fs\n", elapsed))

    saveRDS(raw, paste0(rds_path, ".tmp.", Sys.getpid()))
    file.rename(paste0(rds_path, ".tmp.", Sys.getpid()), rds_path)
  }  # end pop_name
}  # end c_val

if (dist_did_work) {
  eig_write_json(raw, dist_name)
  cat(sprintf("  Wrote %s + eigenspectrum_%s.json\n", rds_path, dist_name))
} else {
  cat(sprintf("  %s: all eig cells complete, nothing to do.\n", dist_name))
}

cat(sprintf("Eigenspectrum sweep [%s] done in %.1f min.\n",
            dist_name, as.numeric(Sys.time() - eig_t0, units = "mins")))
}  # end if BENCH_RUN_EIG
