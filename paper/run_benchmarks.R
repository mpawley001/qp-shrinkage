# =========================================================================
# run_benchmarks.R — Batch-render all four distribution benchmarks.
#
# Edit N_PER_RUN and P below, then:
#   source("run_benchmarks.R")
# from any RStudio console or terminal.
# =========================================================================

# ---- EDIT THESE ----
N_PER_RUN <- 50      # reps to add per cell this run
P         <- 40      # number of variables (40, 100, 200, 500)
# --------------------

# N_TARGET controls when a cell is "done". Leave at 3000 for production.
N_TARGET <- 3000

# Push to environment so the qmd files pick them up.
Sys.setenv(
  BENCH_N_PER_RUN = as.character(N_PER_RUN),
  BENCH_N_TARGET  = as.character(N_TARGET),
  BENCH_P         = as.character(P)
)

cat(sprintf(
  "=== Batch benchmark: P=%d, N_PER_RUN=%d, N_TARGET=%d ===\n\n",
  P, N_PER_RUN, N_TARGET
))

# Set working directory to paper/ so quarto finds the qmd files and
# relative paths (data/, benchmark_setup.R) resolve correctly.
old_wd <- getwd()
setwd("D:\\OneDrive - AUT University\\6Research projects\\QP Shrinkage\\paper")
cat(sprintf("Working directory: %s\n\n", getwd()))

files <- c(
  "benchmark_gaussian.qmd",
  "benchmark_t5.qmd",
  "benchmark_t3.qmd",
  "benchmark_contam.qmd"
)

batch_start <- Sys.time()

for (f in files) {
  cat(sprintf("\n========== %s ==========\n", f))
  t0 <- Sys.time()

  exit_code <- system(sprintf('quarto render "%s"', f))

  elapsed <- as.numeric(Sys.time() - t0, units = "mins")

  if (exit_code != 0) {
    cat(sprintf("*** %s FAILED (exit %d) after %.1f min ***\n",
                f, exit_code, elapsed))
  } else {
    cat(sprintf("--- %s done in %.1f min ---\n", f, elapsed))
  }
}

total <- as.numeric(Sys.time() - batch_start, units = "mins")
cat(sprintf("\n=== All done. Total: %.1f min ===\n", total))

# Restore original working directory.
setwd(old_wd)
