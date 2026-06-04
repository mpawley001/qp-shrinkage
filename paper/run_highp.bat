@echo off
REM =========================================================================
REM run_highp.bat — targeted high-p convergence subset (gap-vs-p experiment).
REM
REM Runs ONLY the populations / c-values / distributions needed to show that
REM the NLW->PAVA-LOO gap closes with p under Gaussian but persists under
REM heavy tails (the refutation of the "it's just finite-sample edge effects"
REM critique). Writes to P-suffixed JSONs (e.g. benchmark_v2_full_p100.json),
REM so the p=40 production data is never touched. Eigenspectrum sweep is OFF.
REM
REM Edit BENCH_P to 200 / 500 for further points on the convergence curve.
REM =========================================================================

REM ---- EDIT THESE ----
set BENCH_P=500
set BENCH_N_PER_RUN=20
set BENCH_N_TARGET=500
set "BENCH_POPS=BS,AR1"
set "BENCH_CS=0.30,0.95,1.10"
set BENCH_RUN_EIG=0
REM --------------------

set QUARTO="C:\Program Files\RStudio\resources\app\bin\quarto\bin\quarto.exe"

echo === High-p subset: P=%BENCH_P%, pops=%BENCH_POPS%, c=%BENCH_CS% ===
echo N_PER_RUN=%BENCH_N_PER_RUN%, N_TARGET=%BENCH_N_TARGET%, eig sweep OFF
echo Launching gaussian + t5 only...

cd /d "%~dp0"

start "Gaussian p=%BENCH_P%" cmd /k %QUARTO% render benchmark_gaussian.qmd
start "t5 p=%BENCH_P%"       cmd /k %QUARTO% render benchmark_t5.qmd

echo Both launched. Each runs in its own window.
echo (To add t3/contam later, launch those benchmark_*.qmd renders too.)
pause
