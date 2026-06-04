@echo off
REM =========================================================================
REM run_benchmarks.bat — Run all four distribution benchmarks in parallel.
REM
REM Edit the two parameters below, then run from the paper/ directory.
REM Each distribution gets its own window so you can watch progress.
REM =========================================================================

REM ---- EDIT THESE ----
set BENCH_N_PER_RUN=100
set BENCH_N_TARGET=1000
set BENCH_P=40
REM --------------------

set QUARTO="C:\Program Files\RStudio\resources\app\bin\quarto\bin\quarto.exe"

echo === Batch benchmark: P=%BENCH_P%, N_PER_RUN=%BENCH_N_PER_RUN%, N_TARGET=%BENCH_N_TARGET% ===
echo Launching 4 parallel renders...

cd /d "%~dp0"

start "Gaussian" cmd /k %QUARTO% render benchmark_gaussian.qmd
start "t5"       cmd /k %QUARTO% render benchmark_t5.qmd
start "t3"       cmd /k %QUARTO% render benchmark_t3.qmd
start "contam"   cmd /k %QUARTO% render benchmark_contam.qmd

echo All 4 launched. Each runs in its own window.
pause
