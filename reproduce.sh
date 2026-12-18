#!/usr/bin/env bash
# Runs the tests and every experiment in the configuration reported in results/RESULTS.md.
set -e
export OMP_NUM_THREADS=1
python -m pytest -m "not market_data"
python -m exp.exp1_cir_cos
python -m exp.exp2_near_bs --full
python -m exp.exp3_low_feller
python -m exp.exp4_duality --full
python -m exp.exp5_benchmark
python -m exp.exp6_suite            # reduced random subset; add --full for all 432 cases
python -m exp.exp7_haentjens
python -m exp.exp8_nonlinearity --full
python -m exp.exp9_surface_difference --full
python -m exp.exp10_flexible_forward --full
