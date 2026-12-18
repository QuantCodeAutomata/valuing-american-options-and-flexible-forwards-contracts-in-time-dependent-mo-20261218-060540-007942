# Valuing American options and Flexible Forwards contracts in time-dependent models

Replication of: Andersen, Itkin, Kazbek, *Valuing American options and Flexible Forwards contracts in
time-dependent models* (arXiv 2606.27335v2, q-fin.CP).

The paper prices American Puts/Calls and FX flexible forwards in a Heston model with deterministic time-dependent
coefficients by the DSINC method (damped-Sinc exercise-region expectations, Chebyshev time collocation of the exercise
surface, Anderson-accelerated fixed point), and compares it with IECOS (integral-equation cosine scheme) and an
extrapolated finite-difference reference (FDR). All experiments use synthetic model parameters only; no market data
is used, so no API keys are needed.

## Layout
- `src/` model code: `cf.py` (piecewise Riccati joint characteristic function), `european.py` (COS European
  price), `model.py` (Table 1 / constant / dual models), `fd.py` (Appendix J FD solver, extrapolated reference),
  `iecos.py`, `dsinc.py` + `dsinc_kernel.py`, `cir_cos.py`, `bs_fd.py`, `mc_variance.py`, `surface_metrics.py`,
  `suite.py`, and `config.py` (all parameters).
- `exp/` one script per experiment; `tests/` pytest suite; `results/` aggregate tables, static figures and
  `RESULTS.md` (findings, deviations, items not reproduced).

## Usage
```
pip install -r requirements.txt
python -m pytest -m "not market_data"
./reproduce.sh                       # tests and all experiments
python -m exp.exp6_suite --full      # all 432 cases of Experiment 6 (several hours)
```
Experiments: `exp1_cir_cos` (Fig. 1), `exp2_near_bs` (Sec. 9.1 near-BS test), `exp3_low_feller` (Table 2 and
refinements), `exp4_duality` (Prop. 2 duality), `exp5_benchmark` (Table 3), `exp6_suite` (432-case suite),
`exp7_haentjens` (Tables 4-5), `exp8_nonlinearity` (Eq. 53, Fig. 5), `exp9_surface_difference` (Fig. 6),
`exp10_flexible_forward` (Figs. 7-10). Each is run as `python -m exp.<name>` from the repository root; the
commands overwrite the files in `results/`.
