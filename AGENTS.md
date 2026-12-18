# Guide for coding agents

Implements the numerical experiments of Andersen, Itkin, Kazbek, "Valuing American options and Flexible Forwards
contracts in time-dependent models" (arXiv 2606.27335v2): DSINC, IECOS and an extrapolated FD reference for American
Puts/Calls and FX flexible forwards under time-dependent Heston coefficients.

## Layout
`src/` flat library modules (all parameters in `src/config.py`), `exp/` experiment scripts, `tests/` pytest files,
`results/` aggregate tables, static `.png` figures and `RESULTS.md`, `data/` (empty package; the experiments use
synthetic model parameters only, no market data).

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"`
- Experiments: `python -m exp.<name>` from the repo root (names in README.md); `./reproduce.sh` runs everything.
  Full paper configuration of Experiment 6: `python -m exp.exp6_suite --full` (432 cases, hours).

## Conventions
- Parameters only in `src/config.py` (module-level variables with meaning/unit/source comments).
- Data only through `data/` (none is needed here); API keys only in an uncommitted `.env`.
- Never commit time series, caches or `.html`; `results/` holds aggregate tables and static images only.
- Tests live in `tests/`; unit tests use small synthetic inputs.
- Experiment commands overwrite files in `results/`; after a rerun check the numbers and verdicts in
  `results/RESULTS.md` against the new files and update them by hand.
