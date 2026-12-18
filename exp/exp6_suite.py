"""Experiment 6 (Section 9.2, Appendix J.1): 432-case American Put suite, IECOS and DSINC vs the finest FD grid.

Run from the repo root: ``python -m exp.exp6_suite [--full] [--n N]``. The default prices a seeded random subset of
EXP6_N_RUN cases; ``--full`` prices all 432. Outputs in results/: exp6_cases.csv (one row per parameter case),
exp6_summary.json (summary statistics and strata).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.dsinc import dsinc_price  # noqa: E402
from src.fd import fd_solve  # noqa: E402
from src.iecos import iecos_put  # noqa: E402
from src.suite import build_suite, case_model, select_cases, summarize  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def price_case(c: dict) -> dict:
    """FD (finest grid, control variate), IECOS and DSINC American Put prices of one case."""
    m = case_model(c)
    fd = fd_solve(m, c["S0"], c["K"], c["v0"], "put", C.EXP6_FD_GRID_RUN)
    ie = iecos_put(m, c["S0"], c["K"], c["v0"])
    ds = dsinc_price(m, c["S0"], c["K"], c["v0"], "put")
    return {**c, "fd": fd["price"], "iecos": ie["price"], "dsinc": ds["price"],
            "d_iecos": abs(ie["price"] - fd["price"]), "d_dsinc": abs(ds["price"] - fd["price"])}


def strata(rows: list[dict]) -> dict:
    """Median differences by maturity, Feller-ratio class and vol-of-vol."""
    out = {}
    for name, key in (("maturity", lambda r: f"T={r['T']}"), ("vol_of_vol", lambda r: f"xi={r['xi']}"),
                      ("feller", lambda r: "Fe<1" if r["feller"] < 1 else "Fe>=1")):
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(key(r), []).append(r)
        out[name] = {g: dict(n=len(v), median_iecos=float(np.median([r["d_iecos"] for r in v])),
                             median_dsinc=float(np.median([r["d_dsinc"] for r in v])),
                             frac_iecos_above_1e2=float(np.mean([r["d_iecos"] > 1e-2 for r in v])))
                     for g, v in sorted(groups.items())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--time-limit", type=float, default=None,
                    help="stop pricing new cases after this many seconds (the cases priced so far are summarized)")
    args = ap.parse_args()
    suite = build_suite()
    assert len(suite) == C.EXP6_N_PAPER
    n = len(suite) if args.full else (args.n or C.EXP6_N_RUN)
    cases = select_cases(suite, n, C.EXP6_SEED)
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(C.EXP6_WORKERS) as pool:
        futures = [pool.submit(price_case, c) for c in cases]
        for fut in as_completed(futures):
            rows.append(fut.result())
            print(f"priced {len(rows)}/{len(cases)} cases, {time.time() - t0:.0f} s", flush=True)
            if args.time_limit is not None and time.time() - t0 > args.time_limit:
                for g in futures:
                    g.cancel()
                break
    rows.sort(key=lambda r: (r["K"], r["T"], r["rd"], r["rf"], r["v0"], r["rho"], r["xi"]))
    elapsed = time.time() - t0
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "exp6_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = summarize(np.array([r["d_iecos"] for r in rows]), np.array([r["d_dsinc"] for r in rows]))
    s.update(paper=dict(median_iecos=7.2e-2, median_dsinc=4.3e-3, frac_iecos_above_1e2=0.84, max_iecos=1.46,
                        frac_dsinc_below_1e2=0.71, max_dsinc=8e-2, median_ratio=12, p90_ratio=250),
             n_fe_below_1_suite=sum(c["feller"] < 1 for c in suite), min_feller_suite=min(c["feller"] for c in suite),
             n_fe_below_1_run=sum(r["feller"] < 1 for r in rows), strata=strata(rows),
             seconds_total=elapsed, seconds_per_case_per_worker=elapsed * C.EXP6_WORKERS / len(rows),
             full=bool(args.full))
    (RESULTS / "exp6_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps({k: v for k, v in s.items() if k != "strata"}, indent=2))


if __name__ == "__main__":
    main()
