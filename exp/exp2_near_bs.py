"""Experiment 2 (Section 9.1, near Black-Scholes limit): kappa=200, xi=0.001 against the Black-Scholes American Put.

Run from the repo root: ``python -m exp.exp2_near_bs [--full]``. The default runs the 1D Black-Scholes FD reference,
IECOS and DSINC with near_bs=True for the first setting (n,l,Mv,ny)=(8,12,9,56); ``--full`` adds the second setting
(10,18,11,64) and the optional Heston FD reference. Outputs in results/: exp2_near_bs_table.csv and
exp2_near_bs_summary.json (rows of the table are methods).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from src import config as C
from src.bs_fd import bs_american_put_reference, bs_european_put
from src.dsinc import dsinc_price
from src.european import european_price
from src.fd import fd_reference, fd_solve
from src.iecos import iecos_put
from src.model import HestonModel, constant_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def cir_std_check(model: HestonModel, v0: float, n_t: int = 2001) -> dict:
    """Largest standard deviation of v_t over t in [0, T] under the CIR law and the Bessel order 2 kappa theta/xi^2 - 1."""
    kappa, theta, xi, T = model.kappas[0], float(model.theta(0.0)), model.xis[0], model.T
    t = np.linspace(0.0, T, n_t)
    e = np.exp(-kappa * t)
    var = v0 * xi**2 / kappa * (e - e**2) + theta * xi**2 / (2.0 * kappa) * (1.0 - e) ** 2
    k = int(np.argmax(var))
    return dict(max_std=float(np.sqrt(var[k])), t_at_max=float(t[k]), std_at_T=float(np.sqrt(var[-1])),
                std_bound_paper=C.EXP2_STD_BOUND, bound_satisfied=bool(np.sqrt(var[k]) <= C.EXP2_STD_BOUND),
                bessel_order=float(2.0 * kappa * theta / xi**2 - 1.0), feller_ratio=float(2.0 * kappa * theta / xi**2))


def heston_fd_optional(model: HestonModel) -> dict | None:
    """FD reference on the Heston near-BS model, kept only if the first grid is cheap and the run is stable."""
    S0, K, v0 = C.EXP2_S0, C.EXP2_K, C.EXP2_V0
    tic = time.perf_counter()
    first = fd_solve(model, S0, K, v0, "put", C.FD_GRID_1)
    if first["seconds"] * 3 > C.EXP2_HESTON_FD_MAX_SECONDS or not np.isfinite(first["price"]):
        return None
    ref = fd_reference(model, S0, K, v0, "put")
    return dict(price=ref["reference"], prices=ref["prices"], p_obs=ref["p_obs"], seconds=time.perf_counter() - tic)


def run(full: bool) -> tuple[list[dict], dict]:
    S0, K, v0 = C.EXP2_S0, C.EXP2_K, C.EXP2_V0
    model = constant_model(C.EXP2_KAPPA, C.EXP2_THETA, C.EXP2_XI, C.EXP2_RHO, C.EXP2_RD, C.EXP2_RF, C.EXP2_T)
    sigma = float(np.sqrt(C.EXP2_THETA))
    euro_h = european_price(model, S0, K, v0, "put")
    euro_bs = bs_european_put(S0, K, C.EXP2_RD, C.EXP2_RF, sigma, C.EXP2_T)
    rows, extra = [], {}

    def add(name: str, euro: float, amer: float, seconds: float, key: str | None = None) -> None:
        pa, pe = C.EXP2_PAPER.get(key or name, (None, None))
        rows.append(dict(method=name, european=euro, american=amer, eep=amer - euro, paper_american=pa, paper_eep=pe,
                         seconds=seconds))

    add("european_heston_cos", euro_h, euro_h, 0.0, "european")
    rows[-1]["paper_american"] = C.EXP2_PAPER_EUROPEAN
    rows[-1]["eep"] = 0.0
    bs = bs_american_put_reference(S0, K, C.EXP2_RD, C.EXP2_RF, sigma, C.EXP2_T)
    add("bs_fd_reference", bs["european"], bs["reference"], bs["seconds"], "fd_reference")
    extra["bs_fd"] = dict(prices=bs["prices"], p_obs=bs["p_obs"], order_used=bs["extrapolation_order_used"],
                          european_closed_form=euro_bs, grid1=list(C.EXP2_BS_GRID1))
    io = iecos_put(model, S0, K, v0, truncation=C.EXP2_IECOS_TRUNCATION)
    add("iecos", io["european"], io["price"], io["seconds"])
    settings = C.EXP2_SETTINGS if full else C.EXP2_SETTINGS[:1]
    for (n, l, Mv, ny) in settings:
        d = dsinc_price(model, S0, K, v0, "put", n=n, l=l, Mv=Mv, ny=ny, near_bs=True)
        add(f"dsinc_{n}_{l}_{Mv}_{ny}", d["european"], d["price"], d["seconds"])
        extra[f"dsinc_{n}_{l}_{Mv}_{ny}"] = dict(iterations=d["iterations"], residual=d["residual"])
    if full:
        hf = heston_fd_optional(model)
        if hf is None:
            extra["heston_fd"] = "skipped: first grid too slow or unstable"
        else:
            add("heston_fd_reference", euro_h, hf["price"], hf["seconds"], "fd_reference")
            extra["heston_fd"] = hf
    summary = dict(
        european_heston=euro_h, european_black_scholes=euro_bs, european_paper=C.EXP2_PAPER_EUROPEAN,
        european_diff_heston_vs_bs=euro_h - euro_bs, full=full, cir=cir_std_check(model, v0), **extra)
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper configuration (both DSINC settings, Heston FD)")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    rows, summary = run(args.full)
    with open(RESULTS / "exp2_near_bs_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS / "exp2_near_bs_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    for r in rows:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(summary["cir"], indent=1))


if __name__ == "__main__":
    main()
