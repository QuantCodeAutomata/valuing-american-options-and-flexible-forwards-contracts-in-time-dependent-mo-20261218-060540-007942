"""Experiment 5 (Section 9.2, Table 3): American Put benchmark, FD vs IECOS vs DSINC.

Run from the repo root: ``python -m exp.exp5_benchmark [--full]``. The default run already uses the paper configuration
(FD1-FD3 with control variate, FD3 without, extrapolated FD reference, IECOS N_t=51, N_x=N_v=64, DSINC n=5, l=6, n_y=40,
M_v=12, N_omega=600, both models, DSINC convergence study on the time-homogeneous model); ``--full`` is accepted for
interface uniformity and additionally repeats the convergence study on the time-inhomogeneous model.
Timings are single-threaded (OMP_NUM_THREADS=1 is set below).

Outputs in results/: exp5_table3.csv (rows = method x model), exp5_convergence.csv, exp5_summary.json, exp5_errors.png.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config as C
from src.dsinc import dsinc_price
from src.european import european_price
from src.fd import fd_reference
from src.iecos import iecos_put
from src.model import HestonModel, constant_model, homogeneous_bench_model, table1_model

RESULTS = Path(__file__).resolve().parent.parent / "results"
METHODS = ("FD1", "FD2", "FD3", "FD3_noCV", "FDR", "IECOS", "DSINC")


# ---------------------------------------------------------------------------------------------------------------
# independent European check: textbook Heston characteristic function inside the COS method (Section 3)
# ---------------------------------------------------------------------------------------------------------------
def heston_cf_little_trap(u: np.ndarray, kappa: float, theta: float, xi: float, rho: float, rd: float, rf: float,
                          T: float, x0: float, v0: float) -> np.ndarray:
    """Heston (1993) CF of x_T = log(S_T/K) in the 'little trap' formulation, drift rd - rf, x_0 = log(S_0/K)."""
    b = kappa - 1j * rho * xi * u
    d = np.sqrt(b**2 + xi**2 * (u**2 + 1j * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    big_c = kappa * theta / xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    big_d = (b - d) / xi**2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(1j * u * (x0 + (rd - rf) * T) + big_c + big_d * v0)


def heston_cos_put(kappa: float, theta: float, xi: float, rho: float, rd: float, rf: float, T: float, S0: float,
                   K: float, v0: float, N: int = C.EXP5_STD_COS_N, L: float = C.EXP5_STD_COS_L) -> float:
    """European Put by COS with the closed-form Heston CF; truncation from the analytic mean/variance bound."""
    x0 = np.log(S0 / K)
    c1 = x0 + (rd - rf) * T + (1.0 - np.exp(-kappa * T)) * (theta - v0) / (2.0 * kappa) - 0.5 * theta * T
    sd = np.sqrt(max(v0, theta, 0.5) * T)
    a, b = min(c1 - L * sd, -1e-3), max(c1 + L * sd, 1e-3)
    w = np.arange(N) * np.pi / (b - a)
    phi = heston_cf_little_trap(w, kappa, theta, xi, rho, rd, rf, T, x0, v0)
    chi = (np.cos(-w * a) - np.exp(a) + w * np.sin(-w * a)) / (1 + w**2)
    psi = np.empty(N)
    psi[0] = -a
    psi[1:] = np.sin(-w[1:] * a) / w[1:]
    vk = 2.0 / (b - a) * K * (psi - chi)
    terms = np.real(phi * np.exp(-1j * w * a)) * vk
    terms[0] *= 0.5
    return float(np.exp(-rd * T) * terms.sum())


def split_constant_model(kappa: float, theta: float, xi: float, rho: float, rd: float, rf: float, T: float,
                         pieces: int = 3) -> HestonModel:
    """Constant coefficients written as `pieces` identical pieces, so the recursive propagation of Eq. (6) is exercised."""
    m = constant_model(kappa, theta, xi, rho, rd, rf, T)
    return replace(m, breaks=tuple(T * (i + 1) / pieces for i in range(pieces)), kappas=(kappa,) * pieces,
                   xis=(xi,) * pieces, rhos=(rho,) * pieces)


def european_check() -> dict:
    """Recursive (piecewise joint-CF) COS vs textbook Heston COS on the constant-coefficient benchmark."""
    h = homogeneous_bench_model()
    args = (h.kappas[0], h.a_th, h.xis[0], h.rhos[0], h.A_rd, h.A_rf, h.T)
    S0, K, v0 = C.S0_BENCH, C.K_BENCH, C.V0_BENCH
    std = heston_cos_put(*args, S0, K, v0)
    rec_one = european_price(h, S0, K, v0, "put")
    rec_split = european_price(split_constant_model(*args), S0, K, v0, "put")
    inh = european_price(table1_model(), S0, K, v0, "put")
    return {"textbook_cos": std, "recursive_one_piece": rec_one, "recursive_three_pieces": rec_split,
            "diff_one_piece": rec_one - std, "diff_three_pieces": rec_split - std,
            "tolerance": C.EXP5_EURO_TOL, "within_tolerance": max(abs(rec_one - std), abs(rec_split - std)) < C.EXP5_EURO_TOL,
            "inhomog_recursive": inh, "inhomog_paper": C.EXP5_EURO_PAPER["inhomog"],
            "homog_paper": C.EXP5_EURO_PAPER["homog"]}


# ---------------------------------------------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------------------------------------------
def run_model(name: str, model: HestonModel, run_fd: bool = True, fd_grid: tuple[int, int, int] = C.FD_GRID_1,
              iecos_kw: dict | None = None, dsinc_kw: dict | None = None) -> tuple[list[dict], dict]:
    """All methods of Table 3 on one model; returns table rows and the reference/European values.

    fd_grid, iecos_kw, dsinc_kw override the paper settings (used by the fast tests only).
    """
    S0, K, v0 = C.S0_BENCH, C.K_BENCH, C.V0_BENCH
    euro = european_price(model, S0, K, v0, "put")
    res: dict[str, tuple[float, float | None]] = {}
    ref = None
    if run_fd:
        fd = fd_reference(model, S0, K, v0, "put", grid1=fd_grid)
        ref = fd["reference"]
        for i in range(3):
            res[f"FD{i + 1}"] = (fd["prices"][i], fd["seconds"][i])
        res["FD3_noCV"] = (fd["prices_no_cv"][-1], fd["seconds"][-1])
        res["FDR"] = (ref, float(sum(fd["seconds"])))
        print(f"[{name}] FD: {fd['prices']} ref={ref:.8f} p_obs={fd['p_obs']} ({sum(fd['seconds']):.0f}s)", flush=True)
    ie = iecos_put(model, S0, K, v0, **(iecos_kw or {}))
    res["IECOS"] = (ie["price"], ie["seconds"])
    print(f"[{name}] IECOS {ie['price']:.8f} ({ie['seconds']:.0f}s)", flush=True)
    ds = dsinc_price(model, S0, K, v0, "put", **(dsinc_kw or {}))
    res["DSINC"] = (ds["price"], ds["seconds"])
    print(f"[{name}] DSINC {ds['price']:.8f} ({ds['seconds']:.0f}s, it={ds['iterations']}, res={ds['residual']:.1e})", flush=True)
    rows = []
    for m in METHODS:
        if m not in res:
            continue
        price, sec = res[m]
        pp, pe, ps = C.EXP5_PAPER[name][m]
        rows.append(dict(model=name, method=m, european=euro, american=price, eep=price - euro,
                         error_vs_ref=(price - ref) if ref is not None and m not in ("FDR", "FD3_noCV") else None,
                         seconds=sec, paper_american=pp, paper_error=pe, paper_seconds=ps,
                         diff_to_paper=price - pp))
    return rows, {"european": euro, "reference": ref, "dsinc_iterations": ds["iterations"], "dsinc_residual": ds["residual"]}


def convergence_study(name: str, model: HestonModel, base_price: float, std: dict | None = None,
                      steps: dict | None = None) -> list[dict]:
    """DSINC price changes when one of (n, M_v, n_y) is varied at a time from the standard settings.

    std and steps override the standard settings and C.EXP5_CONV_STEPS (used by the fast tests only).
    """
    std = std or dict(n=C.DSINC_N, Mv=C.DSINC_MV, ny=C.DSINC_NY)
    steps = steps or C.EXP5_CONV_STEPS
    runs: dict[tuple[str, int], tuple[float, float]] = {}
    for key, vals in steps.items():
        for val in vals:
            out = dsinc_price(model, C.S0_BENCH, C.K_BENCH, C.V0_BENCH, "put", **{**std, key: val})
            runs[(key, val)] = (out["price"], out["seconds"])
            print(f"[{name}] DSINC {key}={val}: {out['price']:.9f} ({out['seconds']:.0f}s)", flush=True)
    rows = []
    for key, (lo, hi) in steps.items():
        (p_lo, s_lo), (p_hi, s_hi) = runs[(key, lo)], runs[(key, hi)]
        rows.append(dict(model=name, parameter=key, standard=std[key], low=lo, high=hi, price_standard=base_price,
                         price_low=p_lo, price_high=p_hi, change_standard_to_high=p_hi - base_price,
                         change_low_to_high=p_hi - p_lo, paper_change=C.EXP5_CONV_PAPER[key],
                         seconds_low=s_lo, seconds_high=s_hi))
    return rows


def plot_errors(rows: list[dict], path: Path) -> None:
    """Static grouped bar plot of absolute errors vs the FD reference (log scale), one group per method."""
    methods = ["FD1", "FD2", "FD3", "IECOS", "DSINC"]
    models = sorted({r["model"] for r in rows if r["error_vs_ref"] is not None})
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / max(len(models), 1)
    for j, mod in enumerate(models):
        vals = []
        for m in methods:
            r = next((r for r in rows if r["model"] == mod and r["method"] == m), None)
            vals.append(abs(r["error_vs_ref"]) if r and r["error_vs_ref"] is not None else np.nan)
        ax.bar(np.arange(len(methods)) + j * width, vals, width, label=mod)
    ax.set_xticks(np.arange(len(methods)) + width * (len(models) - 1) / 2, methods)
    ax.set_yscale("log")
    ax.set_ylabel("|price - FD reference|")
    ax.set_title("Table 3: error vs extrapolated FD reference")
    ax.legend(title="model")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(rows: list[dict], conv: list[dict], summary: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    for fname, data in (("exp5_table3.csv", rows), ("exp5_convergence.csv", conv)):
        if data:
            with open(RESULTS / fname, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)
    (RESULTS / "exp5_summary.json").write_text(json.dumps(summary, indent=2))
    plot_errors(rows, RESULTS / "exp5_errors.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="also run the DSINC convergence study on the inhomogeneous model")
    args = ap.parse_args()
    t0 = time.perf_counter()
    rows: list[dict] = []
    conv: list[dict] = []
    summary: dict = {"full": args.full, "european_check": european_check(), "models": {}}
    print("European check:", summary["european_check"], flush=True)
    for name, model in (("homog", homogeneous_bench_model()), ("inhomog", table1_model())):
        r, info = run_model(name, model)
        rows += r
        summary["models"][name] = info
        if name == "homog" or args.full:
            dsinc_price_std = next(x["american"] for x in r if x["method"] == "DSINC")
            conv += convergence_study(name, model, dsinc_price_std)
        summary["wall_seconds"] = time.perf_counter() - t0
        write_outputs(rows, conv, summary)
    for r in rows:
        err = r["error_vs_ref"]
        print(f"{r['model']:8s} {r['method']:9s} {r['american']:.6f} err={err if err is None else format(err, '+.2e')} "
              f"{r['seconds']:.1f}s (paper {r['paper_american']}, {r['paper_error']}, {r['paper_seconds']})")
    print(f"wall time {summary['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
