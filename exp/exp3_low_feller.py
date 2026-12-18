"""Experiment 3 (Section 9.1, Table 2 and sub-experiments): low Feller ratio kappa=0.5, theta=0.05, xi=0.8.

Run from the repo root: ``python -m exp.exp3_low_feller`` (``--only-short`` re-runs only part (d)). The default run already is the paper configuration
(about 15 minutes single-threaded), so there is no --full flag. Outputs in results/ (rows = rho values / refinement
variants / grid-and-spline combinations, never dates):
  exp3_table2.csv, exp3_table2.png          (a) EEP by FD reference, IECOS, DSINC for each rho
  exp3_summary.json                         (a) FD exercise spots at t=0, low-variance occupation probability
  exp3_refinements.csv                      (b) DSINC refinements at rho=0.9
  exp3_interp_error.csv                     (c) interpolation error of the exercise levels
  exp3_short_lag.json                       (d) short-lag exercise probability
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import ncx2

from src import config as C
from src.dsinc import default_v_nodes, dsinc_price, exercise_probability_short_lag
from src.european import european_price
from src.fd import fd_reference, fd_solve, richardson
from src.iecos import iecos_put
from src.mc_variance import exercise_probability_mc
from src.model import HestonModel, constant_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_model(rho: float) -> HestonModel:
    return constant_model(C.EXP3_KAPPA, C.EXP3_THETA, C.EXP3_XI, rho, C.EXP3_RD, C.EXP3_RF, C.EXP3_T)


def write_csv(name: str, rows: list[dict]) -> None:
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rel_err(x: float | None, ref: float) -> float | None:
    return None if x is None else (x - ref) / ref


def fd_with_surface(model: HestonModel) -> tuple[dict, dict]:
    """Nested-grid FD reference, keeping the surface of the finest grid (same computation as fd_reference)."""
    runs = []
    for i in range(C.FD_NREF):
        grid = tuple(2**i * g for g in C.EXP3_FD_GRID1)
        runs.append(fd_solve(model, C.EXP3_S0, C.EXP3_K, C.EXP3_V0, "put", grid, return_surface=(i == C.FD_NREF - 1)))
    prices = [r["price"] for r in runs]
    ref, p_obs, p_used = richardson(prices)
    return dict(reference=ref, prices=prices, p_obs=p_obs, seconds=[r["seconds"] for r in runs]), runs[-1]["surface"]


def table2_row(rho: float) -> tuple[dict, dict | None, dict | None]:
    """One row of Table 2; for rho = EXP3_RHO_HIGH also the finest FD surface and the DSINC surface output."""
    model = make_model(rho)
    S0, K, v0 = C.EXP3_S0, C.EXP3_K, C.EXP3_V0
    high = rho == C.EXP3_RHO_HIGH
    euro = european_price(model, S0, K, v0, "put")
    if high:
        fd, fd_surface = fd_with_surface(model)
    else:
        fd, fd_surface = fd_reference(model, S0, K, v0, "put", grid1=C.EXP3_FD_GRID1), None
    fd_eep = fd["reference"] - euro
    io = iecos_put(model, S0, K, v0, Nx=C.EXP3_IECOS_N, Nv=C.EXP3_IECOS_N)
    ds = None
    if abs(rho) < 1.0:
        ds = dsinc_price(model, S0, K, v0, "put", return_surface=high)
    i = C.EXP3_RHOS.index(rho)
    ds_eep = None if ds is None else ds["eep"]
    row = dict(rho=rho, fd=fd_eep, iecos=io["eep"], dsinc=ds_eep, paper_fd=C.EXP3_PAPER_FD[i],
               paper_iecos=C.EXP3_PAPER_IECOS[i], paper_dsinc=C.EXP3_PAPER_DSINC[i],
               rel_err_iecos=rel_err(io["eep"], fd_eep), rel_err_dsinc=rel_err(ds_eep, fd_eep),
               fd_p_obs=fd["p_obs"], seconds_fd=float(sum(fd["seconds"])),
               seconds_iecos=io["seconds"], seconds_dsinc=None if ds is None else ds["seconds"],
               dsinc_residual=None if ds is None else ds["residual"])
    return row, fd_surface, ds


def plot_table2(rows: list[dict]) -> None:
    rho = np.array([r["rho"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, lab, mk in (("fd", "FD reference", "o-"), ("iecos", "IECOS", "s-"), ("dsinc", "DSINC", "^-")):
        y = np.array([np.nan if r[key] is None else r[key] for r in rows])
        ax[0].plot(rho, y, mk, label=lab)
        yp = np.array([np.nan if r["paper_" + key] is None else r["paper_" + key] for r in rows])
        ax[0].plot(rho, yp, mk[0], mfc="none", ls="--", alpha=0.5, label=f"{lab} (paper)")
    ax[0].set_xlabel("rho")
    ax[0].set_ylabel("EEP")
    ax[0].set_title("Table 2: early exercise premium, low Feller")
    ax[0].legend(fontsize=7)
    for key, lab in (("rel_err_iecos", "IECOS"), ("rel_err_dsinc", "DSINC")):
        y = np.array([np.nan if r[key] is None else 100 * r[key] for r in rows])
        ax[1].plot(rho, y, "o-", label=lab)
    ax[1].axhline(0.0, color="k", lw=0.5)
    ax[1].set_xlabel("rho")
    ax[1].set_ylabel("relative error vs FD reference (%)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp3_table2.png", dpi=130)
    plt.close(fig)


def exercise_spots(surface: dict) -> dict:
    """Largest exercise spot at t=0 on the finest FD grid, interpolated in v (Section 9.1)."""
    S0row = np.asarray(surface["S_star"][0], float)
    v = np.asarray(surface["v"], float)
    ok = np.isfinite(S0row)
    spots = [float(np.interp(x, v[ok], S0row[ok])) for x in C.EXP3_SPOT_VS]
    return dict(v=list(C.EXP3_SPOT_VS), spot=spots, paper=list(C.EXP3_PAPER_SPOTS), t_first=float(surface["t"][0]))


def low_variance_probability(level: float = C.EXP3_LOWV_LEVEL, v0: float = C.EXP3_V0) -> dict:
    """Time average over (0, T] of P(v_t < level) under the CIR law (non-central chi-square)."""
    kappa, theta, xi, T = C.EXP3_KAPPA, C.EXP3_THETA, C.EXP3_XI, C.EXP3_T
    t = (np.arange(C.EXP3_NT_PROB) + 0.5) * T / C.EXP3_NT_PROB
    e = np.exp(-kappa * t)
    c = 4.0 * kappa / (xi**2 * (1.0 - e))
    p = ncx2.cdf(c * level, 4.0 * kappa * theta / xi**2, c * v0 * e)
    return dict(level=level, time_average=float(p.mean()), at_T=float(p[-1]), paper=C.EXP3_PAPER_LOWV_PROB)


def refined_nodes(model: HestonModel) -> np.ndarray:
    """18 nodes: the 12-node default grid with its lowest node moved to 0 plus six geometric nodes in [1e-5, 0.02]."""
    base = default_v_nodes(model, C.EXP3_V0, C.EXP3_NODES_ORIG)
    base[0] = 0.0
    lo, hi, n = C.EXP3_REFINED_NEW_NODES
    nodes = np.sort(np.concatenate([base, np.geomspace(lo, hi, n)]))
    assert len(nodes) == C.EXP3_NODES_REFINED
    return nodes


def refinements(model: HestonModel, base: dict, fd_eep: float) -> tuple[list[dict], dict]:
    """(b) DSINC refinements at rho=0.9; returns rows and the surface outputs of baseline and 'all'."""
    S0, K, v0 = C.EXP3_S0, C.EXP3_K, C.EXP3_V0
    nodes18 = refined_nodes(model)
    variants = {
        "baseline": None,
        "refined_nodes": dict(v_nodes=nodes18, Mv=len(nodes18)),
        "spline_quarter": dict(spline_var="quarter"),
        "cond_var_mean": dict(cond_var_mean=True),
        "all_three": dict(v_nodes=nodes18, Mv=len(nodes18), spline_var="quarter", cond_var_mean=True),
    }
    rows, surfaces = [], {}
    for name, kw in variants.items():
        out = base if kw is None else dsinc_price(model, S0, K, v0, "put", return_surface=(name == "all_three"), **kw)
        if kw is None or name == "all_three":
            surfaces[name] = out
        rows.append(dict(variant=name, eep=out["eep"], fd_eep=fd_eep, rel_err=(out["eep"] - fd_eep) / fd_eep,
                         abs_rel_err=abs(out["eep"] - fd_eep) / fd_eep, seconds=out["seconds"],
                         iterations=out["iterations"], residual=out["residual"],
                         paper_rel_err=C.EXP3_PAPER_REFINE.get(name if name in C.EXP3_PAPER_REFINE else
                                                               "all" if name == "all_three" else "")))
        log(f"refinement {name}: eep={out['eep']:.5f} rel_err={rows[-1]['rel_err']:+.4f} {out['seconds']:.0f}s")
    return rows, surfaces


def interpolation_error(model: HestonModel, fd_surface: dict) -> list[dict]:
    """(c) Hold the FD exercise levels fixed, sample them (cubic spline in sqrt(v) of the FD grid) on a variance grid, recover them at the 'original' nodes below
    0.005 by a cubic spline in v^p and average |dx*| over the interior dates (nodes where FD has no exercise region are skipped)."""
    T = C.EXP3_T
    t_fd, v_fd = np.asarray(fd_surface["t"], float), np.asarray(fd_surface["v"], float)
    X_fd = np.log(np.asarray(fd_surface["S_star"], float) / C.EXP3_K)
    dates = T * np.arange(1, C.EXP3_INTERP_N_DATES + 1) / (C.EXP3_INTERP_N_DATES + 1)
    t_u, idx = np.unique(t_fd, return_index=True)
    X_dates = np.array([[np.interp(d, t_u, X_fd[idx, j]) for j in range(len(v_fd))] for d in dates])
    lo, hi, n = C.EXP3_INTERP_V_RANGE
    v_orig = np.geomspace(lo, hi, n)
    fd_curves = []
    for k in range(len(dates)):
        ok = np.isfinite(X_dates[k])
        fd_curves.append(CubicSpline(np.sqrt(v_fd[ok]), X_dates[k, ok]))
    truth = np.array([c(np.sqrt(v_orig)) for c in fd_curves])
    grids = {"12": default_v_nodes(model, C.EXP3_V0, C.EXP3_NODES_ORIG), "18": refined_nodes(model)}
    rows = []
    for nn, vn in grids.items():
        coarse = np.array([c(np.sqrt(vn)) for c in fd_curves])
        for name, p in (("sqrt", 0.5), ("quarter", 0.25)):
            rec = CubicSpline(vn**p, coarse, axis=1)(v_orig**p)
            d = np.abs(rec - truth)
            rows.append(dict(nodes=int(nn), spline_var=name, mean_abs_dx=float(np.nanmean(d)), max_abs_dx=float(np.nanmax(d)),
                             n_dates=len(dates), n_orig_nodes=len(v_orig), n_nan=int(np.isnan(d).sum()),
                             paper=C.EXP3_PAPER_INTERP[f"{nn}_{name}"]))
    base = rows[0]["mean_abs_dx"]
    for r in rows:
        r["ratio_vs_12_sqrt"] = base / r["mean_abs_dx"]
    return rows


def short_lag_state(model: HestonModel, out: dict, t: float, u: float, v: float) -> dict:
    """Fourier / direct quadrature and conditional MC of Q(x_u < x*(u, v_u) | v_t = v, x_t = x*(t, v))."""
    K = C.EXP3_K
    r = {}
    tic = time.perf_counter()
    r["fourier"] = exercise_probability_short_lag(model, K, out, t, v, u, "fourier", omega_N=C.EXP3_SHORT_OMEGA_N)
    r["direct"] = exercise_probability_short_lag(model, K, out, t, v, u, "direct")
    r["seconds_quadrature"] = time.perf_counter() - tic
    sv = np.linspace(0.0, np.sqrt(C.EXP3_SHORT_VMAX), C.EXP3_SHORT_GRID)
    cs = CubicSpline(sv, np.log(out["spline"](u, sv**2) / K))
    x_start = float(np.log(out["spline"](t, v) / K))
    tic = time.perf_counter()
    r["mc"], r["mc_se"] = exercise_probability_mc(
        C.EXP3_KAPPA, C.EXP3_THETA, C.EXP3_XI, model.rhos[0], C.EXP3_RD - C.EXP3_RF, u - t, v, x_start,
        lambda vv: cs(np.sqrt(np.minimum(vv, C.EXP3_SHORT_VMAX))), C.EXP3_MC_PATHS, C.EXP3_MC_STEPS, C.EXP3_MC_SEED,
        C.EXP3_MC_CHUNK)
    r["seconds_mc"] = time.perf_counter() - tic
    r["x_start"] = x_start
    r["x_level_u_at_v"] = float(cs(np.sqrt(v)))
    return r


def short_lag(model: HestonModel, outs: dict) -> dict:
    """(d) Exercise probability over a short lag from the boundary state at v=0, for each DSINC surface.

    'paper_dates' uses t=0.005, u=0.01 as specified; 'near_maturity_dates' (t=T-0.01, u=T-0.005) is a diagnostic
    with the same lag in which the exercise boundary rises in time.
    """
    T = C.EXP3_T
    scen = {"paper_dates": (C.EXP3_SHORT_T, C.EXP3_SHORT_U), "near_maturity_dates": (T - 2 * (C.EXP3_SHORT_U - C.EXP3_SHORT_T),
                                                                                     T - (C.EXP3_SHORT_U - C.EXP3_SHORT_T))}
    res = {"paper": C.EXP3_PAPER_SHORT, "v": C.EXP3_SHORT_V, "n_paths": C.EXP3_MC_PATHS, "n_steps": C.EXP3_MC_STEPS}
    for sname, (t, u) in scen.items():
        for name, out in outs.items():
            res[f"{sname}/{name}"] = dict(t=t, u=u, **short_lag_state(model, out, t, u, C.EXP3_SHORT_V))
            log(f"short lag [{sname}/{name}]: {res[f'{sname}/{name}']}")
    return res


def main_short_only() -> None:
    """Re-run only (d) on freshly computed DSINC surfaces at rho=0.9 (about 2 minutes)."""
    model = make_model(C.EXP3_RHO_HIGH)
    S0, K, v0 = C.EXP3_S0, C.EXP3_K, C.EXP3_V0
    base = dsinc_price(model, S0, K, v0, "put", return_surface=True)
    nodes18 = refined_nodes(model)
    allr = dsinc_price(model, S0, K, v0, "put", return_surface=True, v_nodes=nodes18, Mv=len(nodes18),
                       spline_var="quarter", cond_var_mean=True)
    res = short_lag(model, {"standard": base, "refined_all_three": allr})
    with open(RESULTS / "exp3_short_lag.json", "w") as f:
        json.dump(res, f, indent=2)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    if "--only-short" in sys.argv:
        return main_short_only()
    rows, fd_surface, ds_high = [], None, None
    for rho in C.EXP3_RHOS:
        row, fs, ds = table2_row(rho)
        rows.append(row)
        if fs is not None:
            fd_surface, ds_high = fs, ds
        log(f"rho={rho}: fd={row['fd']:.5f} iecos={row['iecos']:.5f} dsinc={row['dsinc']} "
            f"({row['seconds_fd']:.0f}/{row['seconds_iecos']:.0f}/{row['seconds_dsinc']} s)")
    write_csv("exp3_table2.csv", rows)
    plot_table2(rows)
    summary = dict(spots=exercise_spots(fd_surface), low_variance_probability=low_variance_probability())
    with open(RESULTS / "exp3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log(f"summary {summary}")

    model = make_model(C.EXP3_RHO_HIGH)
    fd_eep = next(r["fd"] for r in rows if r["rho"] == C.EXP3_RHO_HIGH)
    ref_rows, surfaces = refinements(model, ds_high, fd_eep)
    ref_rows.append(dict(variant="fd_reference", eep=fd_eep, fd_eep=fd_eep, rel_err=0.0, abs_rel_err=0.0,
                         seconds=next(r["seconds_fd"] for r in rows if r["rho"] == C.EXP3_RHO_HIGH),
                         paper_rel_err=None, **{k: None for k in ("iterations", "residual")}))
    write_csv("exp3_refinements.csv", ref_rows)
    write_csv("exp3_interp_error.csv", interpolation_error(model, fd_surface))
    log("interp error written")
    res = short_lag(model, {"standard": surfaces["baseline"], "refined_all_three": surfaces["all_three"]})
    with open(RESULTS / "exp3_short_lag.json", "w") as f:
        json.dump(res, f, indent=2)
    log("done")


if __name__ == "__main__":
    main()
