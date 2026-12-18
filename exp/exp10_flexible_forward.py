"""Experiment 10 (Section 9.3, Figures 7-10): FX flexible forwards under four regimes.

Run from the repo root: ``python -m exp.exp10_flexible_forward [--full] [--regimes i_const,iii_switched]``.
Default: coarse DSINC settings (C.FF_QUICK_KW) and FD grid C.FF_QUICK_FD_GRID (seconds); ``--full``: standard DSINC
settings and the FD reference of Appendix J on three nested grids from C.FF_FD_GRID (regime iv: C.FF_FD_GRID_LOWFELLER).
Outputs in results/: exp10_flexible_forward.csv, exp10_summary.json (scalars per regime), exp10_surfaces.png (static;
the surfaces themselves are not stored).

Regimes: (i) homogeneous benchmark model, (ii) Table 1 model, (iii) constant model with switched rates (r_d < r_f),
(iv) Table 1 model with kappa = 0.05, xi = 2 on all pieces and v0 = 0.5 (low Feller ratio). S0 = K = 80, T1 = 1/12.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.dsinc import dsinc_price  # noqa: E402
from src.fd import fd_reference  # noqa: E402
from src.model import HestonModel, constant_model, homogeneous_bench_model, table1_model  # noqa: E402
from src.surface_metrics import evaluate_surface, is_nonincreasing  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def build_regimes() -> dict[str, dict]:
    """Regime name -> dict(model, v0) of the four FF regimes of Section 9.3."""
    lowfeller = replace(table1_model(kappa=C.FF_LOWFELLER_KAPPA), xis=(C.FF_LOWFELLER_XI,) * len(C.TABLE1_XI))
    return {
        "i_const": dict(model=homogeneous_bench_model(), v0=C.FF_V0),
        "ii_table1": dict(model=table1_model(), v0=C.FF_V0),
        "iii_switched": dict(model=constant_model(C.KAPPA_BENCH, C.A_THETA + C.B_THETA, C.XI_CONST_BENCH,
                                                  C.RHO_CONST_BENCH, C.A_RF + C.B_RF, C.A_RD + C.B_RD, C.T_BENCH),
                             v0=C.FF_V0),
        "iv_lowfeller": dict(model=lowfeller, v0=C.FF_LOWFELLER_V0),
    }


def forward_leg(model: HestonModel, S0: float, K: float, u: np.ndarray | float) -> np.ndarray | float:
    """Value K D_d(0, u) - S0 D_f(0, u) of delivering at u (European leg for u = T; Eq. 54 for u in [T1, T])."""
    return K * model.Dd(0.0, u) - S0 * model.Df(0.0, u)


def ff_bound(model: HestonModel, S0: float, K: float, T1: float, nu: int = C.FF_NU) -> tuple[float, float]:
    """Bound of Eq. (54): best deterministic delivery date, max over u in [T1, T] of the forward leg (a lower bound of
    the flexible-forward value), and the maximising date."""
    u = np.linspace(T1, model.T, nu)
    vals = forward_leg(model, S0, K, u)
    k = int(np.argmax(vals))
    return float(vals[k]), float(u[k])


def surface_statistics(spline, model: HestonModel, v_top: float, nt: int = C.FF_NT_SURFACE,
                       nv: int = C.FF_NV_SURFACE) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Range, monotonicity in v and terminal level of the surface on [T1, T] x [0, v_top]; also returns the grids."""
    t = np.linspace(C.FF_T1, model.T, nt)
    v = np.linspace(0.0, v_top, nv)
    S = evaluate_surface(spline, t, v)
    v7 = v <= C.FF_VMAX_SURFACE
    stats = dict(
        v_top=float(v_top), level_min=float(S.min()), level_max=float(S.max()),
        level_min_v_le_7=float(S[:, v7].min()), level_max_v_le_7=float(S[:, v7].max()),
        level_at_T_v0=float(spline(model.T, 0.0)), level_just_before_T_v0=float(spline(model.T - 1e-3, 0.0)),
        level_at_T1_v0=float(spline(C.FF_T1, 0.0)),
        decreasing_in_v=is_nonincreasing(S, axis=1), increasing_in_v=is_nonincreasing(-S, axis=1),
        share_of_v_steps_decreasing=float(np.mean(np.diff(S, axis=1) < 0.0)),
        terminal_level_theory=float(C.FF_K * model.rd(model.T) / model.rf(model.T)))
    return stats, t, v, S


def run_regime(name: str, spec: dict, dsinc_kw: dict, fd_grid: tuple) -> tuple[dict, tuple]:
    """DSINC, FD reference, bound and surface statistics of one regime."""
    model, v0 = spec["model"], spec["v0"]
    european = float(forward_leg(model, C.FF_S0, C.FF_K, model.T))
    bound, u_star = ff_bound(model, C.FF_S0, C.FF_K, C.FF_T1)
    out = dsinc_price(model, C.FF_S0, C.FF_K, v0, "ff", T1=C.FF_T1, return_surface=True, **dsinc_kw)
    fd = fd_reference(model, C.FF_S0, C.FF_K, v0, "ff", T1=C.FF_T1, grid1=fd_grid)
    stats, t, v, S = surface_statistics(out["spline"], model, float(out["surface"]["v"][-1]))
    eep_fdr = fd["reference"] - european
    res = dict(
        regime=name, v0=v0, european=european, european_dsinc=out["european"], bound=bound, bound_u=u_star,
        fdr=fd["reference"], dsinc=out["price"], eep_fdr=eep_fdr, eep_dsinc=out["eep"],
        eep_fdr_pips=eep_fdr / C.FF_PIP, eep_dsinc_pips=out["eep"] / C.FF_PIP,
        dsinc_minus_fdr=out["price"] - fd["reference"], eep_overstatement_pct=100.0 * (out["eep"] / eep_fdr - 1.0),
        price_minus_bound=out["price"] - bound, dsinc_seconds=out["seconds"], dsinc_iterations=out["iterations"],
        dsinc_residual=out["residual"], fd_seconds=float(sum(fd["seconds"])), fd_prices=[float(p) for p in fd["prices"]],
        fd_grid1=list(fd_grid), fd_p_obs=fd["p_obs"], fd_order_used=fd["extrapolation_order_used"], **stats)
    return res, (t, v, S)


CSV_COLUMNS = ["regime", "european", "bound", "bound_u", "fdr", "dsinc", "eep_fdr", "eep_dsinc", "eep_fdr_pips",
               "eep_dsinc_pips", "dsinc_minus_fdr", "paper_european", "paper_bound", "paper_fdr", "paper_dsinc",
               "paper_eep_fdr", "paper_eep_fdr_pips"]


def csv_row(res: dict) -> dict:
    """Row of the result table with the paper's values alongside."""
    p = C.FF_PAPER_ROWS[res["regime"]]
    row = {k: res[k] for k in CSV_COLUMNS if k in res}
    row.update({f"paper_{k}": ("" if p[k] is None else p[k]) for k in ("european", "bound", "fdr", "dsinc", "eep_fdr")})
    row["paper_eep_fdr_pips"] = "" if p["eep_fdr"] is None else p["eep_fdr"] / C.FF_PIP
    return row


def make_figure(grids: dict[str, tuple], path: Path) -> None:
    """Static figure: S*(t, v) of each regime as filled contours."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (name, (t, v, S)) in zip(axes.ravel(), grids.items()):
        cs = ax.contourf(t, v, S.T, levels=20)
        fig.colorbar(cs, ax=ax)
        ax.set(xlabel="t", ylabel="v", title=f"{name}: S*(t, v)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="standard DSINC settings and the full FD reference")
    parser.add_argument("--regimes", default=",".join(build_regimes()), help="comma-separated subset of regimes")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    regimes = build_regimes()
    results, grids = [], {}
    tic = time.perf_counter()
    for name in args.regimes.split(","):
        if args.full:
            low = name == "iv_lowfeller"
            kw, grid = {}, (C.FF_FD_GRID_LOWFELLER if low else C.FF_FD_GRID)
        else:
            kw, grid = dict(C.FF_QUICK_KW), C.FF_QUICK_FD_GRID
        res, grids[name] = run_regime(name, regimes[name], kw, grid)
        res["dsinc_settings"] = kw or "standard"
        results.append(res)
        print(f"{name}: dsinc={res['dsinc']:.6f} fdr={res['fdr']:.6f} euro={res['european']:.5f} "
              f"bound={res['bound']:.5f} (u={res['bound_u']:.4f}) levels {res['level_min']:.2f}-{res['level_max']:.2f} "
              f"dsinc {res['dsinc_seconds']:.0f}s fd {res['fd_seconds']:.0f}s", flush=True)
    with open(RESULTS / "exp10_flexible_forward.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(csv_row(r) for r in results)
    with open(RESULTS / "exp10_summary.json", "w") as fh:
        json.dump(dict(regimes=results, paper=C.FF_PAPER_ROWS, paper_terminal_level=C.FF_PAPER_TERMINAL,
                       total_seconds=time.perf_counter() - tic), fh, indent=2)
    make_figure(grids, RESULTS / "exp10_surfaces.png")


if __name__ == "__main__":
    main()
