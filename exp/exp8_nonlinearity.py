"""Experiment 8 (Section 9.3, Eq. 53, Figures 4-5): departure of the exercise surface from a chord in v.

Run from the repo root: ``python -m exp.exp8_nonlinearity [--full]``. Default: DSINC standard settings for the three
cases plus an FD cross-check on grid (100, 50, 120); ``--full`` uses the FD grid of C.EXP8_FD_GRID.
Outputs in results/: exp8_nonlinearity.csv, exp8_summary.json, exp8_surface.png (static; the surfaces themselves are
not stored).

Cases: rho = -0.4 at v0 = 0.5 (Figures 5a, 5b) and v0 = 0.05 (Figure 5a), rho = 0.8 at v0 = 0.5 (Figure 5b); all use the
variance nodes of the v0 = 0.5 case, so v0 only enters through the final premium.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.dsinc import default_v_nodes, dsinc_price  # noqa: E402
from src.fd import fd_solve  # noqa: E402
from src.model import HestonModel, homogeneous_bench_model  # noqa: E402
from src.surface_metrics import chord_departure, evaluate_surface, interp_surface_rows  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def v_interval(nv: int = C.EXP8_NV) -> np.ndarray:
    """Uniform grid of the interval I = [EXP8_VMIN, EXP8_VMAX] of Eq. (53)."""
    return np.linspace(C.EXP8_VMIN, C.EXP8_VMAX, nv)


def nonlinearity_measures(S_rows: np.ndarray, K: float, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """N_x and N_S at each row of S_rows [dates, len(v)] (x = log(S*/K))."""
    n_x = np.array([chord_departure(v, np.log(r / K)) for r in S_rows])
    n_s = np.array([chord_departure(v, r) for r in S_rows])
    return n_x, n_s


def solve_dsinc(model: HestonModel, v0: float, nodes: np.ndarray, **kw) -> dict:
    """DSINC solve of the benchmark put (S = K = 100) with surface output and fixed variance nodes."""
    return dsinc_price(model, C.S0_BENCH, C.K_BENCH, v0, "put", v_nodes=nodes, return_surface=True, **kw)


def fd_surface_measures(model: HestonModel, v0: float, grid: tuple[int, int, int], dates: np.ndarray,
                        v: np.ndarray) -> dict:
    """N_S at the dates from the FD exercise boundary (interpolated linearly in t and v) and the FD price."""
    r = fd_solve(model, C.S0_BENCH, C.K_BENCH, v0, "put", grid, return_surface=True)
    s = r["surface"]
    on_v = np.array([np.interp(v, s["v"], row) for row in s["S_star"]])
    rows = interp_surface_rows(s["t"], on_v, dates)
    return dict(n_s=np.array([chord_departure(v, row) for row in rows]), price=r["price"], seconds=r["seconds"])


def run_cases(dsinc_kw: dict, fd_grid: tuple[int, int, int], nv: int = C.EXP8_NV) -> tuple[list[dict], dict, dict]:
    """Solve the three cases; returns (csv rows, summary dict, surfaces for plotting [not stored in files])."""
    dates = np.array(C.EXP8_DATES)
    v = v_interval(nv)
    base = homogeneous_bench_model()
    nodes = default_v_nodes(base, C.V0_BENCH, dsinc_kw.get("Mv", C.DSINC_MV))
    cases = {
        "v0=0.5_rho=-0.4": (base, C.V0_BENCH, C.EXP8_PAPER_FIG5A, C.EXP8_PAPER_FIG5B_LOW),
        "v0=0.05_rho=-0.4": (base, C.EXP8_V0_ALT, C.EXP8_PAPER_FIG5A, None),
        "v0=0.5_rho=0.8": (homogeneous_bench_model(rho=C.EXP8_RHO_ALT), C.V0_BENCH, None, C.EXP8_PAPER_FIG5B_HIGH),
    }
    solved: dict[str, dict] = {}
    rows: list[dict] = []
    summary: dict = dict(variance_nodes_note="all cases use the DSINC variance nodes of (rho=-0.4, v0=0.5)",
                         variance_nodes_top=float(nodes[-1]), dsinc_settings=dsinc_kw or "standard", cases={})
    for name, (model, v0, paper_a, paper_b) in cases.items():
        out = solved[name] = solve_dsinc(model, v0, nodes, **dsinc_kw)
        S_rows = evaluate_surface(out["spline"], dates, v)
        n_x, n_s = nonlinearity_measures(S_rows, C.K_BENCH, v)
        fd = fd_surface_measures(model, v0, fd_grid, dates, v)
        for i, d in enumerate(dates):
            rows.append(dict(
                case=name, date=float(d), N_x=n_x[i], N_S=n_s[i], N_S_fd=fd["n_s"][i],
                N_S_paper_fig5a=paper_a[i] if paper_a else "", N_S_paper_fig5b=paper_b[i] if paper_b else "",
                N_x_paper=C.EXP8_PAPER_NX0 if (i == 0 and name.startswith("v0=0.5_rho=-")) else "",
                N_S_paper_t0=C.EXP8_PAPER_NS0 if (i == 0 and name.startswith("v0=0.5_rho=-")) else ""))
        dev = [float(np.max(np.abs(n_s - np.array(p)))) for p in (paper_a, paper_b) if p]
        summary["cases"][name] = dict(
            european=out["european"], eep=out["eep"], american=out["price"], seconds=out["seconds"],
            iterations=out["iterations"], residual=out["residual"], fd_price=fd["price"], fd_seconds=fd["seconds"],
            N_x0=float(n_x[0]), N_S0=float(n_s[0]), N_S_fd0=float(fd["n_s"][0]),
            max_abs_dev_N_S_vs_paper_figures=dev)
    summary["paper"] = dict(european=C.EXP8_PAPER_PRICES[0], eep=C.EXP8_PAPER_PRICES[1],
                            american=C.EXP8_PAPER_PRICES[2], N_x0=C.EXP8_PAPER_NX0, N_S0=C.EXP8_PAPER_NS0)
    return rows, summary, solved


def projection_scalars(spline, v_points=C.EXP8_FIG4_V, dates=C.EXP8_FIG4_DATES) -> dict:
    """Figure 4(b) read-outs: S* at t = 0 and at the first and last projection date for each v."""
    return {f"v={vp}": dict(t0=float(spline(0.0, vp)), first_date=float(spline(dates[0], vp)),
                            last_date=float(spline(dates[-1], vp))) for vp in v_points}


def make_figure(solved: dict, rows: list[dict], path: Path) -> None:
    """Static figure: Figure 4 projections of the rho=-0.4 surface and Figure 5 curves of N_S(t)."""
    spline = solved["v0=0.5_rho=-0.4"]["spline"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    vg = np.linspace(0.0, 2.5, 200)
    for d in C.EXP8_FIG4_DATES:
        ax[0, 0].plot(vg, evaluate_surface(spline, np.array([d]), vg)[0], label=f"t={d:.2f}")
    ax[0, 0].set(xlabel="v", ylabel="S*(t, v)", title="Fig. 4(a): projections at fixed t")
    ax[0, 0].legend(fontsize=7, ncol=2)
    tg = np.linspace(0.0, 0.25, 100)
    for vp in C.EXP8_FIG4_V:
        ax[0, 1].plot(tg, evaluate_surface(spline, tg, np.array([vp]))[:, 0], label=f"v={vp}")
    ax[0, 1].set(xlabel="t", ylabel="S*(t, v)", title="Fig. 4(b): projections at fixed v")
    ax[0, 1].legend()
    dates = np.array(C.EXP8_DATES)
    for name, style in (("v0=0.5_rho=-0.4", "o-"), ("v0=0.05_rho=-0.4", "x--")):
        ax[1, 0].plot(dates, [r["N_S"] for r in rows if r["case"] == name], style, label=f"DSINC {name}")
    ax[1, 0].plot(dates, C.EXP8_PAPER_FIG5A, "k:", label="paper")
    ax[1, 0].set(xlabel="t", ylabel="N(t)", title="Fig. 5(a)")
    ax[1, 0].legend(fontsize=8)
    for name, paper, style in (("v0=0.5_rho=-0.4", C.EXP8_PAPER_FIG5B_LOW, "o-"),
                               ("v0=0.5_rho=0.8", C.EXP8_PAPER_FIG5B_HIGH, "s-")):
        line, = ax[1, 1].plot(dates, [r["N_S"] for r in rows if r["case"] == name], style, label=f"DSINC {name}")
        ax[1, 1].plot(dates, paper, ":", color=line.get_color(), label=f"paper {name}")
    ax[1, 1].set(xlabel="t", ylabel="N(t)", title="Fig. 5(b)")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="FD cross-check on the finer grid C.EXP8_FD_GRID")
    args = parser.parse_args()
    tic = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    rows, summary, solved = run_cases({}, C.EXP8_FD_GRID if args.full else C.FD_GRID_1)
    summary["projections_rho-0.4"] = projection_scalars(solved["v0=0.5_rho=-0.4"]["spline"])
    summary["projections_rho0.8"] = projection_scalars(solved["v0=0.5_rho=0.8"]["spline"])
    summary["total_seconds"] = time.perf_counter() - tic
    with open(RESULTS / "exp8_nonlinearity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS / "exp8_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    make_figure(solved, rows, RESULTS / "exp8_surface.png")
    for r in rows:
        print(f"{r['case']:17s} t={r['date']:.2f} N_x={r['N_x']:.4f} N_S={r['N_S']:.4f} fd={r['N_S_fd']:.4f} "
              f"p5a={r['N_S_paper_fig5a']} p5b={r['N_S_paper_fig5b']}")
    print(json.dumps({k: v for k, v in summary["cases"].items()}, indent=1))


if __name__ == "__main__":
    main()
