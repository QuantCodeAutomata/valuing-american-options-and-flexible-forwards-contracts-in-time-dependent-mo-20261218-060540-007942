"""Experiment 9 (Section 9.3, Figure 6): difference of the exercise surfaces, time-inhomogeneous minus homogeneous.

Run from the repo root: ``python -m exp.exp9_surface_difference [--full]``. Default: coarse DSINC settings
(C.EXP9_QUICK_KW, seconds); ``--full``: standard DSINC settings (the time-dependent solve takes minutes).
Outputs in results/: exp9_difference.png (static), exp9_summary.json (scalars only; the surfaces are not stored).

Each surface is evaluated with its own DSINC 'spline' callable (Chebyshev polynomial in time between the collocation
dates, cubic spline in sqrt(v) between the variance nodes of the respective model, linear extrapolation in v above its
top node). Both models use their own default variance nodes (v0 = 0.5); the summary records whether the common grid
reaches above a model's top node, i.e. where the surface is extrapolated.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.dsinc import default_v_nodes, dsinc_price  # noqa: E402
from src.model import HestonModel, homogeneous_bench_model, table1_model  # noqa: E402
from src.surface_metrics import evaluate_surface  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def solve_surface(model: HestonModel, dsinc_kw: dict) -> dict:
    """DSINC solve of the benchmark put (S = K = 100, v0 = 0.5) with surface output."""
    return dsinc_price(model, C.S0_BENCH, C.K_BENCH, C.V0_BENCH, "put", return_surface=True, **dsinc_kw)


def difference_surface(spline_inh, spline_hom, dates: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Delta S*(t_i, v) = S*_inh - S*_hom on dates x v; shape [len(dates), len(v)]."""
    return evaluate_surface(spline_inh, dates, v) - evaluate_surface(spline_hom, dates, v)


def difference_scalars(dS: np.ndarray, dates: np.ndarray, v: np.ndarray, v_far: float = C.EXP9_V_FAR) -> dict:
    """Scalars of Figure 6: max |dS*| and its location, v = 0 range over the dates, far-field statistics."""
    i, j = np.unravel_index(np.argmax(np.abs(dS)), dS.shape)
    far = dS[:, v > v_far]
    very_far = dS[:, v >= 1.5]
    return dict(
        max_abs=float(np.abs(dS[i, j])), max_abs_date=float(dates[i]), max_abs_v=float(v[j]),
        at_v0_min=float(dS[:, 0].min()), at_v0_max=float(dS[:, 0].max()),
        mean_v_gt_far=float(far.mean()), min_v_gt_far=float(far.min()), max_v_gt_far=float(far.max()),
        min_v_ge_1p5=float(very_far.min()), max_v_ge_1p5=float(very_far.max()),
        all_positive=bool(np.all(dS > 0.0)),
        v0_is_largest_per_date=bool(np.all(np.abs(dS[:, 0]) >= np.abs(dS).max(axis=1) - 1e-12)))


def make_figure(dS: np.ndarray, dates: np.ndarray, v: np.ndarray, path: Path) -> None:
    """Static figure: filled contour of Delta S*(t, v) and projections in v and in t."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    cs = ax[0].contourf(v, dates, dS, levels=20)
    fig.colorbar(cs, ax=ax[0])
    ax[0].set(xlabel="v", ylabel="t", title=r"$\Delta S^*(t,v)$ (inhomogeneous - homogeneous)")
    for k, d in enumerate(dates):
        ax[1].plot(v, dS[k], label=f"t={d:.2f}")
    ax[1].set(xlabel="v", ylabel=r"$\Delta S^*$", title="projections at fixed t")
    ax[1].legend(fontsize=7, ncol=2)
    for vp in (0.0, 0.5, 1.0, 2.5):
        j = int(np.argmin(np.abs(v - vp)))
        ax[2].plot(dates, dS[:, j], "o-", label=f"v={v[j]:.2f}")
    ax[2].set(xlabel="t", ylabel=r"$\Delta S^*$", title="projections at fixed v")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(dsinc_kw: dict, dates: np.ndarray, v: np.ndarray) -> tuple[dict, np.ndarray]:
    """Both solves and the difference; returns (summary, dS[dates, v])."""
    hom_model, inh_model = homogeneous_bench_model(), table1_model()
    hom, inh = solve_surface(hom_model, dsinc_kw), solve_surface(inh_model, dsinc_kw)
    dS = difference_surface(inh["spline"], hom["spline"], dates, v)
    mv = dsinc_kw.get("Mv", C.DSINC_MV)
    tops = dict(hom=float(default_v_nodes(hom_model, C.V0_BENCH, mv)[-1]), inh=float(default_v_nodes(inh_model, C.V0_BENCH, mv)[-1]))
    summary = dict(
        dsinc_settings=dsinc_kw or "standard",
        homogeneous=dict(european=hom["european"], eep=hom["eep"], american=hom["price"], seconds=hom["seconds"],
                         iterations=hom["iterations"], paper=C.EXP9_PAPER_HOM),
        inhomogeneous=dict(european=inh["european"], eep=inh["eep"], american=inh["price"], seconds=inh["seconds"],
                           iterations=inh["iterations"], paper=C.EXP9_PAPER_INH),
        variance_node_tops=tops, grid_vmax=float(v[-1]),
        extrapolated_above_top_node={k: bool(v[-1] > t) for k, t in tops.items()},
        dates=[float(d) for d in dates], difference=difference_scalars(dS, dates, v),
        paper=dict(max_abs=C.EXP9_PAPER_MAX, at_v0_range=C.EXP9_PAPER_V0_RANGE, far_field=C.EXP9_PAPER_FAR))
    return summary, dS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="standard DSINC settings instead of coarse ones")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    tic = time.perf_counter()
    dates, v = np.array(C.EXP9_DATES), np.linspace(0.0, C.EXP9_VMAX, C.EXP9_NV)
    summary, dS = run({} if args.full else dict(C.EXP9_QUICK_KW), dates, v)
    summary["total_seconds"] = time.perf_counter() - tic
    with open(RESULTS / "exp9_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    make_figure(dS, dates, v, RESULTS / "exp9_difference.png")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
