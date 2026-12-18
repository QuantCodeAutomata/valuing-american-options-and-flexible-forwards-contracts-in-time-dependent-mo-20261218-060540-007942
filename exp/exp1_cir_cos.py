"""Experiment 1 (Section 4, Figure 1): COS reconstruction of the CIR transition density, low vs high Feller ratio.

Run from the repo root: ``python -m exp.exp1_cir_cos [--full]`` (``--full`` refines the evaluation grid).
Outputs in results/: exp1_cir_cos_metrics.json, exp1_cir_cos_figure1.png, exp1_cir_cos_decay.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from src import config as C  # noqa: E402
from src.cir_cos import (cir_cf, cir_pdf, cos_coefficients, cos_reconstruct, envelope_slopes,  # noqa: E402
                         ncx2_params, truncation_cumulant, truncation_quantile)

RESULTS = Path(__file__).resolve().parent.parent / "results"
CASES = {
    "low_feller": (C.EXP1_LOW_KAPPA, C.EXP1_LOW_THETA, C.EXP1_LOW_XI, C.EXP1_LOW_V0),
    "high_feller": (C.EXP1_HIGH_KAPPA, C.EXP1_HIGH_THETA, C.EXP1_HIGH_XI, C.EXP1_HIGH_V0),
}
RULES = ("cumulant", "quantile")


def v_grid(step: float) -> np.ndarray:
    """Plot grid: a point near the origin, then step..VMAX_PLOT."""
    return np.concatenate([[C.EXP1_V_NEAR0], np.arange(step, C.EXP1_VMAX_PLOT + 0.5 * step, step)])


def truncation(rule: str, df: float, nc: float, c: float) -> tuple[float, float]:
    return truncation_cumulant(df, nc, c) if rule == "cumulant" else truncation_quantile(df, nc, c)


def analyse_case(name: str, step: float) -> tuple[dict, dict]:
    """Metrics for one parameter set and both truncation rules; also returns curves for plotting only."""
    kappa, theta, xi, v0 = CASES[name]
    df, nc, c = ncx2_params(kappa, theta, xi, C.EXP1_TAU, v0)
    cf = lambda w: cir_cf(w, df, nc, c)  # noqa: E731
    v = v_grid(step)
    exact = cir_pdf(v, df, nc, c)
    i_rep = int(np.argmin(np.abs(v - C.EXP1_V_REPORT)))
    metrics: dict = {"kappa": kappa, "theta": theta, "xi": xi, "v0": v0, "tau": C.EXP1_TAU,
                     "feller": 2.0 * kappa * theta / xi**2, "df": df, "nc": nc, "scale_c": c}
    curves: dict = {"v": v, "exact": exact}
    for rule in RULES:
        a, b = truncation(rule, df, nc, c)
        F = cos_coefficients(cf, a, b, C.EXP1_NV)
        rec = cos_reconstruct(F, a, b, v)
        err = np.abs(rec - exact)
        body = slice(1, None)
        imin = int(np.argmin(rec))
        Fbig = cos_coefficients(cf, a, b, C.EXP1_M_MAX + 1)
        sl = envelope_slopes(Fbig, *C.EXP1_FIT_RANGE)
        metrics[rule] = {
            "a_v": a, "b_v": b, "N_v": C.EXP1_NV,
            "min_reconstruction": float(rec[imin]), "argmin_v": float(v[imin]),
            "v_report": float(v[i_rep]), "reconstruction_at_v_report": float(rec[i_rep]),
            "exact_at_v_report": float(exact[i_rep]),
            "max_abs_error_incl_near0": float(err.max()), "max_abs_error_excl_near0": float(err[body].max()),
            "rel_l2_error_excl_near0": float(np.linalg.norm(rec[body] - exact[body]) / np.linalg.norm(exact[body])),
            "mass_inside_interval_exact": float(_mass(df, nc, c, a, b)),
            "decay_fit_range": list(C.EXP1_FIT_RANGE),
            "decay_loglog_slope": sl["loglog_slope"],
            "decay_blocks": [list(bl) for bl in sl["blocks"]],
            "decay_block_max": sl["block_max"].tolist(),
            "decay_block_slopes": sl["block_slopes"].tolist(),
            "decay_expected_slope_low_feller": -metrics["feller"],
        }
        curves[rule] = {"rec": rec, "F": Fbig, "a": a, "b": b, "slopes": sl}
    return metrics, curves


def _mass(df: float, nc: float, c: float, a: float, b: float) -> float:
    return float(stats.ncx2.cdf(b / c, df, nc) - stats.ncx2.cdf(max(a, 0.0) / c, df, nc))


def plot_figure1(curves: dict, metrics: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name, title in zip(axes, CASES, ("a) low Feller", "b) high Feller")):
        cu = curves[name]
        ax.plot(cu["v"], cu["exact"], "k-", lw=1.8, label="exact (ncx2)")
        ax.plot(cu["v"], cu["cumulant"]["rec"], "r--", lw=1.2, label=f"COS $N_v$={C.EXP1_NV}, cumulant rule")
        ax.plot(cu["v"], cu["quantile"]["rec"], "b:", lw=1.2, label=f"COS $N_v$={C.EXP1_NV}, quantile rule")
        if metrics[name]["feller"] < 1.0:
            lo = min(cu["cumulant"]["rec"].min(), cu["quantile"]["rec"].min())
            ax.set_ylim(1.2 * lo, 1.5 * cu["exact"][cu["v"] >= 0.01].max())
            ax.text(0.97, 0.55, "exact density diverges at v=0 (clipped)", transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_xlabel("v")
        ax.set_ylabel("density")
        ax.set_title(f"{title}, Fe={metrics[name]['feller']:.3g}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_decay(curves: dict, metrics: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, CASES):
        for rule, col in zip(RULES, ("r", "b")):
            F = np.abs(curves[name][rule]["F"])
            sl = curves[name][rule]["slopes"]
            m = np.arange(1, len(F))
            ax.loglog(m, np.maximum(F[1:], 1e-20), col, alpha=0.25, lw=0.6)
            ax.loglog(sl["centre"], sl["block_max"], col + "o-", label=f"{rule} block max, slope {sl['loglog_slope']:.3f}")
        ax.set_ylim(1e-18, 1e2)
        ax.set_xlabel("m")
        ax.set_ylabel("$|F_m|$")
        ax.set_title(f"{name}, Fe={metrics[name]['feller']:.3g}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="finer evaluation grid")
    args = ap.parse_args()
    step = C.EXP1_V_STEP / 5.0 if args.full else C.EXP1_V_STEP
    RESULTS.mkdir(exist_ok=True)
    metrics, curves = {}, {}
    for name in CASES:
        metrics[name], curves[name] = analyse_case(name, step)
    plot_figure1(curves, metrics, RESULTS / "exp1_cir_cos_figure1.png")
    plot_decay(curves, metrics, RESULTS / "exp1_cir_cos_decay.png")
    (RESULTS / "exp1_cir_cos_metrics.json").write_text(json.dumps(metrics, indent=2))
    for name, m in metrics.items():
        for rule in RULES:
            r = m[rule]
            print(f"{name} Fe={m['feller']:.4g} {rule}: [a,b]=[{r['a_v']:.4g},{r['b_v']:.4g}] min={r['min_reconstruction']:.3f}"
                  f"@{r['argmin_v']:.4g} rec(0.05)={r['reconstruction_at_v_report']:.3f} exact={r['exact_at_v_report']:.3f}"
                  f" maxerr={r['max_abs_error_excl_near0']:.3g} relL2={r['rel_l2_error_excl_near0']:.3g}"
                  f" slope={r['decay_loglog_slope']:.4f}")


if __name__ == "__main__":
    main()
