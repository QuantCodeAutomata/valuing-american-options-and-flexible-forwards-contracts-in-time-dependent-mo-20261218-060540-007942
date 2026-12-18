"""Experiment 4 (Section 9.1, Proposition 2): American Put-Call duality checked by FD grid refinement.

Run from the repo root: ``python -m exp.exp4_duality [--full]``. By default the time-dependent cases use grids 1-2 only;
``--full`` runs all three grids everywhere. Outputs in results/: exp4_duality_table.csv, exp4_duality_summary.json.

Delta_j = P_put(M; S0, K) - C_call(M_hat; K, S0) on grid j, both with the European control variate of fd_solve.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src import config as C
from src.european import european_price
from src.fd import fd_solve
from src.model import HestonModel, dual_model, homogeneous_bench_model, table1_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def build_cases() -> dict[str, dict]:
    """Case name -> dict(model, S0, constant) for the four cases of Section 9.1."""
    return {
        "const_rho-0.4": dict(model=homogeneous_bench_model(rho=C.RHO_CONST_BENCH), S0=C.S0_BENCH, constant=True),
        "const_rho0.9": dict(model=homogeneous_bench_model(rho=C.EXP4_RHO_HIGH), S0=C.S0_BENCH, constant=True),
        "timedep_S100": dict(model=table1_model(), S0=C.S0_BENCH, constant=False),
        "timedep_S90": dict(model=table1_model(), S0=C.EXP4_S0_ALT, constant=False),
    }


def solve_side(model: HestonModel, S0: float, K: float, v0: float, side: str, grid: tuple[int, int, int]) -> dict:
    """Price of the American Put under M ('put') or of the dual American Call under M_hat ('call') on one grid."""
    if side == "put":
        r = fd_solve(model, S0, K, v0, "put", grid)
    else:
        r = fd_solve(dual_model(model), K, S0, v0, "call", grid)
    return {"price": r["price"], "seconds": r["seconds"]}


def _task(args: tuple) -> tuple:
    case, j, side, model, S0, grid = args
    return case, j, side, solve_side(model, S0, C.K_BENCH, C.V0_BENCH, side, grid)


def european_gap(model: HestonModel, S0: float, K: float, v0: float) -> tuple[float, float, float]:
    """European Put under M, European Call under M_hat (spot K, strike S0) and their absolute difference."""
    put = european_price(model, S0, K, v0, "put")
    call = european_price(dual_model(model), K, S0, v0, "call")
    return put, call, abs(put - call)


def run(full: bool) -> tuple[list[dict], dict]:
    cases = build_cases()
    jobs = []
    for case, spec in cases.items():
        n_grids = len(C.EXP4_GRIDS) if (full or spec["constant"]) else 2
        for j in range(n_grids):
            for side in ("put", "call"):
                jobs.append((case, j + 1, side, spec["model"], spec["S0"], C.EXP4_GRIDS[j]))
    jobs.sort(key=lambda a: -a[5][0])
    t0 = time.perf_counter()
    res: dict = {}
    with ProcessPoolExecutor(max_workers=C.EXP4_MAX_WORKERS) as ex:
        for case, j, side, out in ex.map(_task, jobs):
            res[(case, j, side)] = out
            print(f"{case} grid {j} {side}: {out['price']:.8f} ({out['seconds']:.1f}s)", flush=True)
    wall = time.perf_counter() - t0

    rows, summary = [], {"wall_seconds": wall, "full": full, "cases": {}}
    for case, spec in cases.items():
        model, S0 = spec["model"], spec["S0"]
        ep, ec, ediff = european_gap(model, S0, C.K_BENCH, C.V0_BENCH)
        kappa_hat = min(dual_model(model).kappas)
        js = sorted({j for (c, j, _) in res if c == case})
        delta = {j: res[(case, j, "put")]["price"] - res[(case, j, "call")]["price"] for j in js}
        paper = C.EXP4_PAPER[case]
        for j in js:
            red = abs(delta[j]) / abs(delta[j + 1]) if j + 1 in delta else None
            rows.append(dict(case=case, grid=j, grid_size=str(C.EXP4_GRIDS[j - 1]), put=res[(case, j, "put")]["price"],
                             call=res[(case, j, "call")]["price"], delta=delta[j], reduction_factor=red,
                             paper_delta=paper[j - 1], kappa_hat_min=kappa_hat, european_put=ep, european_dual_call=ec,
                             european_abs_diff=ediff,
                             seconds=res[(case, j, "put")]["seconds"] + res[(case, j, "call")]["seconds"]))
        ext = (4.0 * delta[3] - delta[2]) / 3.0 if spec["constant"] and 3 in delta else None
        if ext is not None:
            rows.append(dict(case=case, grid="ext", grid_size="Richardson (4 D3 - D2)/3", delta=ext, paper_delta=paper[3],
                             kappa_hat_min=kappa_hat, european_put=ep, european_dual_call=ec, european_abs_diff=ediff))
        summary["cases"][case] = {
            "S0": S0, "K": C.K_BENCH, "v0": C.V0_BENCH, "kappa_hat_min": kappa_hat,
            "delta": {f"Delta_{j}": delta[j] for j in js}, "delta_ext": ext, "paper_delta": list(paper),
            "reduction_factors": {f"{j}/{j + 1}": abs(delta[j]) / abs(delta[j + 1]) for j in js if j + 1 in delta},
            "european_put": ep, "european_dual_call": ec, "european_abs_diff": ediff,
        }
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="run all three grids for the time-dependent cases too")
    args = ap.parse_args()
    rows, summary = run(args.full)
    RESULTS.mkdir(exist_ok=True)
    fields = ["case", "grid", "grid_size", "put", "call", "delta", "reduction_factor", "paper_delta", "kappa_hat_min",
              "european_put", "european_dual_call", "european_abs_diff", "seconds"]
    with open(RESULTS / "exp4_duality_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "exp4_duality_summary.json").write_text(json.dumps(summary, indent=2))
    for r in rows:
        print(f"{r['case']:14s} grid {r['grid']}: delta={r['delta']:+.3e} paper={r['paper_delta']} "
              f"red={r.get('reduction_factor')} eu_diff={r['european_abs_diff']:.2e}")
    print(f"wall time {summary['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
