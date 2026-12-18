"""Experiment 7 (Section 9.2, Tables 4-5): published Haentjens & in't Hout American Put benchmarks.

Run from the repo root: ``python -m exp.exp7_haentjens [--full]``. The default run already is the paper configuration
(Table 4: FD reference, IECOS and DSINC; Table 5: thirteen cases, FD reference and DSINC; group B coincides with the
parameters of Table 4 and reuses its runs). ``--full`` is accepted for interface uniformity and changes nothing.
Timings are single-threaded (OMP_NUM_THREADS=1 is set below).

Outputs in results/: exp7_table4.csv, exp7_table5.csv, exp7_summary.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from src import config as C
from src.dsinc import dsinc_price
from src.fd import fd_reference
from src.iecos import iecos_put
from src.model import HestonModel, constant_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main_model() -> HestonModel:
    """Constant-coefficient model of Table 4 and Table 5 groups A, B."""
    p = C.EXP7_MAIN
    return constant_model(p["kappa"], p["theta"], p["xi"], p["rho"], p["rd"], C.EXP7_RF, C.EXP7_T)


def group_c_model() -> HestonModel:
    """Constant-coefficient model of Table 5 group C."""
    p = C.EXP7_GROUP_C
    return constant_model(p["kappa"], p["theta"], p["xi"], p["rho"], p["rd"], C.EXP7_RF, C.EXP7_T)


def solve_case(model: HestonModel, S0: float, K: float, v0: float, with_iecos: bool = False,
               grid1: tuple[int, int, int] = C.FD_GRID_1, dsinc_kw: dict | None = None,
               iecos_kw: dict | None = None) -> dict:
    """FD reference, DSINC (with its exercise surface) and optionally IECOS for one American Put."""
    fd = fd_reference(model, S0, K, v0, "put", grid1=grid1)
    ds = dsinc_price(model, S0, K, v0, "put", return_surface=True, **(dsinc_kw or {}))
    out = dict(S0=S0, K=K, v0=v0, fdr=fd["reference"], fd_prices=fd["prices"], fd_seconds=float(sum(fd["seconds"])),
               dsinc=ds["price"], dsinc_seconds=ds["seconds"], european=ds["european"], intrinsic=max(K - S0, 0.0),
               s_star_t0=float(ds["spline"](0.0, v0)))
    out["in_exercise_region"] = bool(S0 <= out["s_star_t0"])
    if with_iecos:
        ie = iecos_put(model, S0, K, v0, **(iecos_kw or {}))
        out.update(iecos=ie["price"], iecos_seconds=ie["seconds"])
    print(f"S0={S0} v0={v0} K={K}: FDR={out['fdr']:.6f} DSINC={out['dsinc']:.6f} "
          f"S*(0,v0)={out['s_star_t0']:.4f} ({out['fd_seconds']:.0f}s+{out['dsinc_seconds']:.0f}s)"
          + (f" IECOS={out['iecos']:.6f}" if with_iecos else ""), flush=True)
    return out


def table4_rows(res: list[dict]) -> list[dict]:
    rows = []
    for r, mcs, pfdr, piecos in zip(res, C.EXP7_PUB_MCS_IT, C.EXP7_PAPER_FDR_T4, C.EXP7_PAPER_IECOS_T4):
        rows.append(dict(S0=r["S0"], K=r["K"], v0=r["v0"], fdr=r["fdr"], iecos=r["iecos"], dsinc=r["dsinc"],
                         dsinc_minus_fdr=r["dsinc"] - r["fdr"], iecos_minus_fdr=r["iecos"] - r["fdr"],
                         mcs_it_published=mcs, published_minus_fdr=mcs - r["fdr"], paper_fdr=pfdr, paper_iecos=piecos,
                         fdr_minus_paper_fdr=r["fdr"] - pfdr, iecos_minus_paper_iecos=r["iecos"] - piecos,
                         fdr_seconds=r["fd_seconds"], iecos_seconds=r["iecos_seconds"], dsinc_seconds=r["dsinc_seconds"]))
    return rows


def table5_rows(groups: dict[str, list[dict]]) -> list[dict]:
    pub = {"A": C.EXP7_PUB_A, "B": C.EXP7_PUB_B, "C": C.EXP7_PUB_C}
    paper = {"A": C.EXP7_PAPER_FD_A, "B": C.EXP7_PAPER_FD_B, "C": C.EXP7_PAPER_FD_C}
    rows = []
    for g, res in groups.items():
        for r, p, pf in zip(res, pub[g], paper[g]):
            rows.append(dict(group=g, S0=r["S0"], K=r["K"], v0=r["v0"], fdr=r["fdr"], dsinc=r["dsinc"],
                             dsinc_minus_fdr=r["dsinc"] - r["fdr"], published=p, published_minus_fdr=p - r["fdr"],
                             paper_fd=pf, fdr_minus_paper_fd=r["fdr"] - pf, european=r["european"],
                             intrinsic=r["intrinsic"], dsinc_minus_intrinsic=r["dsinc"] - r["intrinsic"],
                             s_star_t0=r["s_star_t0"], spot_in_exercise_region=r["in_exercise_region"],
                             fdr_seconds=r["fd_seconds"], dsinc_seconds=r["dsinc_seconds"]))
    return rows


def summarize(t4: list[dict], t5: list[dict], wall: float) -> dict:
    """Maximum DSINC-FDR deviations, spreads of published-above-FDR per group and the exact-intrinsic check."""
    spreads = {}
    for g in sorted({r["group"] for r in t5}):
        d = [r["published_minus_fdr"] for r in t5 if r["group"] == g]
        spreads[g] = dict(min=min(d), max=max(d), all=d)
    a8 = next((r for r in t5 if r["group"] == "A" and r["S0"] == C.EXP7_SPOTS[0]), None)
    out = {
        "wall_seconds": wall,
        "table4_max_abs_dsinc_minus_fdr": max(abs(r["dsinc_minus_fdr"]) for r in t4),
        "table4_max_abs_iecos_minus_fdr": max(abs(r["iecos_minus_fdr"]) for r in t4),
        "table4_max_abs_fdr_minus_paper_fdr": max(abs(r["fdr_minus_paper_fdr"]) for r in t4),
        "table4_published_minus_fdr": [r["published_minus_fdr"] for r in t4],
        "table5_max_abs_dsinc_minus_fdr": max(abs(r["dsinc_minus_fdr"]) for r in t5),
        "table5_max_abs_fdr_minus_paper_fd": max(abs(r["fdr_minus_paper_fd"]) for r in t5),
        "table5_published_minus_fdr_by_group": spreads,
        "paper_claims": dict(table4_max_dsinc_minus_fdr=C.EXP7_PAPER_MAXDIFF_T4, table5_max_dsinc_minus_fdr=C.EXP7_PAPER_MAXDIFF_T5,
                             group_C_published_above_fdr=list(C.EXP7_PAPER_PUB_ABOVE_C)),
        "table5_max_dsinc_minus_fdr_case": max(t5, key=lambda r: abs(r["dsinc_minus_fdr"]))["group"] + "_S"
        + str(max(t5, key=lambda r: abs(r["dsinc_minus_fdr"]))["S0"]),
        "table4_dsinc_minus_fdr": [r["dsinc_minus_fdr"] for r in t4],
        "table5_dsinc_minus_fdr": [r["dsinc_minus_fdr"] for r in t5],
    }
    if a8 is not None:
        out["intrinsic_check_group_A_S8"] = dict(
            dsinc=a8["dsinc"], intrinsic=a8["intrinsic"], dsinc_minus_intrinsic=a8["dsinc_minus_intrinsic"],
            fdr=a8["fdr"], s_star_t0_at_v0=a8["s_star_t0"], spot=a8["S0"], spot_in_exercise_region=a8["spot_in_exercise_region"],
            paper_claim="DSINC returns exactly the intrinsic value 2")
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run() -> tuple[list[dict], list[dict], dict]:
    t0 = time.perf_counter()
    m, K = main_model(), C.EXP7_MAIN["K"]
    RESULTS.mkdir(exist_ok=True)
    print("== Table 4 / group B ==", flush=True)
    res_b = [solve_case(m, S, K, C.EXP7_V0_B, with_iecos=True) for S in C.EXP7_SPOTS]
    t4 = table4_rows(res_b)
    write_csv(RESULTS / "exp7_table4.csv", t4)
    print("== group A ==", flush=True)
    res_a = [solve_case(m, S, K, C.EXP7_V0_A) for S in C.EXP7_SPOTS]
    print("== group C ==", flush=True)
    gc = C.EXP7_GROUP_C
    res_c = [solve_case(group_c_model(), S, gc["K"], gc["v0"]) for S in gc["spots"]]
    t5 = table5_rows({"A": res_a, "B": res_b, "C": res_c})
    write_csv(RESULTS / "exp7_table5.csv", t5)
    summary = summarize(t4, t5, time.perf_counter() - t0)
    (RESULTS / "exp7_summary.json").write_text(json.dumps(summary, indent=2))
    return t4, t5, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="accepted for uniformity; the default run is the paper configuration")
    ap.parse_args()
    t4, t5, s = run()
    print(f"Table 4 max|DSINC-FDR| = {s['table4_max_abs_dsinc_minus_fdr']:.2e} (paper {C.EXP7_PAPER_MAXDIFF_T4:.1e}); "
          f"max|IECOS-FDR| = {s['table4_max_abs_iecos_minus_fdr']:.2e}")
    print(f"Table 5 max|DSINC-FDR| = {s['table5_max_abs_dsinc_minus_fdr']:.2e} (paper {C.EXP7_PAPER_MAXDIFF_T5:.1e})")
    print("published - FDR per group:", {g: (v["min"], v["max"]) for g, v in s["table5_published_minus_fdr_by_group"].items()})
    print("intrinsic check:", s.get("intrinsic_check_group_A_S8"))
    print(f"wall time {s['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
