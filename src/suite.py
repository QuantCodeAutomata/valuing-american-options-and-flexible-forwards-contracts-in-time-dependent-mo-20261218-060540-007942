"""Parameter suite of Section 9.2 / Appendix J.1: 432 American Put configurations and summary statistics."""
from __future__ import annotations

import itertools

import numpy as np

from src import config as C
from src.model import constant_model, HestonModel


def build_suite() -> list[dict]:
    """All 432 configurations (K, T, r_d, r_f, v_0, rho, xi) with S_0=100, kappa=2, theta=v_0."""
    cases = []
    for K, T, rd, rf, v0, rho, xi in itertools.product(C.EXP6_K, C.EXP6_T, C.EXP6_RD, C.EXP6_RF, C.EXP6_V0,
                                                       C.EXP6_RHO, C.EXP6_XI):
        cases.append(dict(K=K, T=T, rd=rd, rf=rf, v0=v0, rho=rho, xi=xi, S0=C.EXP6_S0, kappa=C.EXP6_KAPPA,
                          theta=v0, feller=2 * C.EXP6_KAPPA * v0 / xi**2))
    return cases


def case_model(c: dict) -> HestonModel:
    return constant_model(c["kappa"], c["theta"], c["xi"], c["rho"], c["rd"], c["rf"], c["T"])


def select_cases(cases: list[dict], n: int, seed: int) -> list[dict]:
    """Seeded random subset of n cases, in suite order (all cases if n >= len(cases))."""
    if n >= len(cases):
        return cases
    idx = np.sort(np.random.default_rng(seed).choice(len(cases), size=n, replace=False))
    return [cases[i] for i in idx]


def summarize(d_iecos: np.ndarray, d_dsinc: np.ndarray) -> dict:
    """Summary statistics of absolute differences to the FD price (Section 9.2)."""
    d_iecos, d_dsinc = np.asarray(d_iecos, float), np.asarray(d_dsinc, float)
    ratio = d_iecos / np.maximum(d_dsinc, 1e-12)
    return dict(
        n_cases=int(d_iecos.size),
        median_iecos=float(np.median(d_iecos)), median_dsinc=float(np.median(d_dsinc)),
        frac_iecos_above_1e2=float(np.mean(d_iecos > 1e-2)), max_iecos=float(d_iecos.max()),
        frac_dsinc_below_1e2=float(np.mean(d_dsinc < 1e-2)), max_dsinc=float(d_dsinc.max()),
        median_ratio=float(np.median(ratio)), p90_ratio=float(np.percentile(ratio, 90)),
    )
