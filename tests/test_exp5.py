"""Fast checks of Experiment 5 (Section 9.2, Table 3): textbook-Heston European check and coarse benchmark structure."""
from __future__ import annotations

import numpy as np
import pytest

from exp.exp5_benchmark import (METHODS, convergence_study, european_check, heston_cf_little_trap, heston_cos_put,
                                run_model, split_constant_model)
from src import config as C
from src.european import european_price
from src.model import homogeneous_bench_model, table1_model

COARSE = dict(fd_grid=(40, 20, 40), iecos_kw=dict(Nt=21, Nx=32, Nv=32),
              dsinc_kw=dict(n=2, l=3, Mv=6, ny=16, Nomega=200))


def _args(m):
    return (m.kappas[0], m.a_th, m.xis[0], m.rhos[0], m.A_rd, m.A_rf, m.T)


def test_textbook_cf_normalisation_and_martingale() -> None:
    m = homogeneous_bench_model()
    k, th, xi, rho, rd, rf, T = _args(m)
    phi0 = heston_cf_little_trap(np.array([0.0]), k, th, xi, rho, rd, rf, T, 0.0, 0.5)
    assert abs(phi0[0] - 1) < 1e-14
    phi = heston_cf_little_trap(np.array([-1j]), k, th, xi, rho, rd, rf, T, 0.0, 0.5)
    assert abs(phi[0] - np.exp((rd - rf) * T)) < 1e-12


def test_textbook_cos_converged_in_number_of_terms() -> None:
    m = homogeneous_bench_model()
    p1 = heston_cos_put(*_args(m), 100.0, 100.0, 0.5, N=1000)
    p2 = heston_cos_put(*_args(m), 100.0, 100.0, 0.5, N=3000)
    assert abs(p1 - p2) < 1e-9


def test_recursive_european_matches_textbook_heston_cos() -> None:
    chk = european_check()
    assert chk["within_tolerance"]
    assert abs(chk["diff_one_piece"]) < C.EXP5_EURO_TOL and abs(chk["diff_three_pieces"]) < C.EXP5_EURO_TOL
    assert abs(chk["textbook_cos"] - C.EXP5_EURO_PAPER["homog"]) < 1e-5
    assert abs(chk["inhomog_recursive"] - C.EXP5_EURO_PAPER["inhomog"]) < 1e-5


@pytest.mark.parametrize("K,S0,v0", [(90.0, 100.0, 0.3), (100.0, 80.0, 0.05)])
def test_recursive_split_model_other_strikes(K: float, S0: float, v0: float) -> None:
    m = split_constant_model(*_args(homogeneous_bench_model()), pieces=4)
    assert abs(european_price(m, S0, K, v0, "put") - heston_cos_put(*_args(homogeneous_bench_model()), S0, K, v0)) < 1e-7


def test_put_call_parity_of_textbook_cos_vs_recursive_call() -> None:
    m = homogeneous_bench_model()
    call = european_price(m, 100.0, 100.0, 0.5, "call")
    put = heston_cos_put(*_args(m), 100.0, 100.0, 0.5)
    assert call - put == pytest.approx(100.0 * m.Df(0, m.T) - 100.0 * m.Dd(0, m.T), abs=1e-7)


def test_run_model_structure_coarse() -> None:
    rows, info = run_model("homog", homogeneous_bench_model(), **COARSE)
    assert [r["method"] for r in rows] == list(METHODS)
    by = {r["method"]: r for r in rows}
    assert info["reference"] == pytest.approx(by["FDR"]["american"])
    for r in rows:
        assert r["american"] > info["european"] - 1e-9 and r["seconds"] > 0.0
        assert r["paper_american"] == C.EXP5_PAPER["homog"][r["method"]][0]
    for m in ("FD1", "FD2", "FD3", "IECOS", "DSINC"):
        assert abs(by[m]["error_vs_ref"]) < 5e-3
    assert by["FD3_noCV"]["error_vs_ref"] is None and by["FDR"]["error_vs_ref"] is None
    assert by["FD3_noCV"]["american"] < by["FD3"]["american"] + 1e-2


def test_convergence_study_structure_coarse() -> None:
    std = dict(n=2, Mv=6, ny=16)
    steps = {"n": (2, 3), "Mv": (6, 8), "ny": (16, 20)}
    rows = convergence_study("homog", homogeneous_bench_model(), 0.0, std=std, steps=steps)
    assert [r["parameter"] for r in rows] == ["n", "Mv", "ny"]
    for r in rows:
        assert r["change_low_to_high"] == pytest.approx(r["price_high"] - r["price_low"])
        assert abs(r["change_low_to_high"]) < 1e-2
    assert rows[0]["paper_change"] == C.EXP5_CONV_PAPER["n"]


def test_table1_european_is_time_dependent_model() -> None:
    assert not table1_model().is_constant()
