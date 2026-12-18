"""Fast checks of Experiment 7 (Section 9.2, Tables 4-5) on coarse settings: structure and bookkeeping."""
from __future__ import annotations

import pytest

from exp.exp7_haentjens import group_c_model, main_model, solve_case, summarize, table4_rows, table5_rows
from src import config as C
from src.european import european_price

COARSE = dict(grid1=(40, 20, 40), dsinc_kw=dict(n=2, l=3, Mv=6, ny=16, Nomega=200), iecos_kw=dict(Nt=21, Nx=32, Nv=32))


@pytest.fixture(scope="module")
def coarse_results() -> dict:
    m, K = main_model(), C.EXP7_MAIN["K"]
    deep = solve_case(m, 8.0, K, C.EXP7_V0_A, **COARSE)
    atm = solve_case(m, 10.0, K, C.EXP7_V0_B, with_iecos=True, **COARSE)
    return dict(deep=deep, atm=atm)


def test_models_match_published_parameters() -> None:
    m, c = main_model(), group_c_model()
    assert (m.kappas[0], m.a_th, m.xis[0], m.rhos[0], m.A_rd, m.A_rf, m.T) == (5.0, 0.16, 0.9, 0.1, 0.1, 0.0, 0.25)
    assert (c.kappas[0], c.a_th, c.xis[0], c.rhos[0], c.A_rd, c.A_rf) == (1.15, 0.0348, 0.39, -0.64, 0.04, 0.0)
    assert m.is_constant() and c.is_constant()


def test_published_tables_are_consistent() -> None:
    assert len(C.EXP7_PUB_A) == len(C.EXP7_PUB_B) == len(C.EXP7_PUB_MCS_IT) == len(C.EXP7_SPOTS) == 5
    assert len(C.EXP7_PUB_C) == len(C.EXP7_GROUP_C["spots"]) == 3
    for pub, fd in ((C.EXP7_PUB_A, C.EXP7_PAPER_FD_A), (C.EXP7_PUB_B, C.EXP7_PAPER_FD_B), (C.EXP7_PUB_C, C.EXP7_PAPER_FD_C)):
        assert all(abs(p - f) < 4e-3 for p, f in zip(pub, fd))


def test_solve_case_structure(coarse_results: dict) -> None:
    for r in coarse_results.values():
        assert r["fdr"] >= r["intrinsic"] - 1e-3 and r["dsinc"] >= r["european"] - 1e-9
        assert abs(r["dsinc"] - r["fdr"]) < 5e-2
        assert isinstance(r["in_exercise_region"], bool) and r["s_star_t0"] > 0.0
    assert coarse_results["atm"]["european"] == pytest.approx(european_price(main_model(), 10.0, 10.0, C.EXP7_V0_B, "put"))
    assert abs(coarse_results["atm"]["iecos"] - coarse_results["atm"]["fdr"]) < 5e-2


def test_deep_itm_spot_is_in_exercise_region(coarse_results: dict) -> None:
    r = coarse_results["deep"]
    assert r["in_exercise_region"] and r["s_star_t0"] > r["S0"]
    assert abs(r["dsinc"] - r["intrinsic"]) < 1e-2


def test_tables_and_summary_bookkeeping(coarse_results: dict) -> None:
    deep, atm = coarse_results["deep"], coarse_results["atm"]
    t4 = table4_rows([atm] * 5)
    assert len(t4) == 5 and t4[0]["dsinc_minus_fdr"] == pytest.approx(atm["dsinc"] - atm["fdr"])
    assert t4[0]["published_minus_fdr"] == pytest.approx(C.EXP7_PUB_MCS_IT[0] - atm["fdr"])
    t5 = table5_rows({"A": [deep] * 5, "B": [atm] * 5, "C": [atm] * 3})
    assert len(t5) == 13 and [r["group"] for r in t5].count("C") == 3
    s = summarize(t4, t5, 1.0)
    assert s["table4_max_abs_dsinc_minus_fdr"] == pytest.approx(abs(atm["dsinc"] - atm["fdr"]))
    assert s["table5_published_minus_fdr_by_group"]["C"]["min"] <= s["table5_published_minus_fdr_by_group"]["C"]["max"]
    chk = s["intrinsic_check_group_A_S8"]
    assert chk["spot"] == 8.0 and chk["dsinc"] == pytest.approx(deep["dsinc"]) and chk["spot_in_exercise_region"]
