"""Fast checks of the American Put-Call duality experiment on coarse grids (paper Section 9.1, Proposition 2)."""
from __future__ import annotations

import pytest

from exp.exp4_duality import build_cases, european_gap, solve_side
from src import config as C
from src.model import dual_model

COARSE = (40, 20, 40)


@pytest.mark.parametrize("case", ["const_rho-0.4", "const_rho0.9", "timedep_S90"])
def test_duality_holds_approximately_on_coarse_grid(case: str) -> None:
    spec = build_cases()[case]
    put = solve_side(spec["model"], spec["S0"], C.K_BENCH, C.V0_BENCH, "put", COARSE)["price"]
    call = solve_side(spec["model"], spec["S0"], C.K_BENCH, C.V0_BENCH, "call", COARSE)["price"]
    assert abs(put - call) < 1e-3
    assert 1.0 < put < 30.0


def test_european_duality_exact_to_cos_accuracy() -> None:
    for case, spec in build_cases().items():
        put, call, diff = european_gap(spec["model"], spec["S0"], C.K_BENCH, C.V0_BENCH)
        assert diff < 1e-8 and put == pytest.approx(call, abs=1e-8), case


def test_kappa_hat_values() -> None:
    cases = build_cases()
    assert min(dual_model(cases["const_rho-0.4"]["model"]).kappas) == pytest.approx(0.82)
    assert min(dual_model(cases["const_rho0.9"]["model"]).kappas) == pytest.approx(-0.22)
    assert min(dual_model(cases["timedep_S100"]["model"]).kappas) == pytest.approx(0.8)
