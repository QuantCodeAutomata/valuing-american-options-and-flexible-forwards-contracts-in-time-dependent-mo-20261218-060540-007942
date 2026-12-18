"""Fast checks of the flexible-forward experiment (Section 9.3) on coarse settings."""
from __future__ import annotations

import numpy as np
import pytest

from exp.exp10_flexible_forward import build_regimes, csv_row, ff_bound, forward_leg, run_regime
from src import config as C

REGIMES = build_regimes()


def _bound(name: str) -> tuple[float, float]:
    return ff_bound(REGIMES[name]["model"], C.FF_S0, C.FF_K, C.FF_T1)


def test_bound_attained_at_T1_when_rd_exceeds_rf() -> None:
    b, u = _bound("i_const")
    assert u == pytest.approx(C.FF_T1) and b == pytest.approx(-0.0333, abs=5e-5)


def test_bound_attained_at_T_when_rf_exceeds_rd_and_equals_european() -> None:
    m = REGIMES["iii_switched"]["model"]
    b, u = _bound("iii_switched")
    assert u == pytest.approx(m.T)
    assert b == pytest.approx(forward_leg(m, C.FF_S0, C.FF_K, m.T)) == pytest.approx(0.0993, abs=5e-5)


def test_european_legs_match_paper_values() -> None:
    for name, key in (("i_const", "european"), ("ii_table1", "european"), ("iv_lowfeller", "european")):
        m = REGIMES[name]["model"]
        assert forward_leg(m, C.FF_S0, C.FF_K, m.T) == pytest.approx(C.FF_PAPER_ROWS[name][key], abs=1e-4)


def test_table1_bound_matches_paper() -> None:
    assert _bound("ii_table1")[0] == pytest.approx(-0.03470, abs=5e-5)


@pytest.fixture(scope="module")
def regime_i():
    return run_regime("i_const", REGIMES["i_const"], dict(C.FF_QUICK_KW), (40, 20, 40))


def test_regime_i_structure(regime_i) -> None:
    res, (t, v, S) = regime_i
    assert res["price_minus_bound"] >= -1e-6
    assert res["eep_dsinc"] > 0.0 and res["european"] < res["bound"] < res["dsinc"] + 1e-6
    assert res["decreasing_in_v"]
    assert res["level_at_T_v0"] == pytest.approx(96.0, abs=1e-6)
    assert np.all(S[:, 0] > 70.0) and S.max() < 97.0


def test_csv_row_has_paper_values(regime_i) -> None:
    row = csv_row(regime_i[0])
    assert row["paper_dsinc"] == -0.03315 and row["regime"] == "i_const"
