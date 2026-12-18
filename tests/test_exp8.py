"""Fast checks of the chord-departure measures of Experiment 8 (Section 9.3, Eq. 53) on coarse settings."""
from __future__ import annotations

import numpy as np
import pytest

from exp.exp8_nonlinearity import run_cases, v_interval
from src import config as C
from src.surface_metrics import chord_departure

COARSE = dict(n=3, l=4, Mv=6, ny=16, Nomega=200)


def test_chord_departure_of_straight_line_is_zero() -> None:
    v = np.linspace(0.0, 2.5, 301)
    assert chord_departure(v, 90.0 - 20.0 * v) == pytest.approx(0.0, abs=1e-14)
    assert chord_departure(v, np.full_like(v, 7.0)) == 0.0


def test_chord_departure_of_convex_curve_positive_and_in_unit_interval() -> None:
    v = np.linspace(0.0, 2.5, 301)
    n = chord_departure(v, 100.0 * np.exp(-2.0 * v))
    assert 0.0 < n < 1.0
    assert chord_departure(v, np.sqrt(v)) > chord_departure(v, v**0.9)


def test_interval_matches_config() -> None:
    v = v_interval(101)
    assert v[0] == C.EXP8_VMIN and v[-1] == C.EXP8_VMAX


@pytest.fixture(scope="module")
def coarse_run():
    return run_cases(COARSE, (40, 20, 40), nv=301)


def test_measures_in_range_and_v0_independent(coarse_run) -> None:
    rows, summary, _ = coarse_run
    for r in rows:
        assert 0.0 < r["N_x"] < 1.0 and 0.0 < r["N_S"] < 1.0
    a = [r["N_S"] for r in rows if r["case"] == "v0=0.5_rho=-0.4"]
    b = [r["N_S"] for r in rows if r["case"] == "v0=0.05_rho=-0.4"]
    assert a == pytest.approx(b, abs=1e-10)
    assert summary["cases"]["v0=0.5_rho=-0.4"]["american"] > summary["cases"]["v0=0.5_rho=-0.4"]["european"]


def test_higher_correlation_is_more_nonlinear(coarse_run) -> None:
    rows, _, _ = coarse_run
    low = [r["N_S"] for r in rows if r["case"] == "v0=0.5_rho=-0.4"]
    high = [r["N_S"] for r in rows if r["case"] == "v0=0.5_rho=0.8"]
    assert all(h > l for h, l in zip(high, low))
    assert low[0] > low[-1]
