"""Fast coarse tests of the IECOS American Put (src/iecos.py)."""
from __future__ import annotations

import numpy as np
import pytest

from src.iecos import iecos_put, terminal_level, time_grid, variance_box
from src.model import constant_model, homogeneous_bench_model, table1_model

COARSE = dict(Nt=21, Nx=48, Nv=48)


def haentjens(rd: float = 0.1):
    return constant_model(kappa=5, theta=0.16, xi=0.9, rho=0.1, rd=rd, rf=0.0, T=0.25)


def test_time_grid():
    tg = time_grid(0.25, 51)
    assert tg[0] == 0.0 and tg[-1] == pytest.approx(0.25)
    assert np.all(np.diff(tg) > 0) and np.diff(tg)[0] > np.diff(tg)[-1]


def test_terminal_level():
    assert terminal_level(constant_model(0.5, 0.05, 0.8, 0.0, 0.03, 0.025, 0.25)) == 0.0
    assert terminal_level(constant_model(0.5, 0.05, 0.8, 0.0, 0.01, 0.025, 0.25)) == pytest.approx(np.log(0.4))
    assert terminal_level(constant_model(0.5, 0.05, 0.8, 0.0, 0.03, 0.0, 0.25)) == 0.0
    assert terminal_level(constant_model(0.5, 0.05, 0.8, 0.0, 0.0, 0.01, 0.25)) is None


@pytest.mark.parametrize("trunc", ["quantile", "cumulant"])
def test_variance_box_contains_mass(trunc):
    lo, hi = variance_box(haentjens(), 0.25, 0.25, trunc)
    assert 0.0 <= lo < 0.16 < hi


@pytest.mark.parametrize("trunc", ["quantile", "cumulant"])
def test_haentjens_in_the_money(trunc):
    r = iecos_put(haentjens(), 8.0, 10.0, 0.25, truncation=trunc, **COARSE)
    assert r["price"] == pytest.approx(2.07849, abs=4e-3)
    assert r["eep"] >= 0.0 and r["price"] >= r["european"]


def test_haentjens_at_the_money():
    r = iecos_put(haentjens(), 10.0, 10.0, 0.25, **COARSE)
    assert r["price"] == pytest.approx(0.79606, abs=4e-3)


def test_homogeneous_benchmark():
    r = iecos_put(homogeneous_bench_model(), 100.0, 100.0, 0.5, **COARSE)
    assert r["european"] == pytest.approx(13.66332, abs=1e-4)
    assert r["price"] == pytest.approx(13.68558, abs=3e-3)


def test_time_dependent_benchmark_with_surface():
    r = iecos_put(table1_model(), 100.0, 100.0, 0.5, Nt=11, Nx=32, Nv=32, return_surface=True)
    assert r["european"] == pytest.approx(13.57561, abs=1e-4)
    assert r["price"] == pytest.approx(13.60085, abs=6e-3)
    s = r["surface"]
    assert s["t"].shape == (11,) and s["v"].shape == (32,) and s["x_star"].shape == (11, 32)
    assert np.all(s["x_star"] <= terminal_level(table1_model()) + 1e-12)


def test_low_feller_extreme_correlations():
    for rho in (-1.0, 1.0):
        m = constant_model(0.5, 0.05, 0.8, rho, 0.03, 0.025, 0.25)
        r = iecos_put(m, 100.0, 100.0, 0.05, Nt=11, Nx=32, Nv=32)
        assert np.isfinite(r["price"]) and r["eep"] >= 0.0 and r["price"] >= r["european"]


def test_monotone_in_rd():
    res = [iecos_put(haentjens(rd), 9.0, 10.0, 0.25, Nt=11, Nx=32, Nv=32) for rd in (0.05, 0.1, 0.15)]
    assert res[0]["price"] > res[1]["price"] > res[2]["price"]
    assert res[0]["eep"] < res[1]["eep"] < res[2]["eep"]


def test_no_premium_when_rd_zero():
    m = constant_model(5, 0.16, 0.9, 0.1, 0.0, 0.02, 0.25)
    r = iecos_put(m, 10.0, 10.0, 0.25, **COARSE)
    assert r["eep"] == 0.0
