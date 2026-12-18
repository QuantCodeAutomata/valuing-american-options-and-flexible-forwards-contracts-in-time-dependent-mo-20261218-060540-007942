"""Fast coarse tests of the DSINC pricer (src/dsinc.py, src/dsinc_kernel.py)."""
from __future__ import annotations

import numpy as np
import pytest

from src import config as C
from src import dsinc as D
from src.dsinc import dsinc_price, exercise_probability_short_lag
from src.dsinc_kernel import CirRef, cir_moments, fourier_tilted_density, log_density_ratio, midpoint_ref
from src.model import constant_model, dual_model, homogeneous_bench_model, table1_model

COARSE = dict(n=3, l=4, Mv=6, ny=16, Nomega=200)


def haentjens(rd: float = 0.1):
    return constant_model(kappa=5, theta=0.16, xi=0.9, rho=0.1, rd=rd, rf=0.0, T=0.25)


def test_standard_settings_are_table3():
    assert (C.DSINC_N, C.DSINC_L, C.DSINC_NY, C.DSINC_MV, C.DSINC_NOMEGA) == (5, 6, 40, 12, 600)
    assert (C.ANDERSON_DEPTH, C.FP_MAXITER, C.FP_TOL, C.X_MIN) == (4, 40, 1e-6, -8.0)


def test_alpha_and_band_quadratures_integrate_exactly():
    alpha, nu = D._alpha_nodes(24)
    assert np.all((alpha > 0) & (alpha < 1)) and np.sum(nu) == pytest.approx(1.0, abs=1e-12)
    w, gw = D._band_nodes(50.0, 100)
    assert np.sum(gw) == pytest.approx(50.0, rel=1e-12) and np.all(np.diff(w) > 0)
    u, du = D._time_nodes(0.1, 0.25, 6)
    assert np.sum(du) == pytest.approx(0.15, rel=1e-8) and np.all((u > 0.1) & (u < 0.25))


def test_anderson_solves_linear_fixed_point():
    A = np.array([[0.5, 0.2], [0.1, 0.4]])
    b = np.array([-1.0, -2.0])
    x, its, res = D._anderson(lambda z: A @ z + b, np.zeros(2), -8.0, 0.0, 4, 1e-10, 40)
    assert res < 1e-10 and its < 40
    assert np.allclose(x, np.linalg.solve(np.eye(2) - A, b), atol=1e-9)


def test_terminal_levels():
    m = homogeneous_bench_model()
    assert D._contract(m, "put", 0.0).x_end == 0.0
    c = D._contract(m, "ff", 1.0 / 12.0)
    assert c.x_end == pytest.approx(np.log(0.03 / 0.025)) and c.t0 == pytest.approx(1.0 / 12.0)
    assert D._contract(constant_model(0.5, 0.05, 0.8, 0.0, 0.01, 0.025, 0.25), "put", 0.0).x_end == pytest.approx(np.log(0.4))
    with pytest.raises(NotImplementedError):
        D._contract(constant_model(0.5, 0.05, 0.8, 0.0, 0.03, 0.0, 0.25), "ff", 0.1)


def test_no_premium_when_domestic_rate_not_positive():
    m = constant_model(0.5, 0.05, 0.8, 0.0, 0.0, 0.025, 0.25)
    r = dsinc_price(m, 100.0, 100.0, 0.05, "put", **COARSE)
    assert r["eep"] == 0.0 and r["price"] == r["european"]


def test_tilted_cir_density_ratio_at_zero_tilt_is_one():
    ref = CirRef(kappa=0.5, a=0.3, xi=0.8, s=0.1)
    y = np.array([0.1, 0.5, 1.2])
    out = log_density_ratio(ref, 0.5, y[None, :], np.array([[1e-14 + 0j]]))
    assert np.allclose(out, 0.0, atol=1e-6)


def test_fourier_tilted_density_matches_chi_square_law():
    m = constant_model(2.0, 0.09, 0.3, 0.0, 0.03, 0.025, 0.25)
    ref = midpoint_ref(m, 0.0, 0.1)
    y = np.linspace(0.05, 0.14, 7)
    dens = fourier_tilted_density(m, 0.0, 0.1, 0.09, ref, y, np.array([1e-9 + 0j]))
    assert np.allclose(dens[0].real, ref.law(0.09).pdf(y), rtol=2e-3)
    mean, sd = cir_moments(ref, 0.09)
    assert mean == pytest.approx(ref.law(0.09).mean()) and sd == pytest.approx(ref.law(0.09).std())


def test_put_homogeneous_benchmark_coarse():
    r = dsinc_price(homogeneous_bench_model(), 100.0, 100.0, 0.5, "put", **COARSE)
    assert r["european"] == pytest.approx(13.66332, abs=2e-5)
    assert r["price"] == pytest.approx(13.68545, abs=1e-3)
    assert 0.0 < r["eep"] < 0.05 and r["residual"] < 1e-5 and r["iterations"] < 40


def test_haentjens_in_the_money_coarse():
    r = dsinc_price(haentjens(), 8.0, 10.0, 0.25, "put", **COARSE)
    assert r["price"] == pytest.approx(2.07837, abs=5e-3)
    assert r["price"] >= r["european"]


def test_surface_output_structure():
    m = homogeneous_bench_model()
    r = dsinc_price(m, 100.0, 100.0, 0.5, "put", return_surface=True, **COARSE)
    s = r["surface"]
    assert s["t"].shape == (COARSE["n"] + 1,) and np.all(np.diff(s["t"]) > 0) and s["t"][-1] == pytest.approx(m.T)
    assert s["x_star"].shape == (COARSE["n"] + 1, COARSE["Mv"]) and np.all(np.diff(s["v"]) > 0)
    assert np.allclose(s["x_star"][-1], 0.0) and np.all(s["x_star"] <= 1e-12)
    assert np.allclose(s["S_star"], 100.0 * np.exp(s["x_star"]))
    assert np.all(np.diff(s["x_star"], axis=0) >= -1e-9)
    assert r["spline"](0.0, 0.5) == pytest.approx(np.interp(0.5, s["v"], s["S_star"][0]), rel=0.05)
    assert r["spline"](m.T, 0.5) == pytest.approx(100.0, rel=1e-6)


def test_call_is_put_of_dual_model():
    m = homogeneous_bench_model()
    put = dsinc_price(m, 100.0, 100.0, 0.5, "put", **COARSE)
    call = dsinc_price(dual_model(m), 100.0, 100.0, 0.5, "call", **COARSE)
    assert call["price"] == pytest.approx(put["price"], abs=1e-5)


def test_american_call_against_fd():
    from src.fd import fd_solve
    m = homogeneous_bench_model()
    r = dsinc_price(m, 100.0, 95.0, 0.3, "call", **COARSE)
    ref = fd_solve(m, 100.0, 95.0, 0.3, "call", (100, 50, 120))["price"]
    assert r["price"] >= r["european"]
    assert r["price"] == pytest.approx(ref, abs=2e-3)


def test_flexible_forward_homogeneous_coarse():
    r = dsinc_price(homogeneous_bench_model(), 80.0, 80.0, 0.05, "ff", T1=1.0 / 12.0, **COARSE)
    assert r["european"] == pytest.approx(-0.09931, abs=1e-4)
    assert r["price"] == pytest.approx(-0.03315, abs=1e-3)


def test_flexible_forward_switched_rates_coarse():
    m = constant_model(0.5, 0.6, 0.8, -0.4, 0.025, 0.03, 0.25)
    r = dsinc_price(m, 80.0, 80.0, 0.05, "ff", T1=1.0 / 12.0, return_surface=True, **COARSE)
    assert r["european"] == pytest.approx(0.09931, abs=1e-4) and r["price"] == pytest.approx(0.10074, abs=1e-3)
    assert r["surface"]["S_star"][-1][0] == pytest.approx(80.0 * 0.025 / 0.03, rel=1e-9)


def test_near_black_scholes_coarse():
    m = constant_model(200.0, 0.05, 0.001, 0.0, 0.03, 0.025, 0.25)
    r = dsinc_price(m, 100.0, 100.0, 0.05, "put", n=4, l=6, Mv=5, ny=24, Nomega=200, near_bs=True)
    assert r["european"] == pytest.approx(4.36565, abs=1e-5)
    assert r["price"] == pytest.approx(4.377639, abs=1e-2)


def test_low_feller_refinement_options_run():
    m = constant_model(0.5, 0.05, 0.8, 0.9, 0.03, 0.025, 0.25)
    vn = np.concatenate([[0.0], np.geomspace(1e-5, 0.02, 3), np.linspace(0.05, 1.0, 3)])
    r = dsinc_price(m, 100.0, 100.0, 0.05, "put", v_nodes=vn, spline_var="quarter", cond_var_mean=True,
                    return_surface=True, n=3, l=4, ny=16, Nomega=200)
    assert np.all(np.isfinite(r["surface"]["x_star"])) and r["eep"] > 0.0
    assert np.allclose(r["surface"]["v"], vn)


def test_exercise_probability_short_lag():
    m = constant_model(0.5, 0.05, 0.8, 0.9, 0.03, 0.025, 0.25)
    r = dsinc_price(m, 100.0, 100.0, 0.05, "put", return_surface=True, **COARSE)
    qf = exercise_probability_short_lag(m, 100.0, r, 0.005, 0.0, 0.01, "fourier", omega_N=400.0)
    qd = exercise_probability_short_lag(m, 100.0, r, 0.005, 0.0, 0.01, "direct")
    assert 0.0 < qf < qd < 1.0
    with pytest.raises(ValueError):
        exercise_probability_short_lag(m, 100.0, r, 0.005, 0.0, 0.01, "bogus")
