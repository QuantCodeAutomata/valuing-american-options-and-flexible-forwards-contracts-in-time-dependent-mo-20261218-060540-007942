"""Tests of the finite-difference reference solver (paper Appendix J). Coarse grids keep the suite fast."""
from __future__ import annotations

import numpy as np
import pytest

from src.fd import _sinh_grid, fd_reference, fd_solve, richardson
from src.model import constant_model, dual_model, homogeneous_bench_model, table1_model

G1 = (100, 50, 120)


def test_sinh_grid_nodes() -> None:
    S = 100.0 + _sinh_grid(-100.0, 400.0, 20.0, 60, 0.0)
    assert S[0] == 0.0 and S[-1] == 500.0 and np.any(S == 100.0) and np.all(np.diff(S) > 0)
    v = _sinh_grid(0.0, 3.0, 0.3, 40, 0.5)
    assert v[0] == 0.0 and v[-1] == 3.0 and np.any(v == 0.5) and np.all(np.diff(v) > 0)
    assert np.allclose(_sinh_grid(0.0, 3.0, 0.3, 40, 0.0)[0], 0.0)


def test_richardson_clamp() -> None:
    ref, p, used = richardson([1.0, 1.5, 1.75])
    assert p == pytest.approx(1.0) and used == pytest.approx(1.0) and ref == pytest.approx(2.0)
    ref, p, used = richardson([1.0, 1.5, 1.51])
    assert used == 2.0 and ref == pytest.approx(1.51 + 0.01 / 3.0)
    assert richardson([1.0, 0.5, 0.75])[2] == 2.0


def test_homogeneous_put_matches_paper() -> None:
    r = fd_solve(homogeneous_bench_model(), 100.0, 100.0, 0.5, "put", G1)
    assert r["price"] == pytest.approx(13.68507, abs=1e-4)
    assert r["american_fd"] < r["price"] and r["european_fd"] < r["european_exact"]
    assert r["european_exact"] == pytest.approx(13.66332, abs=1e-5)
    assert fd_solve(homogeneous_bench_model(), 100.0, 100.0, 0.5, "put", G1, control_variate=False)["price"] \
        == pytest.approx(r["american_fd"])


def test_time_dependent_put_matches_paper() -> None:
    r = fd_solve(table1_model(), 100.0, 100.0, 0.5, "put", G1)
    assert r["price"] == pytest.approx(13.60027, abs=1e-4)


def test_haentjens_in_t_hout_case() -> None:
    m = constant_model(5.0, 0.16, 0.9, 0.1, 0.1, 0.0, 0.25)
    for S0, ref in [(8.0, 2.07837), (10.0, 0.79598), (12.0, 0.24281)]:
        assert fd_solve(m, S0, 10.0, 0.25, "put", G1)["price"] == pytest.approx(ref, abs=2e-4)
    assert fd_solve(m, 9.0, 10.0, 0.0625, "put", G1)["price"] == pytest.approx(1.107626, abs=2e-4)


def test_low_feller_case() -> None:
    m = constant_model(1.15, 0.0348, 0.39, -0.64, 0.04, 0.0, 0.25)
    assert fd_solve(m, 100.0, 100.0, 0.0348, "put", G1)["price"] == pytest.approx(3.209088, abs=2e-3)


def test_american_dominates_and_monotone_in_spot() -> None:
    m = homogeneous_bench_model()
    prices, K = [], 100.0
    for S0 in (80.0, 90.0, 100.0, 110.0, 120.0):
        r = fd_solve(m, S0, K, 0.5, "put", (60, 30, 60))
        assert r["american_fd"] >= max(K - S0, 0.0) - 1e-9
        assert r["american_fd"] >= r["european_fd"] - 1e-9
        prices.append(r["price"])
    assert np.all(np.diff(prices) < 0)


def test_duality_put_call() -> None:
    diffs = []
    for g in (G1, (200, 100, 240)):
        M = homogeneous_bench_model(rho=-0.4)
        p = fd_solve(M, 100.0, 100.0, 0.5, "put", g)["price"]
        c = fd_solve(dual_model(M), 100.0, 100.0, 0.5, "call", g)["price"]
        diffs.append(p - c)
    assert -8e-5 < diffs[0] < -2e-5
    assert 2.5 < diffs[0] / diffs[1] < 5.0


def test_flexible_forward() -> None:
    m = constant_model(0.5, 0.6, 0.8, -0.4, 0.03, 0.025, 0.25)
    r = fd_solve(m, 80.0, 80.0, 0.05, "ff", G1, T1=1.0 / 12.0)
    assert r["european_exact"] == pytest.approx(-0.0993149, abs=1e-6)
    assert r["price"] == pytest.approx(-0.03315, abs=2e-4)
    lower = max(80.0 * m.Dd(0.0, u) - 80.0 * m.Df(0.0, u) for u in np.linspace(1.0 / 12.0, 0.25, 50))
    assert r["price"] >= lower - 1e-4 and r["price"] > r["european_exact"]


def test_surface_shape_and_ordering() -> None:
    m = homogeneous_bench_model()
    r = fd_solve(m, 100.0, 100.0, 0.5, "put", (60, 30, 40), return_surface=True)
    s = r["surface"]
    assert s["S_star"].shape == (len(s["t"]), len(s["v"])) and np.all(np.diff(s["t"]) > 0)
    assert np.nanmax(s["S_star"]) <= 100.0 + 1e-9
    assert np.all(s["S_star"][0, 1:] <= s["S_star"][-1, 1:] + 1e-9)
    c = fd_solve(dual_model(m), 100.0, 100.0, 0.5, "call", (60, 30, 40), return_surface=True)["surface"]
    assert np.nanmin(c["S_star"]) >= 100.0 - 1e-9
    f = fd_solve(m, 80.0, 80.0, 0.05, "ff", (60, 30, 40), T1=0.1, return_surface=True)["surface"]
    assert np.all(np.isnan(f["S_star"][f["t"] < 0.1 - 1e-9])) and not np.all(np.isnan(f["S_star"][-1]))


def test_reference_structure_and_value() -> None:
    r = fd_reference(homogeneous_bench_model(), 100.0, 100.0, 0.5, "put", grid1=(50, 25, 60))
    assert len(r["prices"]) == len(r["prices_no_cv"]) == len(r["seconds"]) == 3
    assert r["reference"] == pytest.approx(13.68545, abs=5e-4)
    assert 1.0 <= r["extrapolation_order_used"] <= 3.0
