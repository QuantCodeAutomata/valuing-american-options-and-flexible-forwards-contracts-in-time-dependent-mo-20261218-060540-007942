"""Tests of the CIR COS reconstruction (paper Section 4, Figure 1)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats

from exp.exp1_cir_cos import analyse_case
from src import config as C
from src.cir_cos import (cir_cf, cir_cf_riccati, cir_cumulants, cir_pdf, cos_coefficients, cos_reconstruct,
                         envelope_slopes, ncx2_params, truncation_cumulant, truncation_quantile)

LOW = (C.EXP1_LOW_KAPPA, C.EXP1_LOW_THETA, C.EXP1_LOW_XI, C.EXP1_TAU, C.EXP1_LOW_V0)
HIGH = (C.EXP1_HIGH_KAPPA, C.EXP1_HIGH_THETA, C.EXP1_HIGH_XI, C.EXP1_TAU, C.EXP1_HIGH_V0)


def test_feller_ratios() -> None:
    assert 2 * C.EXP1_LOW_KAPPA * C.EXP1_LOW_THETA / C.EXP1_LOW_XI**2 == pytest.approx(0.078125)
    assert 2 * C.EXP1_HIGH_KAPPA * C.EXP1_HIGH_THETA / C.EXP1_HIGH_XI**2 == pytest.approx(4.0)


@pytest.mark.parametrize("p", [LOW, HIGH])
def test_cf_matches_riccati_and_density(p: tuple) -> None:
    df, nc, c = ncx2_params(*p)
    w = np.linspace(-80.0, 80.0, 17)
    assert np.allclose(cir_cf(w, df, nc, c), cir_cf_riccati(w, *p), atol=1e-13)
    assert cir_cf(np.array([0.0]), df, nc, c)[0] == pytest.approx(1.0)
    # mean from the CF derivative equals the CIR mean theta + (v0 - theta) e^{-kappa tau}
    h = 1e-6
    mean = ((cir_cf(np.array([h]), df, nc, c) - cir_cf(np.array([-h]), df, nc, c)) / (2j * h)).real[0]
    kappa, theta, _, tau, v0 = p
    assert mean == pytest.approx(theta + (v0 - theta) * np.exp(-kappa * tau), rel=1e-6)


def test_cf_is_fourier_transform_of_density() -> None:
    df, nc, c = ncx2_params(*HIGH)
    for w in (5.0, 40.0):
        re = integrate.quad(lambda v: cir_pdf(np.array([v]), df, nc, c)[0] * np.cos(w * v), 0, 3, limit=200)[0]
        im = integrate.quad(lambda v: cir_pdf(np.array([v]), df, nc, c)[0] * np.sin(w * v), 0, 3, limit=200)[0]
        assert cir_cf(np.array([w]), df, nc, c)[0] == pytest.approx(re + 1j * im, abs=1e-8)


def test_cumulants_match_scipy() -> None:
    df, nc, c = ncx2_params(*LOW)
    k = cir_cumulants(df, nc, c)
    m, var, skew, kurt = stats.ncx2.stats(df, nc, scale=c, moments="mvsk")
    assert k[0] == pytest.approx(m) and k[1] == pytest.approx(var)
    assert k[2] == pytest.approx(skew * var**1.5) and k[3] == pytest.approx(kurt * var**2)


def test_high_feller_coefficients_decay_fast_and_reconstruct() -> None:
    m, cu = analyse_case("high_feller", 0.0005)
    for rule in ("cumulant", "quantile"):
        F = np.abs(cu[rule]["F"])
        assert F[256:].max() < 1e-5 * F[:16].max()
        assert m[rule]["rel_l2_error_excl_near0"] < 2e-3
        assert m[rule]["decay_loglog_slope"] < -3.5
    assert m["feller"] == pytest.approx(4.0)


def test_low_feller_negative_values_and_slow_decay() -> None:
    m, cu = analyse_case("low_feller", 0.0005)
    for rule in ("cumulant", "quantile"):
        assert m[rule]["min_reconstruction"] < -0.2
        assert m[rule]["rel_l2_error_excl_near0"] > 0.5
        assert -0.2 < m[rule]["decay_loglog_slope"] < 0.0
    assert m["quantile"]["decay_loglog_slope"] == pytest.approx(-m["feller"], abs=0.03)


def test_quantile_truncation_brackets_mass() -> None:
    for p in (LOW, HIGH):
        df, nc, c = ncx2_params(*p)
        a, b = truncation_quantile(df, nc, c)
        mass = stats.ncx2.cdf(b / c, df, nc) - stats.ncx2.cdf(a / c, df, nc)
        assert mass == pytest.approx(1.0 - 2.0 * C.EXP1_QUANTILE_EPS, abs=1e-9)
        ac, bc = truncation_cumulant(df, nc, c)
        assert bc >= C.EXP1_FLOOR and ac < a + 1e-12 and bc > b


def test_cos_reconstruction_normalisation() -> None:
    df, nc, c = ncx2_params(*HIGH)
    a, b = truncation_quantile(df, nc, c)
    F = cos_coefficients(lambda w: cir_cf(w, df, nc, c), a, b, 64)
    assert F[0] * (b - a) / 2.0 == pytest.approx(1.0)
    v = np.linspace(a, b, 2001)
    assert integrate.trapezoid(cos_reconstruct(F, a, b, v), v) == pytest.approx(1.0, abs=1e-5)


def test_envelope_slopes_power_law() -> None:
    m = np.arange(513, dtype=float)
    F = np.maximum(m, 1.0) ** -0.5 * (1.0 + 0.3 * np.cos(m))
    sl = envelope_slopes(F, 32, 512)
    assert len(sl["blocks"]) == 4 and sl["loglog_slope"] == pytest.approx(-0.5, abs=0.05)
