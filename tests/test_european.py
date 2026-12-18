"""Tests of the CF propagation and the European leg against the paper's Table 3 values."""
import numpy as np

from src.cf import joint_cf, tilted_transform
from src.european import european_price
from src.model import constant_model, homogeneous_bench_model, table1_model


def test_european_put_time_homogeneous_matches_paper():
    assert abs(european_price(homogeneous_bench_model(), 100, 100, 0.5, "put") - 13.66332) < 1e-5


def test_european_put_time_inhomogeneous_matches_paper():
    assert abs(european_price(table1_model(), 100, 100, 0.5, "put") - 13.57561) < 1e-5


def test_cf_normalisation_and_martingale():
    m = table1_model()
    assert abs(joint_cf(m, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5) - 1) < 1e-12
    # discounted foreign-measure martingale: E[e^{x_T}] = exp(int (rd - rf))
    phi = joint_cf(m, 0.0, 0.25, -1j, 0.0, 0.0, 0.5)
    assert abs(phi - np.exp(m.int_rd(0, 0.25) - m.int_rf(0, 0.25))) < 1e-10


def test_put_call_parity():
    m = constant_model(2.0, 0.09, 0.5, -0.5, 0.03, 0.01, 1.0)
    p, c = european_price(m, 100, 100, 0.09, "put"), european_price(m, 100, 100, 0.09, "call")
    assert abs(c - p - (100 * m.Df(0, 1) - 100 * m.Dd(0, 1))) < 1e-8


def test_tilted_transform_zero_tilt_is_cir_laplace():
    m = constant_model(2.0, 0.09, 0.3, 0.0, 0.0, 0.0, 1.0)
    # rho=0, w~ = 0 gives gamma = 0: transform at zeta=0 equals one
    assert abs(tilted_transform(m, 0.0, 0.5, 0.0, 0.0, 0.09) - 1) < 1e-12
