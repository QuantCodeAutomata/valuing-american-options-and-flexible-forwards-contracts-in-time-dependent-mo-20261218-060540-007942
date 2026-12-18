"""Fast tests of the Experiment 2 pieces (1D Black-Scholes American Put FD, CIR bound)."""
import numpy as np

from exp.exp2_near_bs import cir_std_check
from src import config as C
from src.bs_fd import bs_american_put_fd, bs_american_put_reference, bs_european_put, richardson_bs, spot_grid
from src.european import european_price
from src.model import constant_model


def test_spot_grid_has_strike_node_and_is_increasing():
    S = spot_grid(100.0, 400.0, 10.0, 40, 60)
    assert S[0] == 0.0 and S[-1] == 400.0 and 100.0 in S and np.all(np.diff(S) > 0)


def test_known_american_put_value():
    ref = bs_american_put_reference(100.0, 100.0, 0.05, 0.0, 0.2, 1.0)
    assert abs(ref["reference"] - 6.0903) < 5e-4
    assert ref["eep"] > 0.0


def test_grid_convergence_and_bounds():
    args = (100.0, 100.0, 0.03, 0.025, np.sqrt(0.05), 0.25)
    ref = bs_american_put_reference(*args)["reference"]
    errs = [abs(bs_american_put_fd(*args, 100 * 2**i, 50 * 2**i) - ref) for i in range(3)]
    assert errs[2] < errs[1] < errs[0]
    assert errs[2] < 1e-4
    assert ref > bs_european_put(*args)


def test_zero_rate_has_no_early_exercise():
    p = bs_american_put_fd(100.0, 100.0, 0.0, 0.0, 0.2, 1.0, 200, 100)
    assert abs(p - bs_european_put(100.0, 100.0, 0.0, 0.0, 0.2, 1.0)) < 1e-6


def test_american_put_monotone_in_volatility():
    vals = [bs_american_put_fd(100.0, 100.0, 0.03, 0.025, s, 0.25, 200, 100) for s in (0.1, 0.2, 0.3)]
    assert vals[0] < vals[1] < vals[2]


def test_richardson_clamps_order():
    ref, p_obs, p_used = richardson_bs([1.0, 1.5, 1.5 + 0.5 * 2**-5])
    assert p_obs > 3.0 and p_used == 2.0
    ref, p_obs, p_used = richardson_bs([1.0, 1.5, 1.75])
    assert abs(p_used - 1.0) < 1e-12 and abs(ref - 2.0) < 1e-12


def test_near_bs_heston_european_close_to_black_scholes():
    m = constant_model(C.EXP2_KAPPA, C.EXP2_THETA, C.EXP2_XI, C.EXP2_RHO, C.EXP2_RD, C.EXP2_RF, C.EXP2_T)
    heston = european_price(m, 100.0, 100.0, 0.05, "put")
    bs = bs_european_put(100.0, 100.0, C.EXP2_RD, C.EXP2_RF, np.sqrt(0.05), C.EXP2_T)
    assert abs(heston - bs) < 1e-4
    assert abs(heston - C.EXP2_PAPER_EUROPEAN) < 1e-4


def test_cir_std_bound_and_bessel_order():
    m = constant_model(C.EXP2_KAPPA, C.EXP2_THETA, C.EXP2_XI, C.EXP2_RHO, C.EXP2_RD, C.EXP2_RF, C.EXP2_T)
    r = cir_std_check(m, C.EXP2_V0)
    assert r["max_std"] <= C.EXP2_STD_BOUND and r["max_std"] > 0.9e-5
    assert abs(r["bessel_order"] - (2e7 - 1.0)) < 1.0
