"""Fast tests of the Experiment 3 pieces (conditional Monte Carlo, node refinement, interpolation study)."""
import numpy as np
from scipy.stats import norm

from exp.exp3_low_feller import interpolation_error, low_variance_probability, make_model, refined_nodes
from src import config as C
from src.dsinc import default_v_nodes
from src.mc_variance import exercise_probability_mc, simulate_cir_paths


def test_cir_paths_match_moments():
    rng = np.random.default_rng(1)
    v = simulate_cir_paths(rng, 0.5, 0.05, 0.8, 0.0, 0.25, 16, 40_000)
    t = 0.25
    mean = 0.05 * (1 - np.exp(-0.5 * t))
    assert abs(v[:, -1].mean() - mean) < 5 * v[:, -1].std() / np.sqrt(len(v))
    assert np.all(v >= 0.0) and np.all(v[:, 0] == 0.0)


def test_mc_probability_constant_variance_limit():
    kappa, theta, h, drift, c = 5.0, 0.05, 0.01, 0.005, -0.01
    p, se = exercise_probability_mc(kappa, theta, 1e-3, 0.0, drift, h, theta, 0.0, lambda v: np.full_like(v, c),
                                    20_000, 8, 3, chunk=7_000)
    exact = norm.cdf((c - (drift - 0.5 * theta) * h) / np.sqrt(theta * h))
    assert abs(p - exact) < 5 * se + 1e-3


def test_mc_probability_trivial_levels():
    args = (0.5, 0.05, 0.8, 0.9, 0.005, 0.005, 0.0, 0.0)
    hi, _ = exercise_probability_mc(*args, lambda v: np.full_like(v, 50.0), 2_000, 8, 1)
    lo, _ = exercise_probability_mc(*args, lambda v: np.full_like(v, -50.0), 2_000, 8, 1)
    assert hi > 1 - 1e-9 and lo < 1e-9


def test_refined_nodes():
    m = make_model(0.9)
    nodes = refined_nodes(m)
    assert len(nodes) == C.EXP3_NODES_REFINED and nodes[0] == 0.0 and np.all(np.diff(nodes) > 0)
    assert len(default_v_nodes(m, C.EXP3_V0, C.EXP3_NODES_ORIG)) == C.EXP3_NODES_ORIG


def test_low_variance_probability_is_a_probability():
    r = low_variance_probability()
    assert 0.0 < r["time_average"] < 1.0 and r["at_T"] > 0.0


def test_interpolation_error_decreases_with_nodes_and_quarter_power():
    v = np.concatenate([[0.0], np.geomspace(1e-9, 0.3, 4000)])
    t = np.linspace(0.0, 0.25, 60)
    x = -0.3 + 0.4 * v[None, :] ** 0.25 * np.ones((len(t), 1))
    surf = dict(t=t, v=v, S_star=C.EXP3_K * np.exp(x))
    rows = {(r["nodes"], r["spline_var"]): r["mean_abs_dx"] for r in interpolation_error(make_model(0.9), surf)}
    assert len(rows) == 4
    assert rows[(18, "sqrt")] < rows[(12, "sqrt")]
    assert rows[(12, "quarter")] < rows[(12, "sqrt")]
