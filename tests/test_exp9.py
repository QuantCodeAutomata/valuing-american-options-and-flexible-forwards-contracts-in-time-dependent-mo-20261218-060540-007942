"""Fast checks of the surface-difference experiment (Section 9.3, Figure 6) on coarse settings."""
from __future__ import annotations

import numpy as np
import pytest

from exp.exp9_surface_difference import difference_scalars, difference_surface, run
from src import config as C

DATES = np.array(C.EXP9_DATES)
V = np.linspace(0.0, C.EXP9_VMAX, 26)


@pytest.fixture(scope="module")
def coarse_run():
    return run(dict(C.EXP9_QUICK_KW), DATES, V)


def test_difference_scalars_on_synthetic_surface() -> None:
    dS = 0.3 + np.exp(-4.0 * V)[None, :] * np.linspace(0.5, 1.0, len(DATES))[:, None]
    s = difference_scalars(dS, DATES, V)
    assert s["max_abs_v"] == 0.0 and s["max_abs_date"] == DATES[-1]
    assert s["all_positive"] and s["v0_is_largest_per_date"]
    assert s["mean_v_gt_far"] == pytest.approx(0.3, abs=0.03)


def test_coarse_run_is_finite_and_american_exceeds_european(coarse_run) -> None:
    summary, dS = coarse_run
    assert dS.shape == (len(DATES), len(V)) and np.all(np.isfinite(dS))
    assert summary["homogeneous"]["american"] > summary["homogeneous"]["european"]
    assert summary["inhomogeneous"]["american"] > summary["inhomogeneous"]["european"]


def test_difference_identity() -> None:
    f = lambda t, v: 100.0 - 10.0 * np.asarray(v) + 0.0 * np.asarray(t)
    assert np.all(difference_surface(f, f, DATES, V) == 0.0)


def test_inhomogeneous_surface_above_homogeneous_near_v0_early_dates(coarse_run) -> None:
    _, dS = coarse_run
    assert np.all(dS[:5, 0] > 0.5)
    assert dS[:5, 0].mean() > dS[:, 1:].mean()
