"""Scalar diagnostics of early-exercise surfaces (paper Section 9.3, Eq. 53)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import trapezoid


def chord_departure(v: np.ndarray, f: np.ndarray) -> float:
    """Eq. (53): N_f = int |f - L_f| dv / ((v_max - v_min)(max f - min f)), L_f the chord through the end values.

    v: increasing grid [m]; f: values on it [m]. Trapezoid rule; a constant f gives 0.
    """
    v, f = np.asarray(v, float), np.asarray(f, float)
    chord = f[0] + (f[-1] - f[0]) * (v - v[0]) / (v[-1] - v[0])
    spread = float(f.max() - f.min())
    if spread == 0.0:
        return 0.0
    return float(trapezoid(np.abs(f - chord), v) / ((v[-1] - v[0]) * spread))


def evaluate_surface(spline: Callable, dates: np.ndarray, v: np.ndarray) -> np.ndarray:
    """S*(t, v) from a DSINC 'spline' callable on the grid dates x v; shape [len(dates), len(v)]."""
    t = np.asarray(dates, float)[:, None]
    return np.asarray(spline(t, np.asarray(v, float)[None, :]), float)


def interp_surface_rows(t_grid: np.ndarray, S: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Linear interpolation in time of the rows of S [len(t_grid), m] to the given dates; shape [len(dates), m]."""
    t_grid, S = np.asarray(t_grid, float), np.asarray(S, float)
    return np.stack([np.array([np.interp(d, t_grid, S[:, j]) for j in range(S.shape[1])]) for d in dates])


def is_nonincreasing(values: np.ndarray, axis: int = -1, tol: float = 1e-9) -> bool:
    """True if values never increase along axis by more than tol."""
    return bool(np.all(np.diff(np.asarray(values, float), axis=axis) <= tol))
