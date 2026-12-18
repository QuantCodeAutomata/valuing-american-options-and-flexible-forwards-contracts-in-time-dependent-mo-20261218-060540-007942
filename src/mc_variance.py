"""Conditional Monte Carlo for the short-lag exercise probability (Section 9.1).

The CIR variance is simulated exactly step by step (non-central chi-square transition law, no discretisation bias in
the variance), the integrated variance IV is the trapezoid rule over the steps, and given the variance path the
log-price is Gaussian with mean (r_d - r_f) h - IV/2 + rho/xi (v_end - v_start - kappa theta h + kappa IV) and
variance (1 - rho^2) IV (Section 2.1). The estimator averages the Normal CDF of the exercise indicator.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.special import ndtr


def simulate_cir_paths(rng: np.random.Generator, kappa: float, theta: float, xi: float, v_start: float, h: float,
                       n_steps: int, n_paths: int) -> np.ndarray:
    """Exact CIR paths [n_paths, n_steps + 1] on a uniform grid of step h / n_steps started at v_start."""
    dt = h / n_steps
    e = np.exp(-kappa * dt)
    c = 4.0 * kappa / (xi**2 * (1.0 - e))
    df = 4.0 * kappa * theta / xi**2
    v = np.empty((n_paths, n_steps + 1))
    v[:, 0] = v_start
    for k in range(n_steps):
        nc = c * e * v[:, k]
        v[:, k + 1] = rng.noncentral_chisquare(df, np.maximum(nc, 1e-300)) / c
    return v


def exercise_probability_mc(kappa: float, theta: float, xi: float, rho: float, drift: float, h: float, v_start: float,
                            x_start: float, level: Callable[[np.ndarray], np.ndarray], n_paths: int, n_steps: int,
                            seed: int, chunk: int = 20_000) -> tuple[float, float]:
    """Q(x_{t+h} < level(v_{t+h}) | x_t = x_start, v_t = v_start) and its Monte Carlo standard error.

    drift = r_d - r_f; level maps terminal variances to the exercise log-level x*(t+h, v). Paths are processed in
    chunks of `chunk` to bound the memory.
    """
    rng = np.random.default_rng(seed)
    total, total2, done = 0.0, 0.0, 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        v = simulate_cir_paths(rng, kappa, theta, xi, v_start, h, n_steps, m)
        iv = 0.5 * (h / n_steps) * (v[:, :-1] + v[:, 1:]).sum(axis=1)
        mean = (drift * h - 0.5 * iv + rho / xi * (v[:, -1] - v_start - kappa * theta * h + kappa * iv))
        sd = np.sqrt((1.0 - rho**2) * iv)
        p = ndtr((level(v[:, -1]) - x_start - mean) / sd)
        total += float(p.sum())
        total2 += float((p**2).sum())
        done += m
    mu = total / n_paths
    var = max(total2 / n_paths - mu**2, 0.0)
    return mu, float(np.sqrt(var / n_paths))
