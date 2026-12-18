"""1D Black-Scholes American Put by finite differences (reference of Section 9.1, near-Black-Scholes limit).

GBM dS = (r - q) S dt + sigma S dW. Crank-Nicolson time stepping with a Rannacher start (implicit-Euler half-steps,
Appendix J) on a sinh-stretched spot grid that contains the strike as a node; the early-exercise constraint is
enforced by the penalty method. Three nested grids are combined by Richardson extrapolation with the observed
order clamped as in Appendix J.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import solve_banded
from scipy.stats import norm

from src import config as C


def bs_european_put(S0: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """Closed-form European Put."""
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1))


def spot_grid(K: float, s_max: float, c: float, n_lo: int, n_hi: int) -> np.ndarray:
    """Sinh-stretched grid on [0, s_max] with n_lo intervals below and n_hi above the node S = K."""
    xi_lo, xi_hi = np.arcsinh(-K / c), np.arcsinh((s_max - K) / c)
    xi = np.concatenate([np.linspace(xi_lo, 0.0, n_lo + 1), np.linspace(0.0, xi_hi, n_hi + 1)[1:]])
    S = K + c * np.sinh(xi)
    S[0], S[n_lo], S[-1] = 0.0, K, s_max
    return S


def _operator(S: np.ndarray, r: float, q: float, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tridiagonal diagonals (lower, main, upper) of L = sigma^2 S^2/2 d_SS + (r-q) S d_S - r at interior nodes."""
    hm, hp = S[1:-1] - S[:-2], S[2:] - S[1:-1]
    Si = S[1:-1]
    d2 = 0.5 * sigma**2 * Si**2
    d1 = (r - q) * Si
    lo = d2 * 2.0 / (hm * (hm + hp)) - d1 * hp / (hm * (hm + hp))
    hi = d2 * 2.0 / (hp * (hm + hp)) + d1 * hm / (hp * (hm + hp))
    mid = -d2 * 2.0 / (hm * hp) + d1 * (hp - hm) / (hm * hp) - r
    return lo, mid, hi


def _apply(U: np.ndarray, lo: np.ndarray, mid: np.ndarray, hi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(U)
    out[1:-1] = lo * U[:-2] + mid * U[1:-1] + hi * U[2:]
    return out


def _step(U: np.ndarray, G: np.ndarray, ops: tuple, dt: float, theta: float, bnd: tuple[float, float],
          american: bool, penalty: float) -> np.ndarray:
    """One theta step (I - theta dt L) U_new = (I + (1-theta) dt L) U with Dirichlet ends and optional penalty constraint."""
    lo, mid, hi = ops
    n = len(U)
    rhs = U + (1.0 - theta) * dt * _apply(U, lo, mid, hi)
    rhs[0], rhs[-1] = bnd
    ab = np.zeros((3, n))
    ab[1, :] = 1.0
    ab[1, 1:-1] = 1.0 - theta * dt * mid
    ab[0, 2:] = -theta * dt * hi
    ab[2, :-2] = -theta * dt * lo
    if not american:
        return solve_banded((1, 1), ab, rhs)
    active = U < G
    for _ in range(100):
        ab_p, rhs_p = ab.copy(), rhs.copy()
        ab_p[1, :] += penalty * active
        rhs_p += penalty * active * G
        Un = solve_banded((1, 1), ab_p, rhs_p)
        new_active = Un < G
        if np.array_equal(new_active, active):
            break
        active = new_active
    return Un


def bs_american_put_fd(S0: float, K: float, r: float, q: float, sigma: float, T: float, n_s: int, n_t: int,
                       control_variate: bool = True) -> float:
    """American Put on one grid with n_s spot intervals (S0 = K must be a grid node) and n_t time steps.

    With control_variate the European value of the same scheme is replaced by the closed form.
    """
    assert S0 == K, "the grid contains S = K as a node"
    s_max = K * max(C.EXP2_BS_SMAX_MIN_FACTOR, float(np.exp(C.EXP2_BS_SMAX_NSD * sigma * np.sqrt(T))))
    xi_lo, xi_hi = np.arcsinh(-K / (C.EXP2_BS_C_FRAC * K)), np.arcsinh((s_max - K) / (C.EXP2_BS_C_FRAC * K))
    n_lo = int(round(n_s * (-xi_lo) / (xi_hi - xi_lo)))
    S = spot_grid(K, s_max, C.EXP2_BS_C_FRAC * K, n_lo, n_s - n_lo)
    ops = _operator(S, r, q, sigma)
    G = np.maximum(K - S, 0.0)
    j0 = int(np.argmin(np.abs(S - S0)))
    dt = T / n_t
    out = []
    for american in (True, False) if control_variate else (True,):
        U = G.copy()
        tau = 0.0
        for k in range(n_t):
            subs = [(0.5 * dt, 1.0)] * 2 if k < C.EXP2_BS_RANNACHER_STEPS else [(dt, 0.5)]
            for h, th in subs:
                tau += h
                bnd = (K if american else K * np.exp(-r * tau), 0.0)
                U = _step(U, G, ops, h, th, bnd, american, C.EXP2_BS_PENALTY)
        out.append(float(U[j0]))
    if not control_variate:
        return out[0]
    return out[0] - out[1] + bs_european_put(S0, K, r, q, sigma, T)


def richardson_bs(prices: list[float]) -> tuple[float, float, float]:
    """Richardson extrapolation of three nested values -> (reference, observed order, order used), Appendix J."""
    d1, d2 = prices[1] - prices[0], prices[2] - prices[1]
    ok = d1 * d2 > 0.0
    p_obs = float(np.log2(d1 / d2)) if ok else float("nan")
    lo, hi = C.FD_RICHARDSON_P_RANGE
    p = p_obs if (ok and lo <= p_obs <= hi) else C.FD_RICHARDSON_P_DEFAULT
    return prices[2] + d2 / (2.0**p - 1.0), p_obs, float(p)


def bs_american_put_reference(S0: float, K: float, r: float, q: float, sigma: float, T: float,
                              grid1: tuple[int, int] = C.EXP2_BS_GRID1, control_variate: bool = True) -> dict:
    """Three nested grids (n_s, n_t), (2 n_s, 2 n_t), (4 n_s, 4 n_t) and the extrapolated reference.

    Returns 'prices', 'reference', 'p_obs', 'extrapolation_order_used', 'eep', 'european', 'seconds'.
    """
    tic = time.perf_counter()
    prices = [bs_american_put_fd(S0, K, r, q, sigma, T, grid1[0] * 2**i, grid1[1] * 2**i, control_variate)
              for i in range(3)]
    ref, p_obs, p_used = richardson_bs(prices)
    european = bs_european_put(S0, K, r, q, sigma, T)
    return dict(prices=prices, reference=ref, p_obs=p_obs, extrapolation_order_used=p_used, european=european,
                eep=ref - european, seconds=time.perf_counter() - tic)
