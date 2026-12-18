"""Finite-difference reference solver for American Puts/Calls and flexible forwards (paper Appendices I and J).

Backward PDE  U_t + L(t) U = 0  with L(t) = L_k + r_d(t) P_rd + r_f(t) P_rf + a(t) P_a, where L_k collects the
second-order terms and the -kappa_k v d_v drift (fixed on a piece where xi, rho, kappa are constant) and
P_rd = S d_S - I, P_rf = -S d_S, P_a = d_v.  The domain is [0, S_max] x [0, V_max] with sinh-stretched grids,
second-order central differences, nine-point mixed stencil, one-sided (second-order) d_v at v = 0 where the PDE itself
is used as boundary condition.  Time stepping: Theta-scheme (Eq. J.1) with Rannacher start, Ikonen-Toivanen splitting
(Eq. J.2), one LU per (piece, Theta*dt) at mid-piece coefficients and defect correction, control variate (Eq. J.3)
and Richardson extrapolation over three nested grids.

Domain truncation (not tabulated in the paper; chosen so that truncation error is negligible):
  S_max = max(S0, K) * max(FD_SMAX_MIN_FACTOR, exp(FD_SMAX_NSD * sqrt(vbar * T))),
  V_max = vbar + FD_VMAX_NSD * xi_max * sqrt(vbar * min(T, 1)),  vbar = max(v0, max_t theta(t)),
  c_S = K * FD_CS_FRAC, c_v = V_max * FD_CV_FRAC; K and v0 are grid nodes.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import CubicSpline

from src import config as C
from src.european import european_price
from src.model import HestonModel

PAYOFFS = ("put", "call", "ff")


# ---------------------------------------------------------------------------------------------------------------
# grids and 1-D difference operators
# ---------------------------------------------------------------------------------------------------------------
def _sinh_grid(lo: float, hi: float, c: float, n: int, node: float) -> np.ndarray:
    """n+1 points x = c*sinh(eta) on [lo, hi], eta piecewise uniform with `node` (lo <= node <= hi) an exact node."""
    e0, e1, em = np.arcsinh(lo / c), np.arcsinh(hi / c), np.arcsinh(node / c)
    m = int(round(n * (em - e0) / (e1 - e0)))
    m = min(max(m, 1 if node > lo else 0), n - 1 if node < hi else n)
    if m in (0, n):
        eta = np.linspace(e0, e1, n + 1)
    else:
        eta = np.concatenate([np.linspace(e0, em, m + 1)[:-1], np.linspace(em, e1, n - m + 1)])
    x = c * np.sinh(eta)
    x[0], x[-1] = lo, hi
    if 0 < m < n:
        x[m] = node
    return x


def _first_deriv(x: np.ndarray, lower: str, upper: str) -> sp.csr_matrix:
    """First-derivative matrix: central inside; `lower`/`upper` in {'one_sided', 'zero'}."""
    n = len(x)
    h = np.diff(x)
    hm, hp = h[:-1], h[1:]
    rows = np.arange(1, n - 1)
    r = [rows, rows, rows]
    c = [rows - 1, rows, rows + 1]
    v = [-hp / (hm * (hm + hp)), (hp - hm) / (hm * hp), hm / (hp * (hm + hp))]
    if lower == "one_sided":
        h1, h2 = h[0], h[1]
        r.append(np.zeros(3, int)); c.append(np.arange(3))
        v.append(np.array([-(2 * h1 + h2) / (h1 * (h1 + h2)), (h1 + h2) / (h1 * h2), -h1 / (h2 * (h1 + h2))]))
    if upper == "one_sided":
        h1, h2 = h[-1], h[-2]
        r.append(np.full(3, n - 1)); c.append(np.array([n - 1, n - 2, n - 3]))
        v.append(np.array([(2 * h1 + h2) / (h1 * (h1 + h2)), -(h1 + h2) / (h1 * h2), h1 / (h2 * (h1 + h2))]))
    return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, n))


def _second_deriv(x: np.ndarray, upper: str) -> sp.csr_matrix:
    """Second-derivative matrix: central inside; row 0 zero; last row: 'ghost' (Neumann mirror) or 'zero'."""
    n = len(x)
    h = np.diff(x)
    hm, hp = h[:-1], h[1:]
    rows = np.arange(1, n - 1)
    r = [rows, rows, rows]
    c = [rows - 1, rows, rows + 1]
    v = [2 / (hm * (hm + hp)), -2 / (hm * hp), 2 / (hp * (hm + hp))]
    if upper == "ghost":
        hn = h[-1]
        r.append(np.full(2, n - 1)); c.append(np.array([n - 2, n - 1]))
        v.append(np.array([2 / hn**2, -2 / hn**2]))
    return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, n))


def domain_size(model: HestonModel, S0: float, K: float, v0: float) -> tuple[float, float]:
    """Truncated domain (S_max, V_max); see module docstring."""
    ts = np.linspace(0.0, model.T, 41)
    vbar = max(v0, float(np.max(model.theta(ts))))
    s_max = max(S0, K) * max(C.FD_SMAX_MIN_FACTOR, float(np.exp(C.FD_SMAX_NSD * np.sqrt(vbar * model.T))))
    v_max = vbar + C.FD_VMAX_NSD * max(model.xis) * np.sqrt(vbar * min(model.T, 1.0))
    return float(s_max), float(v_max)


class _Operators:
    """Fixed sparse building blocks of L(t) on the (S, v) tensor grid, unknown index i * (N_V+1) + j."""

    def __init__(self, S: np.ndarray, v: np.ndarray, payoff: str):
        nS, nV = len(S), len(v)
        linear_top = payoff in ("call", "ff")
        D1S = _first_deriv(S, "one_sided", "one_sided" if linear_top else "zero")
        D2S = _second_deriv(S, "zero" if linear_top else "ghost")
        D1v = _first_deriv(v, "one_sided", "zero")
        D2v = _second_deriv(v, "ghost")
        IS, Iv = sp.identity(nS, format="csr"), sp.identity(nV, format="csr")
        dS, dS2, dv = sp.diags(S), sp.diags(S**2), sp.diags(v)
        self.Mss = 0.5 * sp.kron(dS2 @ D2S, dv, format="csr")
        self.Mmix = sp.kron(dS @ D1S, dv @ D1v, format="csr")
        self.Mvv = 0.5 * sp.kron(IS, dv @ D2v, format="csr")
        self.Mv = sp.kron(IS, dv @ D1v, format="csr")
        SD = sp.kron(dS @ D1S, Iv, format="csr")
        self.Prd = (SD - sp.identity(nS * nV, format="csr")).tocsr()
        self.Prf = (-SD).tocsr()
        self.Pa = sp.kron(IS, D1v, format="csr")

    def piece_operator(self, xi: float, rho: float, kappa: float) -> sp.csr_matrix:
        return (self.Mss + rho * xi * self.Mmix + xi**2 * self.Mvv - kappa * self.Mv).tocsr()

    def full(self, Lk: sp.csr_matrix, rd: float, rf: float, a: float) -> sp.csr_matrix:
        return (Lk + rd * self.Prd + rf * self.Prf + a * self.Pa).tocsr()


# ---------------------------------------------------------------------------------------------------------------
# time stepping
# ---------------------------------------------------------------------------------------------------------------
def _time_steps(model: HestonModel, n_t: int, T1: float, payoff: str) -> list[tuple[float, float, float]]:
    """Backward steps (t_hi, t_lo, Theta): Rannacher half-steps, then uniform CN steps; split at piece breaks and T1."""
    T, dt, R = model.T, model.T / n_t, C.FD_RANNACHER_STEPS
    pts = [T - R * dt / 2.0 - k * dt for k in range(n_t - R // 2 + 1)]
    pts = [T - i * dt / 2.0 for i in range(R)] + pts
    pts[-1] = 0.0
    extra = [b for b in model.breaks if 0.0 < b < T]
    if payoff == "ff" and 0.0 < T1 < T:
        extra.append(T1)
    pts = np.array(pts)
    for e in extra:
        if np.min(np.abs(pts - e)) > 1e-9 * T:
            pts = np.sort(np.append(pts, e))[::-1]
    steps = []
    for i in range(len(pts) - 1):
        th = 1.0 if pts[i] > T - R * dt / 2.0 + 1e-9 * T else 0.5
        steps.append((float(pts[i]), float(pts[i + 1]), th))
    return steps


class _LUCache:
    """Small LRU cache of sparse LU factorisations keyed by (piece, Theta*dt)."""

    def __init__(self, size: int = 3):
        self.size, self.store = size, {}

    def get(self, key, build):
        if key in self.store:
            self.store[key] = self.store.pop(key)
        else:
            if len(self.store) >= self.size:
                self.store.pop(next(iter(self.store)))
            self.store[key] = build()
        return self.store[key]


def _defect_solve(A: sp.csr_matrix, lu, b: np.ndarray, tol: float, maxit: int) -> tuple[np.ndarray, int]:
    """Solve A x = b by defect correction against the factorisation `lu` of a nearby matrix."""
    x = lu.solve(b)
    nb = np.linalg.norm(b, axis=0)
    for it in range(1, maxit + 1):
        r = b - A @ x
        if np.all(np.linalg.norm(r, axis=0) <= tol * nb):
            return x, it
        x = x + lu.solve(r)
    raise RuntimeError("defect correction did not converge")


def _payoff_vector(payoff: str, S: np.ndarray, K: float, nV: int) -> np.ndarray:
    g = {"put": np.maximum(K - S, 0.0), "call": np.maximum(S - K, 0.0), "ff": K - S}[payoff]
    return np.repeat(g, nV)


def fd_solve(model: HestonModel, S0: float, K: float, v0: float, payoff: str, grid: tuple[int, int, int],
             T1: float = 0.0, control_variate: bool = True, return_surface: bool = False) -> dict:
    """One FD solve on grid=(N_S, N_V, N_t); see the module docstring for the scheme.

    payoff: 'put', 'call' or 'ff' (linear payoff K-S, exercise allowed only for t >= T1).
    Returns 'price', 'american_fd', 'european_fd', 'european_exact', 'seconds' and, if return_surface,
    'surface' = dict(t, v, S_star) with S_star[len(t), len(v)] (NaN without exercise region; put: largest exercise
    spot (also ff); call: smallest exercise spot).
    """
    assert payoff in PAYOFFS
    T1 = T1 if payoff == "ff" else 0.0
    t_start = time.perf_counter()
    nS, nV, nT = grid
    s_max, v_max = domain_size(model, S0, K, v0)
    S = K + _sinh_grid(-K, s_max - K, K * C.FD_CS_FRAC, nS, 0.0)
    v = _sinh_grid(0.0, v_max, v_max * C.FD_CV_FRAC, nV, v0)
    ops = _Operators(S, v, payoff)
    n = len(S) * len(v)
    G = _payoff_vector(payoff, S, K, len(v))
    U = np.stack([G, G], axis=1)
    lam = np.zeros(n)
    Lk = [ops.piece_operator(x, r, k) for x, r, k in zip(model.xis, model.rhos, model.kappas)]
    edges = model.edges()
    cache, L_cache = _LUCache(), {}
    ident = sp.identity(n, format="csr")
    steps = _time_steps(model, nT, T1, payoff)
    t_surf, S_surf = [], []

    def coeffs(t: float) -> tuple[float, float, float]:
        return float(model.rd(t)), float(model.rf(t)), float(model.a_drift(t))

    for t_hi, t_lo, th in steps:
        dt = t_hi - t_lo
        tm = 0.5 * (t_hi + t_lo)
        k = model.piece(tm)
        L = L_cache.get((k,) + coeffs(tm))
        if L is None:
            L_cache.clear()
            L = L_cache[(k,) + coeffs(tm)] = ops.full(Lk[k], *coeffs(tm))
        rhs = U + (1.0 - th) * dt * (L @ U) if th < 1.0 else U.copy()
        constrained = t_lo >= T1 - 1e-12 * model.T
        if constrained:
            rhs[:, 0] += dt * lam
        A = (ident - th * dt * L).tocsr()

        def build():
            Lm = ops.full(Lk[k], *coeffs(0.5 * (edges[k] + edges[k + 1])))
            return spla.splu((ident - th * dt * Lm).tocsc())

        lu = cache.get((k, round(th * dt, 13)), build)
        Ut, _ = _defect_solve(A, lu, rhs, C.FD_DC_TOL, C.FD_DC_MAXIT)
        if constrained:
            Ua = Ut[:, 0]
            Unew = np.maximum(Ua - dt * lam, G)
            lam = np.maximum(0.0, lam + (G - Ua) / dt)
            Ut[:, 0] = Unew
        U = Ut
        if return_surface:
            t_surf.append(t_lo)
            S_surf.append(_exercise_spot(U[:, 0], G, S, len(v), payoff, constrained))

    j0 = int(np.argmin(np.abs(v - v0)))
    surf = U.reshape(len(S), len(v), 2)[:, j0, :]
    vals = [float(CubicSpline(S, surf[:, c])(S0)) for c in (0, 1)]
    amer, euro = vals
    exact = _european_exact(model, S0, K, v0, payoff)
    out = {"price": amer - euro + exact if control_variate else amer, "american_fd": amer, "european_fd": euro,
           "european_exact": exact, "seconds": time.perf_counter() - t_start}
    if return_surface:
        out["surface"] = {"t": np.array(t_surf[::-1]), "v": v, "S_star": np.array(S_surf[::-1])}
    return out


def _european_exact(model: HestonModel, S0: float, K: float, v0: float, payoff: str) -> float:
    if payoff == "ff":
        return float(K * model.Dd(0.0, model.T) - S0 * model.Df(0.0, model.T))
    return float(european_price(model, S0, K, v0, kind=payoff))


def _exercise_spot(u: np.ndarray, G: np.ndarray, S: np.ndarray, nV: int, payoff: str, active: bool) -> np.ndarray:
    """Per variance node: largest (put, ff) / smallest (call) spot where U equals the payoff; NaN if none."""
    nan = np.full(nV, np.nan)
    if not active:
        return nan
    gap = (u - G).reshape(len(S), nV)
    mask = gap <= C.FD_EX_TOL * max(1.0, float(np.max(np.abs(G))))
    if payoff != "ff":
        mask &= (G.reshape(len(S), nV) > 0.0)
    has = mask.any(axis=0)
    idx = np.where(payoff != "call", len(S) - 1 - np.argmax(mask[::-1], axis=0), np.argmax(mask, axis=0))
    return np.where(has, S[idx], nan)


def richardson(prices: list[float], ratio: float = 2.0) -> tuple[float, float, float]:
    """Richardson extrapolation of three nested-grid values -> (reference, p_obs, order used), paper Eq. after (J.3)."""
    d1, d2 = prices[1] - prices[0], prices[2] - prices[1]
    p_obs = float(np.log2(d1 / d2)) if d1 * d2 > 0.0 else float("nan")
    lo, hi = C.FD_RICHARDSON_P_RANGE
    p = p_obs if (d1 * d2 > 0.0 and lo <= p_obs <= hi) else C.FD_RICHARDSON_P_DEFAULT
    return prices[2] + d2 / (ratio**p - 1.0), p_obs, float(p)


def fd_reference(model: HestonModel, S0: float, K: float, v0: float, payoff: str, T1: float = 0.0,
                 grid1: tuple[int, int, int] = C.FD_GRID_1, n_grids: int = C.FD_NREF) -> dict:
    """Nested grids grid1, 2*grid1, 4*grid1 (all dimensions doubled), control variate, Richardson-extrapolated.

    Returns 'prices' (CV prices), 'prices_no_cv' (raw American FD prices), 'seconds', 'reference', 'p_obs' and
    'extrapolation_order_used'.
    """
    assert n_grids == 3, "Richardson extrapolation is defined for three nested grids"
    runs = [fd_solve(model, S0, K, v0, payoff, tuple(2**i * g for g in grid1), T1=T1) for i in range(n_grids)]
    prices = [r["price"] for r in runs]
    ref, p_obs, p_used = richardson(prices)
    return {"prices": prices, "prices_no_cv": [r["american_fd"] for r in runs], "seconds": [r["seconds"] for r in runs],
            "reference": ref, "p_obs": p_obs, "extrapolation_order_used": p_used}
