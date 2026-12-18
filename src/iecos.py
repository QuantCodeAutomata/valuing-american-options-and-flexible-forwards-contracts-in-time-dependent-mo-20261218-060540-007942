"""Integral-equation cosine scheme (IECOS) for American Puts (paper Section 3, Appendix B, Section 6.1 fixed point).

Early-exercise premium: EEP = K int_0^T D_d(0,u) J(u|x0,v0,0) du with
J = E[(r_d - r_f e^{x_u}) 1{x_u <= x*(u, v_u)}] computed from the double-cosine density Eq. (17).
The log-price integral is closed form (Eq. B.10), the variance integral is a type-I DCT on the
variance nodes. The exercise surface x*(t_i, v_j) is solved backward on the non-uniform grid
t_i = T [1 - (1 - i/(N_t-1))^2] by the fixed point Eq. (49) (Andersen-Lake-Offengenden form).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from scipy.stats import ncx2

from src import config as C
from src.cf import joint_cf, propagate
from src.european import european_price
from src.model import HestonModel


# ---------------------------------------------------------------------------------------------
# Truncation ranges (Section 4.1)
# ---------------------------------------------------------------------------------------------
def cumulants(model: HestonModel, T: float, v0: float, kind: str) -> np.ndarray:
    """Cumulants c1..c4 of x_T (kind='x', started at x=0) or v_T (kind='v') from the joint CF.

    Five-point finite-difference stencils on log phi(u); the step is C.IECOS_CUM_H / std.
    """
    def log_cf(u: np.ndarray) -> np.ndarray:
        if kind == "x":
            return np.log(joint_cf(model, 0.0, T, u, 0.0, 0.0, v0))
        return np.log(joint_cf(model, 0.0, T, 0.0, u, 0.0, v0))

    def stencil(h: float) -> np.ndarray:
        L = log_cf(h * np.arange(-2, 3, dtype=float))
        d1 = (L[0] - 8 * L[1] + 8 * L[3] - L[4]) / (12 * h)
        d2 = (-L[0] + 16 * L[1] - 30 * L[2] + 16 * L[3] - L[4]) / (12 * h**2)
        d3 = (-L[0] + 2 * L[1] - 2 * L[3] + L[4]) / (2 * h**3)
        d4 = (L[0] - 4 * L[1] + 6 * L[2] - 4 * L[3] + L[4]) / h**4
        return np.array([d1 / 1j, -d2, 1j * d3, d4]).real

    c = stencil(1e-2 if kind == "x" else 1e-1)
    h = C.IECOS_CUM_H / np.sqrt(max(c[1], 1e-12))
    return stencil(h)


def _cir_law(model: HestonModel, v0: float, T: float):
    """Frozen scaled non-central chi-square matched to mean and variance of v_T.

    Kappa is taken on the piece containing T/2; theta_eff and xi_eff are solved so that the CIR
    mean and variance equal those of the time-dependent model (exact for constant coefficients).
    """
    c1, c2 = cumulants(model, T, v0, "v")[:2]
    kap = model.kappas[model.piece(0.5 * T)]
    e = np.exp(-kap * T)
    theta = (c1 - v0 * e) / (1.0 - e)
    xi2 = c2 / (v0 * (e - e * e) / kap + theta * (1.0 - e) ** 2 / (2.0 * kap))
    scale = xi2 * (1.0 - e) / (4.0 * kap)
    return ncx2(df=4.0 * kap * theta / xi2, nc=v0 * e / scale, scale=scale)


def variance_box(model: HestonModel, v0: float, T: float, truncation: str) -> tuple[float, float]:
    """Variance interval [a_v, b_v]: eps-quantiles ('quantile') or cumulant rule Eq. (21) ('cumulant')."""
    if truncation == "quantile":
        law = _cir_law(model, v0, T)
        return float(law.ppf(C.IECOS_EPS)), float(law.ppf(1.0 - C.IECOS_EPS))
    if truncation == "cumulant":
        c1, c2, _, c4 = cumulants(model, T, v0, "v")
        w = C.IECOS_LV * np.sqrt(c2 + np.sqrt(max(c4, 0.0)))
        return float(max(c1 - w, 0.0)), float(max(c1 + w, C.IECOS_VFLOOR))
    raise ValueError(f"unknown truncation {truncation!r}")


def log_price_box(model: HestonModel, x0: float, v0: float, T: float) -> tuple[float, float]:
    """Log-price interval [a_x, b_x], Eq. (22) with l_x = C.IECOS_LX and Lord-Kahl skew shift l_3 = C.IECOS_L3."""
    c1, c2, c3, c4 = cumulants(model, T, v0, "x")
    w = C.IECOS_LX * np.sqrt(c2 + np.sqrt(max(c4, 0.0)))
    a_s = C.IECOS_L3 * c3 if c3 < 0 else 0.0
    b_s = C.IECOS_L3 * c3 if c3 > 0 else 0.0
    return float(x0 + c1 - w + a_s), float(x0 + c1 + w + b_s)


def terminal_level(model: HestonModel) -> float | None:
    """x_end of Eq. (19); None when the Put has no early-exercise premium (r_d(T) <= 0)."""
    rd, rf = float(model.rd(model.T)), float(model.rf(model.T))
    if rd <= 0.0:
        return None
    return 0.0 if rf <= 0.0 else float(np.log(min(1.0, rd / rf)))


def time_grid(T: float, Nt: int) -> np.ndarray:
    """Non-uniform grid t_i = T[1 - (1 - i/(Nt-1))^2], i = 0..Nt-1 (Section 9)."""
    return T * (1.0 - (1.0 - np.arange(Nt) / (Nt - 1.0)) ** 2)


def _product_weights(s: np.ndarray) -> np.ndarray:
    """Quadrature weights for int_0^{s_max} f(s) ds from nodes s_0=0 < s_1 < ...

    f is interpolated piecewise-linearly in w = sqrt(s) (exact for f = f0 + c sqrt(s), the
    behaviour of the exercise probabilities when u -> t) and integrated with ds = 2 w dw.
    """
    w = np.sqrt(s)
    wa, wb = w[:-1], w[1:]
    to_b = ((2.0 / 3.0) * (wb**3 - wa**3) - wa * (wb**2 - wa**2)) / (wb - wa)
    to_a = (wb**2 - wa**2) - to_b
    q = np.zeros_like(s)
    np.add.at(q, np.arange(len(s) - 1), to_a)
    np.add.at(q, np.arange(1, len(s)), to_b)
    return q


# ---------------------------------------------------------------------------------------------
# Cosine building blocks (Appendix B)
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Box:
    """Truncated domain and spectral grids shared by all dates."""
    ax: float
    bx: float
    av: float
    bv: float
    Nx: int
    Nv: int

    @property
    def Lx(self) -> float:
        return self.bx - self.ax

    @property
    def Lv(self) -> float:
        return self.bv - self.av

    @property
    def M(self) -> int:
        """Retained variance modes: the Lanczos taper puts the effective truncation at N_v/2."""
        return int(self.Nv * C.IECOS_LANCZOS_FRAC)

    @property
    def vnodes(self) -> np.ndarray:
        return self.av + np.arange(self.Nv) * self.Lv / (self.Nv - 1)

    @property
    def u1(self) -> np.ndarray:
        return np.arange(self.Nx) * np.pi / self.Lx

    @property
    def u2(self) -> np.ndarray:
        """Signed variance frequencies [+m pi/Lv, m=0..M-1 | -m pi/Lv], length 2M."""
        m = np.arange(self.M) * np.pi / self.Lv
        return np.concatenate([m, -m])

    def mode_weights(self) -> np.ndarray:
        """Per-column weights of the 2M branches: halved m=0, filter f_v(m) and Lanczos sigma factor.

        Branch phases e^{-+ i m pi a_v/L_v} are included.
        """
        m = np.arange(self.M)
        filt = np.exp(-C.IECOS_ALPHA_V * (m / self.Nv) ** C.IECOS_FILTER_ORDER)
        sigma = np.sinc(m / self.M)
        w = filt * sigma
        w[0] *= 0.5
        ph = np.exp(-1j * m * np.pi * self.av / self.Lv)
        return np.concatenate([w * ph, w * np.conj(ph)])


def _riccati(model: HestonModel, t: float, u: float, u1: np.ndarray, u2: np.ndarray):
    """(A, B) of the joint CF, phi = exp(i u1 x + A + B v) (Eq. 6-7); u1, u2 broadcast."""
    u1, u2 = np.broadcast_arrays(np.asarray(u1, dtype=complex), np.asarray(u2, dtype=complex))

    def coef(k: int):
        return model.kappas[k] - 1j * u1 * model.rhos[k] * model.xis[k], 0.5 * (u1**2 + 1j * u1)

    return propagate(model, t, u, coef, 1j * u2, jump_w=None, rate_u1=1j * u1)


def _g_coefficients(box: _Box, xstar: np.ndarray, rd_u: float, rf_u: float) -> tuple[np.ndarray, np.ndarray]:
    """Variance-direction cosine coefficients J(k, m) of g_k (Eq. B.7, B.10), split in the r_d and r_f parts.

    Returns Jd, Jf of shape [Nx, M] with Jd the coefficient of r_d int cos and Jf of r_f int e^x cos
    (so that J = Jd - Jf); xstar is sampled on the variance nodes (length Nv).
    """
    Lx, ax = box.Lx, box.ax
    k = np.arange(box.Nx)[None, :]
    xb = np.clip(xstar, box.ax, box.bx)[:, None]
    th = k * np.pi * (xb - ax) / Lx
    kp = np.where(k == 0, 1.0, k * np.pi)
    gd = np.where(k == 0, xb - ax, Lx / kp * np.sin(th))
    L1 = Lx / (Lx**2 + kp**2)
    gf = np.where(k == 0, np.exp(xb) - np.exp(ax),
                  L1 * (np.exp(xb) * (Lx * np.cos(th) + kp * np.sin(th)) - Lx * np.exp(ax)))
    h = box.Lv / (box.Nv - 1)
    scale = 0.5 * h * 2.0 / (Lx * box.Lv)
    Jd = rd_u * scale * dct(gd, type=1, axis=0)[: box.M].T
    Jf = rf_u * scale * dct(gf, type=1, axis=0)[: box.M].T
    half = np.ones((box.Nx, 1))
    half[0] = 0.5
    return Jd * half, Jf * half


def _european_coefficients(model: HestonModel, box: _Box, t: float, v: np.ndarray, ne: int):
    """Cosine coefficients of the European Put legs at date t (COS, payoff on [a_x, 0]).

    Returns (Pd, Pf) of shape [len(v), ne] with P_d(x, v_j) = Re sum_k e^{i k pi (x-a_x)/L_x} Pd[j, k]
    = D_d(t,T) Q^d(x_T<0) and P_f likewise = D_d(t,T) E^d[e^{x_T} 1{x_T<0}] (so P_E/K = P_d - P_f).
    """
    T, Lx, ax = model.T, box.Lx, box.ax
    w = np.arange(ne) * np.pi / Lx
    A, B = _riccati(model, t, T, w, 0.0)
    E = np.exp(A[None, :] + B[None, :] * v[:, None])
    d = min(0.0, box.bx)
    wp = np.where(w == 0, 1.0, w)
    psi = np.where(w == 0, d - ax, np.sin(w * (d - ax)) / wp)
    chi = (np.cos(w * (d - ax)) * np.exp(d) - np.exp(ax) + w * np.sin(w * (d - ax)) * np.exp(d)) / (1.0 + w**2)
    pref = float(model.Dd(t, T)) * 2.0 / Lx * np.where(w == 0, 0.5, 1.0)
    return E * (pref * psi), E * (pref * chi)


def _cos_sum(box: _Box, x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Re sum_k e^{i k pi (x_j - a_x)/L_x} coef[j, k]."""
    k = np.arange(coef.shape[1])[None, :]
    return np.real(np.exp(1j * k * np.pi * (x[:, None] - box.ax) / box.Lx) * coef).sum(axis=1)


def _anderson(G, x0: np.ndarray, lo: float, hi: float, depth: int, tol: float, maxit: int) -> np.ndarray:
    """Anderson-accelerated fixed point x = G(x) (Section 6.1), iterates clipped to [lo, hi]."""
    x = np.clip(x0, lo, hi)
    dG: list[np.ndarray] = []
    dR: list[np.ndarray] = []
    g_prev = r_prev = None
    for _ in range(maxit):
        g = G(x)
        r = g - x
        if np.max(np.abs(r)) < tol:
            return x
        if g_prev is not None:
            dG.append(g - g_prev)
            dR.append(r - r_prev)
            dG, dR = dG[-depth:], dR[-depth:]
        if dR:
            c = np.linalg.lstsq(np.stack(dR, axis=1), r, rcond=None)[0]
            x_new = g - np.stack(dG, axis=1) @ c
        else:
            x_new = g
        g_prev, r_prev = g, r
        x = np.clip(x_new, lo, hi)
    return x


def _accumulate(model: HestonModel, box: _Box, tg: np.ndarray, i: int, v: np.ndarray, cache: list):
    """Time-integrated cosine coefficients S_d, S_f [len(v), Nx] of the premium from t_i over u = t_{i+1..}.

    A + B v of the joint CF is computed once per (t_i, u_l) (independent of x); the x-dependence
    e^{i k pi x / L_x} is applied later. Returns (S_d, S_f, q0) with q0 the quadrature weight of u = t_i.
    """
    q = _product_weights(tg[i:] - tg[i])
    u1, u2 = box.u1[:, None], box.u2[None, :]
    S = np.zeros((2, len(v), box.Nx), dtype=complex)
    dv = v[1] - v[0] if len(v) > 1 else 0.0
    for l in range(i + 1, len(tg)):
        A, B = _riccati(model, tg[i], tg[l], u1, u2)
        # exp(A + B v_j) on the uniform node grid by repeated multiplication (cheaper than exp)
        E = np.empty((len(v),) + A.shape, dtype=complex)
        E[0] = np.exp(A + B * v[0])
        if len(v) > 1:
            step = np.exp(B * dv)
            for j in range(1, len(v)):
                np.multiply(E[j - 1], step, out=E[j])
        scal = q[l - i] * float(model.Dd(tg[i], tg[l]))
        S += scal * np.einsum("jkm,ckm->cjk", E, cache[l])
    Sd, Sf = S
    return Sd, Sf, q[0]


def iecos_put(model: HestonModel, S0: float, K: float, v0: float, Nt: int = C.IECOS_NT, Nx: int = C.IECOS_NX,
              Nv: int = C.IECOS_NV, truncation: str = "quantile", return_surface: bool = False) -> dict:
    """American Put by the integral-equation cosine scheme (IECOS).

    Price = European + EEP with EEP = K int_0^T D_d(0,u) J(u|x0,v0,0) du (Eq. 12). The exercise
    surface x*(t_i, v_j) on the Nv variance COS nodes and the non-uniform grid t_i is solved
    backward with the fixed point Eq. (49), terminal level Eq. (19).

    Returns dict with 'price', 'european', 'eep', 'seconds' and, if return_surface, 'surface'
    = dict(t=[Nt], v=[Nv], x_star=[Nt, Nv]).
    """
    tic = time.perf_counter()
    T, x0 = model.T, float(np.log(S0 / K))
    european = european_price(model, S0, K, v0, "put")
    x_end = terminal_level(model)
    tg = time_grid(T, Nt)
    if x_end is None:
        out = dict(price=european, european=european, eep=0.0, seconds=time.perf_counter() - tic)
        if return_surface:
            out["surface"] = dict(t=tg, v=np.array([v0]), x_star=np.full((Nt, 1), -np.inf))
        return out

    av, bv = variance_box(model, v0, T, truncation)
    ax, bx = log_price_box(model, x0, v0, T)
    box = _Box(ax=ax, bx=bx, av=av, bv=bv, Nx=Nx, Nv=Nv)
    v = box.vnodes
    modew = box.mode_weights()[None, :]
    lo = max(C.IECOS_XMIN, ax)

    X = np.empty((Nt, Nv))
    X[-1] = x_end
    cache: list = [None] * Nt

    def store(l: int) -> None:
        Jd, Jf = _g_coefficients(box, X[l], float(model.rd(tg[l])), float(model.rf(tg[l])))
        cache[l] = np.stack([np.tile(Jd, (1, 2)) * modew, np.tile(Jf, (1, 2)) * modew])

    store(Nt - 1)
    for i in range(Nt - 2, -1, -1):
        Sd, Sf, q0 = _accumulate(model, box, tg, i, v, cache)
        Pd, Pf = _european_coefficients(model, box, tg[i], v, C.IECOS_NE)
        rd_t, rf_t = float(model.rd(tg[i])), float(model.rf(tg[i]))

        def G(x: np.ndarray) -> np.ndarray:
            ex = np.exp(x)
            Ad = 0.5 * q0 * rd_t + _cos_sum(box, x, Sd)
            Af = 0.5 * q0 * rf_t * ex + _cos_sum(box, x, Sf)
            pi_d = 1.0 - Ad - _cos_sum(box, x, Pd)
            ex_pi_f = ex - Af - _cos_sum(box, x, Pf)
            return x + np.log(np.maximum(pi_d, 1e-300)) - np.log(np.maximum(ex_pi_f, 1e-300))

        X[i] = _anderson(G, X[i + 1], lo, x_end, C.IECOS_AA_DEPTH, C.IECOS_FP_TOL, C.IECOS_FP_MAXITER)
        if i > 0:
            store(i)

    if x0 <= np.interp(v0, v, X[0]):
        eep = K * (1.0 - np.exp(x0)) - european
    else:
        Sd, Sf, _ = _accumulate(model, box, tg, 0, np.array([v0]), cache)
        eep = K * float(_cos_sum(box, np.array([x0]), Sd - Sf)[0])
    out = dict(price=european + eep, european=european, eep=eep, seconds=time.perf_counter() - tic)
    if return_surface:
        out["surface"] = dict(t=tg, v=v, x_star=X)
    return out
