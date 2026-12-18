"""Transforms of the time-dependent Heston model (paper Sections 2.3-2.4, 6.1, Appendices C and E).

Two Riccati systems are propagated backward from the terminal date u to t over the pieces on which
xi, rho (and kappa) are constant; theta(t) is integrated by Gauss-Legendre on short sub-steps.

* Joint CF (Eq. 6-7):   E[exp(i u1 x_u + i u2 v_u)] = exp(i u1 x + A + B v), B(0) = i u2.
* Tilted transform (Eq. 43-44): E[exp(zeta v_u - int gamma v ds)] = exp(A + B v), B(0) = zeta,
  with a jump B -> B - i w~ Delta_k at every interior breakpoint (Appendix E).
"""
from __future__ import annotations

import numpy as np

from src.model import HestonModel

_GL_X, _GL_W = np.polynomial.legendre.leggauss(3)
_MAX_SUBSTEPS = 4000


def _riccati_step(kappa: complex, xi: float, gam: np.ndarray, B0: np.ndarray, h: float):
    """Closed-form solution of B' = -gam - kappa B + xi^2 B^2/2 over length h (Eq. 9).

    Returns B(h) and int_0^h B dtau (log continued from ln 1 = 0 on a short step, Eq. 11).
    """
    d = np.sqrt(kappa**2 + 2.0 * xi**2 * gam + 0j)
    lam_m, lam_p = (kappa - d) / xi**2, (kappa + d) / xi**2   # roots of xi^2 B^2/2 - kappa B - gam = 0
    E = np.exp(-d * h)
    a, b = B0 - lam_p, B0 - lam_m
    den = E * b - a
    B = (lam_p * E * b - a * lam_m) / den
    intB = lam_m * h - (2.0 / xi**2) * np.log(den / (b - a))
    return B, intB


def _n_substeps(kappa: complex, xi: float, gam: np.ndarray, length: float, base: int) -> int:
    """Sub-steps so that the phase of exp(-d h) stays small and principal logs are continuous."""
    d = np.sqrt(kappa**2 + 2.0 * xi**2 * gam + 0j)
    n = int(np.ceil(np.max(np.abs(d)) * length / 1.5))
    return int(min(max(base, n), _MAX_SUBSTEPS))


def propagate(model: HestonModel, t: float, u: float, coef, B0, jump_w=None, rate_u1=None, base: int = 4):
    """Propagate (A, B) backward from u to t.

    coef(k) -> (kappa_eff, gamma) for piece k; jump_w (complex array) is w~ for the Dirac shear at
    breakpoints of rho/xi; rate_u1 (complex array) multiplies int (r_d - r_f) ds in A.
    """
    B = np.array(B0, dtype=complex)
    A = np.zeros_like(B)
    inner = [e for e in model.breaks if t < e < u]
    cuts = [u] + sorted(inner, reverse=True) + [t]
    for idx in range(len(cuts) - 1):
        hi, lo = cuts[idx], cuts[idx + 1]
        k = model.piece(0.5 * (hi + lo))
        kap, gam = coef(k)
        xi = model.xis[k]
        n = _n_substeps(kap, xi, gam, hi - lo, base)
        h = (hi - lo) / n
        for j in range(n):
            s_hi = hi - j * h
            if model.b_th == 0.0:
                B_new, intB = _riccati_step(kap, xi, gam, B, h)
                A = A + model.kappa_a * model.theta(s_hi) * intB
            else:
                B_new, _ = _riccati_step(kap, xi, gam, B, h)
                acc = 0.0
                for xg, wg in zip(_GL_X, _GL_W):
                    tau = 0.5 * h * (1.0 + xg)
                    Bn, _ = _riccati_step(kap, xi, gam, B, tau)
                    acc = acc + wg * model.theta(s_hi - tau) * Bn
                A = A + model.kappa_a * 0.5 * h * acc
            if rate_u1 is not None:
                A = A + rate_u1 * (model.int_rd(s_hi - h, s_hi) - model.int_rf(s_hi - h, s_hi))
            B = B_new
        if lo > t and jump_w is not None:
            k_left = model.piece(lo - 1e-12)
            delta = model.rhos[k] / model.xis[k] - model.rhos[k_left] / model.xis[k_left]
            # calendar-time jump (rho/xi)(t_k+) - (rho/xi)(t_k-) with k the piece to the right of lo
            B = B - 1j * jump_w * delta
    return A, B


def joint_cf(model: HestonModel, t: float, u: float, u1, u2, x: float, v: float) -> np.ndarray:
    """Joint CF phi(u1, u2 | x, v, t) of (x_u, v_u), Eq. (5)-(7)."""
    u1, u2 = np.broadcast_arrays(np.asarray(u1, dtype=complex), np.asarray(u2, dtype=complex))

    def coef(k: int):
        return model.kappas[k] - 1j * u1 * model.rhos[k] * model.xis[k], 0.5 * (u1**2 + 1j * u1)

    A, B = propagate(model, t, u, coef, 1j * u2, jump_w=None, rate_u1=1j * u1)
    return np.exp(1j * u1 * x + A + B * v)


def gamma_tilt(model: HestonModel, k: int, w_tilde) -> np.ndarray:
    """gamma(s, w~) of Eq. (27) on piece k (the Dirac term is applied as a jump)."""
    r, xi, kap = model.rhos[k], model.xis[k], model.kappas[k]
    w = np.asarray(w_tilde, dtype=complex)
    return 0.5 * w**2 * (1.0 - r**2) - 1j * w * (kap * r / xi - 0.5)


def tilted_transform(model: HestonModel, t: float, u: float, w_tilde, zeta, v: float) -> np.ndarray:
    """E[exp(zeta v_u - int_t^u gamma(s, w~) v_s ds) | v_t = v] = exp(A + B v), Eq. (43)-(44)."""
    w_tilde, zeta = np.broadcast_arrays(np.asarray(w_tilde, dtype=complex), np.asarray(zeta, dtype=complex))

    def coef(k: int):
        return model.kappas[k], gamma_tilt(model, k, w_tilde)

    A, B = propagate(model, t, u, coef, zeta, jump_w=w_tilde)
    return np.exp(A + B * v)


def mu_terms(model: HestonModel, t: float, u: float, x: float, v: float) -> tuple[float, float]:
    """mu_0(u), mu_1(u) of Eq. (27): x_u = mu0 + mu1 v_u + conditionally Gaussian part."""
    k_t, k_u = model.piece(t), model.piece(u - 1e-12)
    mu1 = model.rhos[k_u] / model.xis[k_u]
    edges = [t] + sorted(e for e in model.breaks if t < e < u) + [u]
    xs, ws = np.polynomial.legendre.leggauss(8)
    corr = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = model.piece(0.5 * (lo + hi))
        s = 0.5 * (hi - lo) * xs + 0.5 * (hi + lo)
        corr += 0.5 * (hi - lo) * np.sum(ws * model.a_drift(s)) * model.rhos[k] / model.xis[k]
    mu0 = x + (model.int_rd(t, u) - model.int_rf(t, u)) - v * model.rhos[k_t] / model.xis[k_t] - corr
    return float(mu0), float(mu1)
