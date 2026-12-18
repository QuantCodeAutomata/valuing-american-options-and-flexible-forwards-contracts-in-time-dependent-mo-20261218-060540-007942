"""Variance-direction kernels of the DSINC method (paper Sections 6 and 6.1, Eq. 43-47).

The reference law p_0 is the untilted CIR transition density with coefficients frozen at the midpoint
of [t, u]; the tilted-to-reference density ratio rho(omega, y) = p^(gamma)(y) / p_0(y) is the
conditional expectation E[exp(-gamma Lambda) | v_t = v, v_u = y] of Eq. (27).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from math import comb

from scipy.special import gammainc, gammaln, ive, ndtr
from scipy.stats import ncx2

from src import config as C
from src.cf import _GL_W, _GL_X, _n_substeps, _riccati_step, gamma_tilt
from src.model import HestonModel


@dataclass(frozen=True)
class CirRef:
    """Frozen CIR coefficients dv = (a - kappa v) dt + xi sqrt(v) dW over the lag s."""
    kappa: float
    a: float
    xi: float
    s: float

    @property
    def q(self) -> float:
        return 2.0 * self.a / self.xi**2 - 1.0

    def law(self, v: float):
        """Scaled non-central chi-square of v_u given v_t = v (scipy frozen distribution)."""
        e = np.exp(-self.kappa * self.s)
        scale = self.xi**2 * (1.0 - e) / (4.0 * self.kappa)
        return ncx2(df=4.0 * self.a / self.xi**2, nc=v * e / scale, scale=scale)

    def ppf(self, v: float, alpha: np.ndarray) -> np.ndarray:
        """Quantiles F_0^{-1}(alpha).  The library quantile is used when it inverts the CDF; for low-Feller laws
        (df < 1) whose lower tail underflows it fails, and a bisection in log y on the Poisson mixture of gamma
        CDFs is used instead (values below the smallest double are returned as C.DSINC_Y_TINY)."""
        law = self.law(v)
        alpha = np.asarray(alpha, float)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y = law.ppf(alpha)
            ok = np.isfinite(y) & (y > 0) & (np.abs(law.cdf(y) - alpha) <= 1e-8 * alpha + 1e-12)
        if ok.all():
            return y
        e = np.exp(-self.kappa * self.s)
        scale = self.xi**2 * (1.0 - e) / (4.0 * self.kappa)
        h, lam = 2.0 * self.a / self.xi**2, 0.5 * v * e / scale
        k = np.arange(max(int(lam + 12.0 * np.sqrt(lam + 1.0) + 20.0), 1))
        pk = np.exp(k * np.log(lam) - lam - gammaln(k + 1.0)) if lam > 0 else (k == 0).astype(float)

        def cdf(logy: np.ndarray) -> np.ndarray:
            return pk @ gammainc(h + k[:, None], np.exp(logy)[None, :] / scale)

        lo = np.full(alpha.shape, np.log(C.DSINC_Y_TINY))
        hi = np.full(alpha.shape, np.log(scale * (lam + 200.0 + 50.0 * h)))
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            below = cdf(mid) < alpha
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return np.where(ok, y, np.exp(0.5 * (lo + hi)))

    def log_pdf(self, v: float, y: np.ndarray) -> np.ndarray:
        """Log transition density of v_u at y, evaluated in log form so that nodes in the far lower tail of a
        low-Feller law (df < 1, y ~ 1e-300) do not overflow the library density."""
        e = np.exp(-self.kappa * self.s)
        c = 2.0 * self.kappa / (self.xi**2 * (1.0 - e))
        q = self.q
        z = 2.0 * c * np.sqrt(v * e * np.asarray(y))
        bessel = np.log(ive(q, np.maximum(z, 1e-300))) + z - q * np.log(0.5 * np.maximum(z, 1e-300))
        return np.log(c) - c * (v * e + y) + q * np.log(c * np.asarray(y)) + bessel

    def pdf(self, v: float, y: np.ndarray) -> np.ndarray:
        return np.exp(self.log_pdf(v, y))

    def mean(self, v: float) -> float:
        return v * np.exp(-self.kappa * self.s) + self.a * (1.0 - np.exp(-self.kappa * self.s)) / self.kappa


def midpoint_ref(model: HestonModel, t: float, u: float) -> CirRef:
    """Reference CIR of Section 6.1 (time-dependent paragraph): coefficients at (t + u) / 2."""
    mid = 0.5 * (t + u)
    k = model.piece(mid)
    return CirRef(kappa=model.kappas[k], a=float(model.a_drift(mid)), xi=model.xis[k], s=u - t)


def _log_sinh(w: np.ndarray) -> np.ndarray:
    """log sinh(w) continued from the positive real axis, Re w > 0."""
    return w - np.log(2.0) + np.log1p(-np.exp(-2.0 * w))


def log_density_ratio(ref: CirRef, v: float, y: np.ndarray, gam: np.ndarray) -> np.ndarray:
    """log of p^(gamma)(y) / p_0(y) for complex gamma, Eq. (47) with Bessel-function continuation.

    y has shape (..., ny) and gam shape (nw, 1) broadcastable against it; closed form of the
    Girsanov-tilted CIR density, valid for kappa of either sign.
    """
    kap, xi, s, a, q = ref.kappa, ref.xi, ref.s, ref.a, ref.q
    sg = 1.0 if kap > 0 else -1.0
    d = np.sqrt(kap**2 + 2.0 * xi**2 * gam + 0j)
    w = 0.5 * d * s
    lsh = _log_sinh(w)
    e = np.exp(-kap * s)
    c = 2.0 * kap / (xi**2 * (1.0 - e))
    # c_gamma = d e^{sg d s/2} / (xi^2 sinh(d s/2)); the sign convention keeps kappa_gamma = sg d
    log_c_ratio = np.log(d) + sg * w - lsh - np.log(xi**2 * c)
    pref = (q + 1.0) * log_c_ratio
    pref = pref + (sg * d - kap) / xi**2 * (y - v - a * s)
    cg_over_d = np.exp(-lsh) / xi**2
    pref = pref - d * cg_over_d * (v * np.exp(-sg * w) + y * np.exp(sg * w)) + c * (v * e + y)
    z0 = 2.0 * c * np.sqrt(v * e * y)
    zg = 2.0 * d * np.sqrt(v * y) * np.exp(-lsh) / xi**2 * 1.0
    zg = zg * 1.0
    zg = np.where(zg.real < 0, -zg, zg)
    fg = np.log(ive(q, zg)) + np.abs(zg.real) - q * np.log(0.5 * zg + 1e-300)
    f0 = np.log(ive(q, z0 + 0j)) + np.abs(z0) - q * np.log(0.5 * z0 + 1e-300)
    return pref + np.where(v * y > 0, fg - f0, 0.0)


def reference_nodes(ref: CirRef, v: float, alpha: np.ndarray) -> np.ndarray:
    """Terminal-variance nodes y_q = F_0^{-1}(alpha_q) of the change of variables in Eq. (46)."""
    return ref.ppf(v, alpha)


def cond_var_mean_ref(ref: CirRef, v: float, y: np.ndarray) -> np.ndarray:
    """E[int_t^u v_s ds | v_t = v, v_u = y] = -d rho / d gamma at gamma = 0 (central difference)."""
    h = 1e-3 / (ref.s * (v + y + 0.25 * ref.xi**2 * ref.s))
    rp = np.exp(log_density_ratio(ref, v, y, h + 0j).real)
    rm = np.exp(log_density_ratio(ref, v, y, -h + 0j).real)
    return -(rp - rm) / (2.0 * h)


def variance_is_homogeneous(model: HestonModel, t: float, u: float) -> bool:
    """True when the variance dynamics on [t, u] are exactly the frozen CIR (no breakpoint, constant a)."""
    no_break = not any(t < e < u for e in model.breaks)
    return no_break and (model.b_th == 0.0 or model.c_th == 0.0)


def tilted_transform(model: HestonModel, t: float, u: float, w_tilde, zeta, v: float) -> np.ndarray:
    """E[exp(zeta v_u - int gamma(s, w~) v_s ds) | v_t = v] = exp(A + B v), Eq. (43)-(44), for the Laplace inversion.

    Same Riccati system as src.cf.tilted_transform, but the time-dependent drift a(s) is split as a(s_hi) + (a(s) - a(s_hi))
    on every sub-step: the constant part is integrated in closed form, so the boundary layer of B at large |zeta|
    (Bromwich abscissae of small variance nodes) does not enter the quadrature of the deviation.
    """
    w_tilde, zeta = np.broadcast_arrays(np.asarray(w_tilde, dtype=complex), np.asarray(zeta, dtype=complex))
    B, A = zeta.copy(), np.zeros_like(zeta)
    cuts = [u] + sorted((e for e in model.breaks if t < e < u), reverse=True) + [t]
    for hi, lo in zip(cuts[:-1], cuts[1:]):
        k = model.piece(0.5 * (hi + lo))
        kap, gam, xi = model.kappas[k], gamma_tilt(model, k, w_tilde), model.xis[k]
        n = _n_substeps(kap, xi, gam, hi - lo, 4)
        h = (hi - lo) / n
        for j in range(n):
            s_hi = hi - j * h
            B_new, intB = _riccati_step(kap, xi, gam, B, h)
            A = A + model.kappa_a * model.theta(s_hi) * intB
            if model.b_th != 0.0:
                dev = 0.0
                for xg, wg in zip(_GL_X, _GL_W):
                    tau = 0.5 * h * (1.0 + xg)
                    Bn, _ = _riccati_step(kap, xi, gam, B, tau)
                    dev = dev + wg * (model.theta(s_hi - tau) - model.theta(s_hi)) * Bn
                A = A + model.kappa_a * 0.5 * h * dev
            B = B_new
        if lo > t:
            k_left = model.piece(lo - 1e-12)
            B = B - 1j * w_tilde * (model.rhos[k] / model.xis[k] - model.rhos[k_left] / model.xis[k_left])
    return np.exp(A + B * v)


def reference_transform(ref: CirRef, gam: np.ndarray, zeta: np.ndarray, v: float) -> np.ndarray:
    """exp(A + B v) of the tilted frozen-CIR transform E[exp(zeta v_u - gamma int v ds)], Eq. (43) with constants."""
    gam, zeta = np.broadcast_arrays(np.asarray(gam, complex), np.asarray(zeta, complex))
    d = np.sqrt(ref.kappa**2 + 2.0 * ref.xi**2 * gam + 0j)
    n = int(min(max(4, np.ceil(np.max(np.abs(d)) * ref.s / 1.5)), 4000))
    B, A = zeta.copy(), np.zeros_like(zeta)
    for _ in range(n):
        B, intB = _riccati_step(ref.kappa, ref.xi, gam, B, ref.s / n)
        A = A + ref.a * intB
    return np.exp(A + B * v)


def terminal_ref(model: HestonModel, t: float, u: float) -> CirRef:
    """Frozen CIR with the coefficients at the right end of [t, u]: same y -> 0 exponent as the true density."""
    k = model.piece(u - 1e-12)
    return CirRef(kappa=model.kappas[k], a=float(model.a_drift(u)), xi=model.xis[k], s=u - t)


def _euler_weights() -> np.ndarray:
    """Coefficients c_j of the Euler-summed Bromwich series (Abate-Whitt): f(y) = (e^{A/2}/y) sum_j (-1)^j c_j Re F_j."""
    n, m = C.DSINC_EULER_N, C.DSINC_EULER_M
    tail = np.cumsum(np.array([comb(m, k) for k in range(m + 1)], float)[::-1])[::-1] / 2.0**m
    return np.concatenate([[0.5], np.ones(n), tail[1:]])


def euler_inversion(F, y: np.ndarray) -> np.ndarray:
    """Inverse Laplace transform of F(s) = int e^{-s y} f(y) dy at the nodes y (Bromwich line Re s = A/(2y), Euler summation).

    F maps a complex array of shape (1, nj, ny) of abscissae to an array [nw, nj, ny]; the density is complex, so
    the Bromwich terms pair F(s) with F(conj s) (the k and -k terms) instead of using Re F.  Only Re s > 0 is used, so
    the transform stays in its half plane of analyticity and keeps the singularity of f at y = 0.
    """
    c = _euler_weights()
    j = np.arange(len(c))
    s = (C.DSINC_EULER_A + 2j * np.pi * j[:, None]) / (2.0 * y[None, :])
    s = s[None, :, :]
    vals = 0.5 * (F(s) + F(np.conj(s)))
    return np.exp(0.5 * C.DSINC_EULER_A) / y[None, :] * np.einsum("j,wjy->wy", (-1.0) ** j * c, vals)


def _cheb_basis(x: np.ndarray, lo: float, hi: float, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev nodes of the first kind on [lo, hi] and the Lagrange matrix mapping node values to x."""
    k = np.arange(m)
    nodes = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos((2 * k + 1) * np.pi / (2 * m))
    wts = (-1.0) ** k * np.sin((2 * k + 1) * np.pi / (2 * m))
    diff = x[:, None] - nodes[None, :]
    hit = np.isclose(diff, 0.0, atol=1e-14 * max(hi - lo, 1.0))
    lag = wts[None, :] / np.where(hit, 1.0, diff)
    lag = lag / lag.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    lag[rows] = hit[rows].astype(float)
    return nodes, lag


def inverted_correction(model: HestonModel, t: float, u: float, v: float, y: np.ndarray, w_tilde: np.ndarray,
                        base: CirRef | None) -> np.ndarray:
    """Inverse Laplace transform (Eq. 43-44) of the time-dependent transform minus that of the frozen CIR `base`
    (full transform if base is None), as a function of y; returns [len(w_tilde), len(y)].

    The transform is smooth in omega, so it is evaluated at C.DSINC_OMEGA_CHEB Chebyshev nodes of the band and
    interpolated to the quadrature nodes.
    """
    omega = -np.asarray(w_tilde).real
    shift = 1j * np.asarray(w_tilde).imag[0]
    m = min(C.DSINC_OMEGA_CHEB, len(omega))
    if m < len(omega):
        nodes, lag = _cheb_basis(omega, float(omega.min()), float(omega.max()), m)
    else:
        nodes, lag = omega, np.eye(len(omega))
    wc = (-nodes + shift)[:, None, None]

    def F(sv: np.ndarray) -> np.ndarray:
        phi = tilted_transform(model, t, u, wc, -sv, v)
        if base is not None:
            phi = phi - reference_transform(base, gamma_tilt(model, model.piece(u - 1e-12), wc), -sv, v)
        return phi

    groups = np.array_split(np.arange(len(y)), max(1, len(y) // C.DSINC_EULER_GROUP))
    out = np.empty((len(nodes), len(y)), dtype=complex)
    for g in groups:
        out[:, g] = euler_inversion(F, y[g])
    return lag @ out


def density_ratio(model: HestonModel, t: float, u: float, v: float, y: np.ndarray, w_tilde: np.ndarray,
                  ref: CirRef, gam: np.ndarray) -> np.ndarray:
    """rho(omega, y) = p^(gamma)(y) / p_0(y) on the frequency grid (rows) and nodes y (columns).

    gam is gamma(omega) with shape [nw, 1] on the piece containing the midpoint of [t, u].  Time-dependent
    coefficients (Section 6.1): the nodes and p_0 come from the midpoint CIR; the numerator is the closed-form
    tilted CIR density with the terminal-date coefficients (same behaviour at y -> 0) plus the inverse Laplace
    transform of the transform difference. 
    """
    lp0 = ref.log_pdf(v, y)
    p0 = np.exp(lp0)
    resolved = (y >= ref.ppf(v, np.array([C.DSINC_ALPHA_FLOOR]))[0]) & (y > C.DSINC_Y_RESOLVED_MIN)
    if variance_is_homogeneous(model, t, u):
        return np.exp(log_density_ratio(ref, v, y[None, :], gam))
    ru = terminal_ref(model, t, u)
    gam_u = gamma_tilt(model, model.piece(u - 1e-12), w_tilde)[:, None]
    base = np.exp(log_density_ratio(ru, v, y[None, :], gam_u))
    lpu = ru.log_pdf(v, y)
    D = inverted_correction(model, t, u, v, y[resolved], w_tilde, ru) / np.exp(lpu[resolved])[None, :]
    return np.exp(lpu - lp0)[None, :] * (base + _freeze_low(D, resolved))


def _freeze_low(vals: np.ndarray, resolved: np.ndarray) -> np.ndarray:
    """Extend values computed on the resolved nodes to the lowest-variance nodes by the first resolved value
    (the quantities passed here are ratios to a CIR density, regular as y -> 0)."""
    out = np.empty(vals.shape[:-1] + (len(resolved),), dtype=vals.dtype)
    out[..., resolved] = vals
    out[..., ~resolved] = vals[..., :1]
    return out


def cir_moments(ref: CirRef, v: float) -> tuple[float, float]:
    """Conditional mean and standard deviation of v_u under the frozen CIR."""
    e = np.exp(-ref.kappa * ref.s)
    mean = ref.a / ref.kappa + (v - ref.a / ref.kappa) * e
    var = v * ref.xi**2 / ref.kappa * (e - e * e) + ref.a * ref.xi**2 / (2.0 * ref.kappa**2) * (1.0 - e) ** 2
    return float(mean), float(np.sqrt(var))


def standardized_nodes(ref: CirRef, v: float, Q: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes y_q = m + sd * eta_q, eta in [-R, R], and weights sd * w_q (Section 9.1, near-BS check).

    Returned weights are the quadrature weights for int dy; nodes with y <= 0 get weight zero.
    """
    m, sd = cir_moments(ref, v)
    x, w = np.polynomial.legendre.leggauss(Q)
    eta = C.DSINC_BS_ETA_RANGE * x
    y = m + sd * eta
    wts = np.where(y > 0.0, C.DSINC_BS_ETA_RANGE * w * sd, 0.0)
    return np.maximum(y, C.DSINC_Y_TINY), wts


def fourier_tilted_density(model: HestonModel, t: float, u: float, v: float, ref: CirRef, y: np.ndarray,
                           w_tilde: np.ndarray) -> np.ndarray:
    """Tilted variance density p^(gamma)(y) at the nodes y, by Fourier inversion of the transform Eq. (43)-(44)
    in the variable standardized with the mean and standard deviation of the frozen CIR; [len(w_tilde), len(y)].

    p(y) = (1 / (2 pi sd)) int Psi(i kappa / sd) exp(-i kappa (y / sd)) d kappa (trapezoid on a symmetric grid); the
    frequency dependence of Psi is interpolated from C.DSINC_OMEGA_CHEB Chebyshev nodes of the band.
    """
    m, sd = cir_moments(ref, v)
    omega = -np.asarray(w_tilde).real
    shift = 1j * np.asarray(w_tilde).imag[0]
    nc = min(C.DSINC_OMEGA_CHEB, len(omega))
    if nc < len(omega):
        nodes, lag = _cheb_basis(omega, float(omega.min()), float(omega.max()), nc)
    else:
        nodes, lag = omega, np.eye(len(omega))
    kap = np.linspace(-C.DSINC_BS_KMAX, C.DSINC_BS_KMAX, C.DSINC_BS_NK)
    h = kap[1] - kap[0]
    psi = tilted_transform(model, t, u, (-nodes + shift)[:, None], 1j * kap[None, :] / sd, v)
    psi = psi * np.exp(-1j * kap * m / sd)[None, :]
    dens = (h / (2.0 * np.pi * sd)) * psi @ np.exp(-1j * np.outer(kap, (y - m) / sd))
    return lag @ dens
