"""COS reconstruction of the CIR (variance) transition density, paper Section 4 / Eq. (21), Figure 1."""
from __future__ import annotations

from math import factorial

import numpy as np
from scipy import stats

from src import config as C


def ncx2_params(kappa: float, theta: float, xi: float, tau: float, v0: float) -> tuple[float, float, float]:
    """Noncentral chi-square representation v_tau = c * ncx2(df, nc): returns (df, nc, c)."""
    e = np.exp(-kappa * tau)
    c = xi**2 * (1.0 - e) / (4.0 * kappa)
    df = 4.0 * kappa * theta / xi**2
    nc = v0 * e / c
    return float(df), float(nc), float(c)


def cir_pdf(v: np.ndarray, df: float, nc: float, c: float) -> np.ndarray:
    """Exact transition density of v_tau at v (zero for v < 0)."""
    v = np.asarray(v, float)
    return np.where(v >= 0.0, stats.ncx2.pdf(np.maximum(v, 0.0) / c, df, nc) / c, 0.0)


def cir_cf(w: np.ndarray, df: float, nc: float, c: float) -> np.ndarray:
    """E[exp(i w v_tau)] = (1 - 2 i t)^(-df/2) exp(i t nc / (1 - 2 i t)) with t = w c (noncentral chi-square CF)."""
    z = 1j * np.asarray(w, float) * c
    return (1.0 - 2.0 * z) ** (-df / 2.0) * np.exp(z * nc / (1.0 - 2.0 * z))


def cir_cf_riccati(w: np.ndarray, kappa: float, theta: float, xi: float, tau: float, v0: float) -> np.ndarray:
    """E[exp(i w v_tau)] = exp(A + B v0) with the closed-form solution of the CIR Riccati system.

    B' = -kappa B + xi^2/2 B^2, A' = kappa theta B, B(0) = u = i w.
    """
    u = 1j * np.asarray(w, float)
    e = np.exp(-kappa * tau)
    d = 1.0 - xi**2 * u * (1.0 - e) / (2.0 * kappa)
    return np.exp(-(2.0 * kappa * theta / xi**2) * np.log(d) + u * e * v0 / d)


def cir_cumulants(df: float, nc: float, c: float, n_max: int = 4) -> np.ndarray:
    """Cumulants c_1..c_n of v_tau: c_n = c^n 2^(n-1) (n-1)! (df + n nc)."""
    return np.array([c**n * 2.0 ** (n - 1) * factorial(n - 1) * (df + n * nc) for n in range(1, n_max + 1)])


def truncation_cumulant(df: float, nc: float, c: float, l_v: float = C.EXP1_LV,
                        floor: float = C.EXP1_FLOOR) -> tuple[float, float]:
    """Eq. (21): a_v = c1 - l_v sqrt(c2 + sqrt(c4)), b_v = max(c1 + l_v sqrt(c2 + sqrt(c4)), floor)."""
    c1, c2, _, c4 = cir_cumulants(df, nc, c)
    half = l_v * np.sqrt(c2 + np.sqrt(c4))
    return float(c1 - half), float(max(c1 + half, floor))


def truncation_quantile(df: float, nc: float, c: float, eps: float = C.EXP1_QUANTILE_EPS) -> tuple[float, float]:
    """Quantile rule: (eps, 1-eps) quantiles of v_tau."""
    q = stats.ncx2.ppf([eps, 1.0 - eps], df, nc) * c
    return float(q[0]), float(q[1])


def cos_coefficients(phi, a: float, b: float, n: int) -> np.ndarray:
    """F_m = (2/L) Re{exp(-i m pi a / L) phi(m pi / L)}, m = 0..n-1, L = b - a (phi is the CF)."""
    L = b - a
    w = np.arange(n) * np.pi / L
    return 2.0 / L * np.real(np.exp(-1j * w * a) * phi(w))


def cos_reconstruct(F: np.ndarray, a: float, b: float, v: np.ndarray) -> np.ndarray:
    """p(v) ~ sum'_m F_m cos(m pi (v - a) / L) with the first term halved."""
    v = np.asarray(v, float)
    m = np.arange(len(F))
    G = F.copy()
    G[0] *= 0.5
    return np.cos(np.outer(v - a, m) * np.pi / (b - a)) @ G


def envelope_slopes(F: np.ndarray, m_lo: int, m_hi: int) -> dict:
    """Running maximum of |F_m| over dyadic blocks [2^k, 2^(k+1)) inside [m_lo, m_hi].

    Returns block edges, block maxima, per-block slope d log max / d log m between consecutive blocks
    and the least-squares log-log slope of the maxima against the geometric block centre.
    """
    ks = [k for k in range(int(np.log2(m_lo)), int(np.log2(m_hi)) + 1) if 2**k >= m_lo and 2 ** (k + 1) <= m_hi + 1]
    mx = np.array([np.max(np.abs(F[2**k:2 ** (k + 1)])) for k in ks])
    centre = np.array([2.0 ** (k + 0.5) for k in ks])
    block_slopes = np.diff(np.log(mx)) / np.diff(np.log(centre))
    fit = np.polyfit(np.log(centre), np.log(mx), 1)[0]
    return {"blocks": [(2**k, 2 ** (k + 1) - 1) for k in ks], "block_max": mx, "centre": centre,
            "block_slopes": block_slopes, "loglog_slope": float(fit)}
