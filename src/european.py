"""European prices from the marginal CF by the COS method (Fang-Oosterlee), paper Section 3 / Eq. (12), (13)."""
from __future__ import annotations

import numpy as np

from src.cf import joint_cf
from src.model import HestonModel


def _cumulants(model: HestonModel, T: float, v0: float) -> tuple[float, float]:
    """Mean and standard deviation of x_T from the marginal CF (finite differences of log CF)."""
    h = 2e-3
    u = np.array([-h, 0.0, h])
    lphi = np.log(joint_cf(model, 0.0, T, u, 0.0, 0.0, v0))
    c1 = ((lphi[2] - lphi[0]) / (2 * h) / 1j).real
    c2 = (-(lphi[2] - 2 * lphi[1] + lphi[0]) / h**2).real
    return float(c1), float(np.sqrt(max(c2, 1e-12)))


def european_price(model: HestonModel, S0: float, K: float, v0: float, kind: str = "put",
                   N: int = 400, L: float = 14.0) -> float:
    """European Put/Call price under the (time-dependent) Heston model by the COS method.

    kind: 'put' or 'call'. The marginal CF is Eq. (6) with u2 = 0.
    """
    assert kind in ("put", "call")
    T = model.T
    x0 = np.log(S0 / K)
    c1, sd = _cumulants(model, T, v0)
    a, b = c1 + x0 - L * sd, c1 + x0 + L * sd
    a, b = min(a, -1e-3), max(b, 1e-3)
    Lx = b - a
    k = np.arange(N)
    w = k * np.pi / Lx
    phi = joint_cf(model, 0.0, T, w, 0.0, x0, v0)
    # payoff coefficients: chi_k = int e^y cos, psi_k = int cos on [c, d]
    def chi(c, d):
        return (np.cos(w * (d - a)) * np.exp(d) - np.cos(w * (c - a)) * np.exp(c)
                + w * (np.sin(w * (d - a)) * np.exp(d) - np.sin(w * (c - a)) * np.exp(c))) / (1 + w**2)

    def psi(c, d):
        out = np.empty(N)
        out[0] = d - c
        out[1:] = (np.sin(w[1:] * (d - a)) - np.sin(w[1:] * (c - a))) / w[1:]
        return out

    if kind == "put":
        Vk = 2.0 / Lx * K * (psi(a, 0.0) - chi(a, 0.0))
    else:
        Vk = 2.0 / Lx * K * (chi(0.0, b) - psi(0.0, b))
    terms = np.real(phi * np.exp(-1j * w * a)) * Vk
    terms[0] *= 0.5
    return float(model.Dd(0.0, T) * terms.sum())
