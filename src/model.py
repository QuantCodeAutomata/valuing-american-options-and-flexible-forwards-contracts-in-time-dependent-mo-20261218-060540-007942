"""Time-dependent Heston model coefficients (paper Section 2.1, Eq. 1 and Eq. 52)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from src import config as C


@dataclass(frozen=True)
class HestonModel:
    """Coefficients of Eq. (1): variance drift a(t) - kappa_k v on piece k, xi_k, rho_k piecewise constant.

    theta(t) = a_th + b_th * exp(c_th * (T - t)); the variance drift constant is a(t) = kappa_a * theta(t).
    Rates follow Eq. (52): r(t) = B * exp(-C t) + A.
    """
    T: float
    kappa_a: float
    a_th: float
    b_th: float
    c_th: float
    breaks: tuple          # right endpoints t_1 < ... < t_N = T of the piecewise-constant pieces
    kappas: tuple          # mean-reversion speed on each piece
    xis: tuple
    rhos: tuple
    A_rd: float
    B_rd: float
    C_rd: float
    A_rf: float
    B_rf: float
    C_rf: float

    # ---- piecewise lookups -------------------------------------------------
    def edges(self) -> np.ndarray:
        return np.concatenate([[0.0], np.asarray(self.breaks, float)])

    def piece(self, t: float) -> int:
        """Index k with t in [t_{k-1}, t_k)."""
        k = int(np.searchsorted(np.asarray(self.breaks), t, side="right"))
        return min(k, len(self.breaks) - 1)

    def xi(self, t: float) -> float:
        return self.xis[self.piece(t)]

    def rho(self, t: float) -> float:
        return self.rhos[self.piece(t)]

    # ---- smooth coefficient curves ----------------------------------------
    def theta(self, t):
        return self.a_th + self.b_th * np.exp(self.c_th * (self.T - np.asarray(t, float)))

    def dtheta_dt(self, t):
        return -self.c_th * self.b_th * np.exp(self.c_th * (self.T - np.asarray(t, float)))

    def a_drift(self, t):
        return self.kappa_a * self.theta(t)

    @staticmethod
    def _rate(A, B, Cc, t):
        return B * np.exp(-Cc * np.asarray(t, float)) + A

    @staticmethod
    def _rate_int(A, B, Cc, t0, t1):
        t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
        if Cc == 0.0:
            return (A + B) * (t1 - t0)
        return A * (t1 - t0) + B * (np.exp(-Cc * t0) - np.exp(-Cc * t1)) / Cc

    def rd(self, t):
        return self._rate(self.A_rd, self.B_rd, self.C_rd, t)

    def rf(self, t):
        return self._rate(self.A_rf, self.B_rf, self.C_rf, t)

    def int_rd(self, t0, t1):
        return self._rate_int(self.A_rd, self.B_rd, self.C_rd, t0, t1)

    def int_rf(self, t0, t1):
        return self._rate_int(self.A_rf, self.B_rf, self.C_rf, t0, t1)

    def Dd(self, t0, t1):
        return np.exp(-self.int_rd(t0, t1))

    def Df(self, t0, t1):
        return np.exp(-self.int_rf(t0, t1))

    def is_constant(self) -> bool:
        return (self.c_th == 0.0 or self.b_th == 0.0) and self.C_rd == 0.0 and self.C_rf == 0.0 \
            and len(set(self.xis)) == 1 and len(set(self.rhos)) == 1 and len(set(self.kappas)) == 1

    def with_T(self, T: float) -> "HestonModel":
        return replace(self, T=T)


def constant_model(kappa: float, theta: float, xi: float, rho: float, rd: float, rf: float, T: float) -> HestonModel:
    """Constant-coefficient Heston model."""
    return HestonModel(T=T, kappa_a=kappa, a_th=theta, b_th=0.0, c_th=0.0, breaks=(T,), kappas=(kappa,),
                       xis=(xi,), rhos=(rho,), A_rd=rd, B_rd=0.0, C_rd=0.0, A_rf=rf, B_rf=0.0, C_rf=0.0)


def table1_model(T: float = C.T_BENCH, kappa: float = C.KAPPA_BENCH) -> HestonModel:
    """Time-inhomogeneous coefficients of Table 1 (Eq. 52)."""
    return HestonModel(T=T, kappa_a=kappa, a_th=C.A_THETA, b_th=C.B_THETA, c_th=C.C_THETA,
                       breaks=tuple(C.TABLE1_BREAKS), kappas=(kappa,) * len(C.TABLE1_BREAKS),
                       xis=tuple(C.TABLE1_XI), rhos=tuple(C.TABLE1_RHO),
                       A_rd=C.A_RD, B_rd=C.B_RD, C_rd=C.C_RD, A_rf=C.A_RF, B_rf=C.B_RF, C_rf=C.C_RF)


def homogeneous_bench_model(rho: float = C.RHO_CONST_BENCH, xi: float = C.XI_CONST_BENCH) -> HestonModel:
    """Time-homogeneous modification of Table 1 (Section 9.3): C_rd=C_rf=c_theta=0, xi_i=xi_1, rho_i=rho_1."""
    return constant_model(C.KAPPA_BENCH, C.A_THETA + C.B_THETA, xi, rho, C.A_RD + C.B_RD, C.A_RF + C.B_RF, C.T_BENCH)


def dual_model(m: HestonModel) -> HestonModel:
    """Dual coefficients of Proposition 2: (r_f, r_d, a, kappa - rho xi, xi, -rho)."""
    kappas = tuple(k - r * x for k, r, x in zip(m.kappas, m.rhos, m.xis))
    return replace(m, kappas=kappas, rhos=tuple(-r for r in m.rhos),
                   A_rd=m.A_rf, B_rd=m.B_rf, C_rd=m.C_rf, A_rf=m.A_rd, B_rf=m.B_rd, C_rf=m.C_rd)
