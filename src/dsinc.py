"""Damped-Sinc (DSINC) pricer for the early-exercise premium (paper Sections 5, 6, 6.1).

The exercise surface x*(t, v) = log(S*/K) is solved from the Volterra system Eq. (18) in the
fixed-point form Eq. (49).  Exercise-region expectations are evaluated by the collapse identity
Eq. (34)/(37): a Gauss-Legendre rule in the Nyquist band, a Gauss-Legendre rule in the terminal
variance after the change of variables alpha = F_0(y) (Eq. 46), and an exact tilted-to-reference
density ratio (Eq. 27).  Time is collocated by a degree-n polynomial in z = 2 sqrt(tau / T_ex) - 1 of
H_j = (x_end - x*)^2 at Chebyshev extrema, the time integral uses l Gauss-Legendre nodes in the angle
psi with s = tau (1 - cos psi) / 2, and the fixed point is accelerated by Anderson mixing (Section 6.1).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import beta as beta_fn, betainc
from scipy.stats import norm

from src import config as C
from src.dsinc_kernel import (CirRef, cond_var_mean_ref, density_ratio, fourier_tilted_density, log_density_ratio,
                             midpoint_ref, reference_nodes, standardized_nodes)
from src.cf import gamma_tilt, mu_terms
from src.european import european_price
from src.model import HestonModel, dual_model


# ---------------------------------------------------------------------------------------------
# Contract set-up
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Contract:
    """Put or flexible-forward geometry: window start t0, window length T_ex and terminal level x_end."""
    kind: str
    t0: float
    T_ex: float
    x_end: float


def _contract(model: HestonModel, kind: str, T1: float) -> _Contract:
    """Terminal exercise level, Eq. (19) for the Put and Eq. (4) for the FF."""
    T = model.T
    rd, rf = float(model.rd(T)), float(model.rf(T))
    if kind == "put":
        if rd <= 0.0:
            return _Contract(kind, 0.0, T, float("nan"))
        return _Contract(kind, 0.0, T, 0.0 if rf <= 0.0 else float(np.log(min(1.0, rd / rf))))
    if rf <= 0.0 or rd <= 0.0:
        raise NotImplementedError("FF terminal level needs r_d(T) > 0 and r_f(T) > 0 (zero or infinite limit)")
    return _Contract(kind, T1, T - T1, float(np.log(rd / rf)))


def default_v_nodes(model: HestonModel, v0: float, Mv: int) -> np.ndarray:
    """Variance nodes: lowest at V_NODE_MIN, highest at the 1 - V_NODE_QUANTILE quantile of v_T under the
    midpoint CIR law (Section 9.3 lists [1e-6, 2.56489] for the benchmark); uniform in sqrt(v) in between."""
    ref = midpoint_ref(model, 0.0, model.T)
    top = float(ref.law(v0).ppf(1.0 - C.V_NODE_QUANTILE))
    return np.linspace(np.sqrt(C.V_NODE_MIN), np.sqrt(top), Mv) ** 2


# ---------------------------------------------------------------------------------------------
# Surface representation: Chebyshev polynomial in time, spline in variance
# ---------------------------------------------------------------------------------------------
class _Surface:
    """Evaluate x*(t, y) from nodal log-levels X[i, j] at the n non-terminal collocation dates."""

    def __init__(self, con: _Contract, T: float, n: int, vnodes: np.ndarray, spline_var: str):
        self.con, self.T, self.n, self.vnodes = con, T, n, vnodes
        i = np.arange(n + 1)
        self.z = -np.cos(i * np.pi / n)
        self.tau = con.T_ex * ((self.z + 1.0) / 2.0) ** 2
        self.t = T - self.tau
        self.vand_inv = np.linalg.inv(np.polynomial.chebyshev.chebvander(self.z, n))
        if spline_var not in ("sqrt", "quarter"):
            raise ValueError(f"unknown spline variable {spline_var!r}")
        self.p = 0.5 if spline_var == "sqrt" else 0.25
        self.w = vnodes**self.p
        self.cs = CubicSpline(self.w, np.eye(len(vnodes)), extrapolate=True)
        self.dcs = self.cs.derivative()

    def time_matrix(self, u: np.ndarray) -> np.ndarray:
        """Rows: Lagrange weights of the n+1 collocation dates evaluated at dates u (H(-1) = 0 column included)."""
        tau = np.clip(self.T - np.asarray(u, float), 0.0, self.con.T_ex)
        zq = 2.0 * np.sqrt(tau / self.con.T_ex) - 1.0
        return np.polynomial.chebyshev.chebvander(zq, self.n) @ self.vand_inv

    def var_weights(self, y: np.ndarray) -> np.ndarray:
        """Weights [..., Mv] of the variance interpolation at y (spline in v^p, linear extrapolation in v above the top node)."""
        y = np.asarray(y, float)
        top = self.w[-1]
        wq = np.maximum(y, 0.0) ** self.p
        out = self.cs(np.minimum(wq, top))
        dxdv = self.dcs(top) * self.p * self.vnodes[-1] ** (self.p - 1.0)
        above = (y > self.vnodes[-1])[..., None]
        return np.where(above, out + (y - self.vnodes[-1])[..., None] * dxdv, out)

    def levels_at_dates(self, X: np.ndarray, u: np.ndarray) -> np.ndarray:
        """x*(u_l, v_j) for dates u [L] from X [n, Mv] (non-terminal nodes i = 1..n); shape [L, Mv]."""
        H = np.zeros((self.n + 1, len(self.vnodes)))
        H[1:] = (self.con.x_end - X) ** 2
        return self.con.x_end - np.sqrt(np.maximum(self.time_matrix(u) @ H, 0.0))


# ---------------------------------------------------------------------------------------------
# Quadrature blocks
# ---------------------------------------------------------------------------------------------
def _band_nodes(edge: float, M: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre rule on [0, edge] with M nodes (paper Eq. 37 / F.4 on the half band).

    The integrand obeys F(-omega) = conj F(omega), so (1/2pi) Re int_Omega = (1/pi) Re int_0^edge, i.e. the
    N_omega nodes of the band carry M = N_omega / 2 nodes per half band.  The factor 1/(i omega - chi) has a
    pole at distance |chi| from omega = 0, so the first panel [0, C.DSINC_PANEL0] gets a fixed share of the
    nodes and the rest is split into panels of width at most C.DSINC_PANEL_MAX.
    """
    w0 = min(C.DSINC_PANEL0, edge)
    n0 = max(M // C.DSINC_PANEL0_SHARE, 8) if edge > w0 else M
    xs, ws = np.polynomial.legendre.leggauss(n0)
    nodes, wts = [0.5 * w0 * (xs + 1.0)], [0.5 * w0 * ws]
    rest = M - n0
    if edge > w0 and rest > 0:
        npan = int(np.ceil((edge - w0) / C.DSINC_PANEL_MAX))
        counts = np.full(npan, rest // npan)
        counts[: rest - counts.sum()] += 1
        bounds = np.linspace(w0, edge, npan + 1)
        for c, lo, hi in zip(counts, bounds[:-1], bounds[1:]):
            xs, ws = np.polynomial.legendre.leggauss(int(c))
            nodes.append(0.5 * (hi - lo) * (xs + 1.0) + lo)
            wts.append(0.5 * (hi - lo) * ws)
    return np.concatenate(nodes), np.concatenate(wts)


def _time_nodes(a: float, b: float, l: int) -> tuple[np.ndarray, np.ndarray]:
    """u = a + s, s = (b-a)(1 - cos psi)/2, l Gauss-Legendre nodes in psi in [0, pi] (Section 6.1); returns u, weights du."""
    x, w = np.polynomial.legendre.leggauss(l)
    psi = 0.5 * np.pi * (x + 1.0)
    tau = b - a
    return a + 0.5 * tau * (1.0 - np.cos(psi)), 0.5 * np.pi * w * 0.5 * tau * np.sin(psi)


def _alpha_nodes(Q: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes alpha_q = F_0(y_q) and weights of the Gauss-Legendre rule of Eq. (46), after the smoothing map
    alpha = I_w(k+1, k+1) (regularized incomplete Beta, k = C.DSINC_ALPHA_SMOOTH) that tames the endpoint
    behaviour of y(alpha) at alpha -> 0 and 1."""
    k = C.DSINC_ALPHA_SMOOTH
    x, wg = np.polynomial.legendre.leggauss(Q)
    w = 0.5 * (x + 1.0)
    return betainc(k + 1, k + 1, w), 0.5 * wg * (w * (1.0 - w)) ** k / beta_fn(k + 1, k + 1)


@dataclass
class _Block:
    """Tabulated transforms for one conditioning date t and a list of conditioning variances.

    C[j, l, m, q] = nu_q rho(omega_jlm, y_jlq) on the band node omega_jlm; mshift[j, l, q] is the
    iteration-independent mean shift of x_u - x.
    """
    t: float
    u: np.ndarray            # [L] quadrature dates (last one may be the terminal date)
    wd: np.ndarray           # [L] time weights times D_d(t, u) r_d(u)
    wf: np.ndarray           # [L] time weights times D_d(t, u) r_f(u)
    y: np.ndarray            # [J, L, Q]
    mshift: np.ndarray       # [J, L, Q]
    Cmat: np.ndarray         # [J, L, M, Q]
    om: np.ndarray           # [J, L, M] positive band nodes
    pay_d: np.ndarray        # [J, L, M] weights with the payoff transform 1/(i omega - chi)
    pay_f: np.ndarray        # [J, L, M] weights with the payoff transform 1/(1 + i omega - chi)
    direct: np.ndarray       # [J, L, Q] weights of nodes treated by the Gaussian formula (zero if unused)
    gauss: tuple             # (mean, sd) of x_u - x for direct nodes
    W: np.ndarray            # [J, L, Q, Mv] variance-interpolation weights
    Ltime: np.ndarray        # [L, n+1] time-interpolation weights


class _Engine:
    """Holds the settings shared by all blocks and evaluates exercise-region expectations."""

    def __init__(self, model: HestonModel, con: _Contract, vnodes: np.ndarray, n: int, l: int, ny: int,
                 Nomega: int, omega_N: float, chi: float, spline_var: str, cond_var_mean: bool, near_bs: bool):
        self.model, self.con, self.n, self.l, self.ny, self.chi = model, con, n, l, ny, chi
        self.surf = _Surface(con, model.T, n, vnodes, spline_var)
        self.M = Nomega // 2
        self.omega_N = omega_N
        self.cond_var_mean, self.near_bs, self.spline_var = cond_var_mean, near_bs, spline_var
        self.probe = np.geomspace(1.0, omega_N, C.DSINC_BAND_PROBES)

    def _band_edge(self, ref: CirRef, k_mid: int, vj: float, yq: np.ndarray) -> float:
        """Half-width of the retained band: where |rho(omega, y)| / |omega| drops below C.DSINC_BAND_TOL, capped at omega_N.

        Beyond that point the conditional CF has decayed (Section 6, 'omega_max chosen past the decay of the
        conditional CF'), so nodes there carry no weight; the cap is the Nyquist limit pi / dx.
        """
        gam = gamma_tilt(self.model, k_mid, -self.probe - 1j * self.chi)[:, None]
        mag = np.abs(np.exp(log_density_ratio(ref, vj, yq[None, :], gam))).max(axis=1) / self.probe
        above = np.nonzero(mag >= C.DSINC_BAND_TOL)[0]
        if len(above) == 0:
            return float(self.probe[0])
        return float(self.probe[min(above[-1] + 1, len(self.probe) - 1)])

    def block(self, t: float, v_cond: np.ndarray, u: np.ndarray, du: np.ndarray, terminal: bool) -> _Block:
        """Precompute everything that does not depend on the current exercise surface."""
        model, Q, M = self.model, self.ny, self.M
        alpha, nu = _alpha_nodes(Q)
        J, L = len(v_cond), len(u)
        y = np.empty((J, L, Q))
        msh = np.empty((J, L, Q))
        Cmat = np.empty((J, L, M, Q), dtype=complex)
        om = np.empty((J, L, M))
        pay_d = np.empty((J, L, M), dtype=complex)
        pay_f = np.empty((J, L, M), dtype=complex)
        direct = np.zeros((J, L, Q))
        gauss_mean = np.zeros((J, L, Q))
        gauss_sd = np.ones((J, L, Q))
        for l_idx, ul in enumerate(u):
            ref = midpoint_ref(model, t, ul)
            k_mid = model.piece(0.5 * (t + ul))
            for j, vj in enumerate(v_cond):
                if self.near_bs:
                    yq, nu_q = standardized_nodes(ref, vj, Q)
                else:
                    yq, nu_q = reference_nodes(ref, vj, alpha), nu
                mu0, mu1 = mu_terms(model, t, ul, 0.0, vj)
                y[j, l_idx], msh[j, l_idx] = yq, mu0 + mu1 * yq
                edge = self.omega_N if self.near_bs else self._band_edge(ref, k_mid, vj, yq)
                w_, gw = _band_nodes(edge, M)
                om[j, l_idx] = w_
                pay_d[j, l_idx] = gw / (np.pi * (1j * w_ - self.chi))
                pay_f[j, l_idx] = gw / (np.pi * (1j * w_ - self.chi + 1.0))
                wt = -w_ - 1j * self.chi
                if self.near_bs:
                    Cmat[j, l_idx] = nu_q[None, :] * fourier_tilted_density(model, t, ul, vj, ref, yq, wt)
                else:
                    Cmat[j, l_idx] = nu_q[None, :] * density_ratio(model, t, ul, vj, yq, wt, ref,
                                                                   gamma_tilt(model, k_mid, wt)[:, None])
                if self.cond_var_mean:
                    lam = cond_var_mean_ref(ref, vj, yq)
                    rho_k, xi_k, kap_k = model.rhos[k_mid], model.xis[k_mid], model.kappas[k_mid]
                    sd = np.sqrt(np.maximum((1.0 - rho_k**2) * lam, 1e-300))
                    use = edge * sd < C.DSINC_DIRECT_SD_MIN
                    direct[j, l_idx] = np.where(use, nu, 0.0)
                    gauss_mean[j, l_idx] = msh[j, l_idx] + lam * (rho_k * kap_k / xi_k - 0.5)
                    gauss_sd[j, l_idx] = sd
                    Cmat[j, l_idx][:, use] = 0.0
        D = np.array([float(model.Dd(t, ul)) for ul in u])
        wd = du * D * np.asarray(model.rd(u), float)
        wf = du * D * np.asarray(model.rf(u), float)
        if terminal:
            wd[-1], wf[-1] = D[-1], D[-1]
        W = self.surf.var_weights(y)
        return _Block(t, u, wd, wf, y, msh, Cmat, om, pay_d, pay_f, direct, (gauss_mean, gauss_sd), W,
                      self.surf.time_matrix(u))

    def expectations(self, b: _Block, X: np.ndarray, xc: np.ndarray, terminal: bool) -> tuple[np.ndarray, np.ndarray]:
        """Q^d(x_u in exercise region) and E[e^{x_u - x} 1{exercise}] for all (j, l): arrays [J, L]."""
        xs = self.surf.levels_at_dates(X, b.u)
        Kb = np.einsum("jlqk,lk->jlq", b.W, xs)
        if terminal:
            Kb[:, -1, :] = 0.0
        rel = Kb - xc[:, None, None] - b.mshift
        E = np.exp((1j * b.om[..., None] - self.chi) * rel[:, :, None, :]) * b.Cmat
        qd = np.real(np.einsum("jlmq,jlm->jl", E, b.pay_d))
        ef = np.exp(Kb - xc[:, None, None])
        qf = np.real(np.einsum("jlmq,jlq,jlm->jl", E, ef, b.pay_f))
        if self.cond_var_mean:
            mean, sd = b.gauss
            z = (rel + b.mshift - mean) / sd
            qd += np.sum(b.direct * ndtr_(z), axis=2)
            qf += np.sum(b.direct * np.exp(mean + 0.5 * sd**2) * ndtr_((rel + b.mshift - mean - sd**2) / sd), axis=2)
        return qd, qf


def ndtr_(z: np.ndarray) -> np.ndarray:
    return norm.cdf(z)


# ---------------------------------------------------------------------------------------------
# Fixed point for the exercise surface (Section 6.1)
# ---------------------------------------------------------------------------------------------
def _anderson(G, x0: np.ndarray, lo: float, hi: float, depth: int, tol: float, maxit: int):
    """Anderson acceleration X_{k+1} = G_k - dG c_k, c_k = argmin ||R_k - dR c||, X_1 = G_0; iterates clipped to [lo, hi].

    Returns (X, iterations, sup-norm residual); when the tolerance is not reached within maxit iterations the
    iterate with the smallest residual is returned.
    """
    x = np.clip(x0, lo, hi)
    dG: list[np.ndarray] = []
    dR: list[np.ndarray] = []
    g_prev = r_prev = None
    best = (np.inf, x)
    for k in range(maxit):
        g = np.clip(G(x), lo, hi)
        r = g - x
        res = float(np.max(np.abs(r)))
        if res < tol:
            return x, k, res
        if res < best[0]:
            best = (res, x)
        if g_prev is not None:
            dG, dR = (dG + [g - g_prev])[-depth:], (dR + [r - r_prev])[-depth:]
            c = np.linalg.lstsq(np.stack(dR, axis=1), r, rcond=None)[0]
            x_new = g - np.stack(dG, axis=1) @ c
        else:
            x_new = g
        g_prev, r_prev = g, r
        x = np.clip(x_new, lo, hi)
    return best[1], maxit, best[0]


def _initial_surface(eng: _Engine) -> np.ndarray:
    """Starting guess x_end - 0.6 sqrt(tau (v + 0.02)) (not specified in the paper), clipped to [X_MIN, x_end]."""
    tau = eng.surf.tau[1:, None]
    v = eng.surf.vnodes[None, :]
    return np.clip(eng.con.x_end - 0.6 * np.sqrt(tau * (v + 0.02)), C.X_MIN, eng.con.x_end)


def _solve_surface(eng: _Engine, verbose: bool = False, coarse: bool = True):
    """Solve Eq. (49) on the n non-terminal collocation dates x Mv variance nodes.

    The starting surface X_0 is the interpolation (in sqrt(tau), through the Chebyshev representation) of a coarse
    solution, Section 6.1; the coarse solve uses C.DSINC_COARSE settings and the crude guess of _initial_surface.
    """
    model, con, n = eng.model, eng.con, eng.n
    put = con.kind == "put"
    x_init = _initial_surface(eng)
    if coarse:
        n_c, l_c, ny_c, om_c = C.DSINC_COARSE
        ce = _Engine(model, con, eng.surf.vnodes, min(n_c, n), min(l_c, eng.l), min(ny_c, eng.ny), min(om_c, 2 * eng.M),
                     eng.omega_N, eng.chi, eng.spline_var, eng.cond_var_mean, eng.near_bs)
        Xc, _, _ = _solve_surface(ce, verbose, coarse=False)
        x_init = ce.surf.levels_at_dates(Xc, eng.surf.t[1:])
    blocks = []
    for t in eng.surf.t[1:]:
        u, du = _time_nodes(t, model.T, eng.l)
        if put:
            u, du = np.append(u, model.T), np.append(du, 0.0)
        blocks.append(eng.block(float(t), eng.surf.vnodes, u, du, terminal=put))
    const_d = np.array([float(model.Dd(t, model.T)) for t in eng.surf.t[1:]])
    const_f = np.array([float(model.Df(t, model.T)) for t in eng.surf.t[1:]])
    shape = (n, len(eng.surf.vnodes))

    def G(xflat: np.ndarray) -> np.ndarray:
        X = xflat.reshape(shape)
        out = np.empty(shape)
        for i, b in enumerate(blocks):
            qd, qf = eng.expectations(b, X, X[i], put)
            a_d, a_f = qd @ b.wd, qf @ b.wf
            if not put:
                a_d, a_f = a_d + const_d[i], a_f + const_f[i]
            out[i] = np.log(np.maximum(1.0 - a_d, 1e-300)) - np.log(np.maximum(1.0 - a_f, 1e-300))
        return out.ravel()

    x, its, res = _anderson(G, x_init.ravel(), C.X_MIN, con.x_end, C.ANDERSON_DEPTH, C.FP_TOL, C.FP_MAXITER)
    return x.reshape(shape), its, res


def _premium(eng: _Engine, X: np.ndarray, x0: float, v0: float, K: float) -> float:
    """EEP = K int D_d(0, u) J(u | x0, v0, 0) du over the exercise window, Eq. (12)/(14)."""
    con = eng.con
    u, du = _time_nodes(con.t0, eng.model.T, max(eng.l, C.DSINC_L_FINAL))
    b = eng.block(0.0, np.array([v0]), u, du, terminal=False)
    qd, qf = eng.expectations(b, X, np.array([x0]), False)
    return float(K * (qd[0] @ b.wd - np.exp(x0) * (qf[0] @ b.wf)))


def dsinc_price(model: HestonModel, S0: float, K: float, v0: float, payoff: str = "put", T1: float = 0.0,
                n: int = C.DSINC_N, l: int = C.DSINC_L, Mv: int = C.DSINC_MV, ny: int = C.DSINC_NY,
                Nomega: int = C.DSINC_NOMEGA, v_nodes: np.ndarray | None = None, spline_var: str = "sqrt",
                cond_var_mean: bool = False, near_bs: bool = False, return_surface: bool = False) -> dict:
    """Early-exercise value by DSINC.

    payoff 'put' = American Put (K - S)^+, 'call' = American Call (S - K)^+ (priced as the Put of the dual
    model, Proposition 2 / Eq. 51, with spot K and strike S0), 'ff' = FX flexible forward K - S with EEP over
    [T1, T] and mandatory delivery.  n: Chebyshev degree in time; l: Gauss-Legendre nodes in the angle psi of the
    time integral (Section 6.1); Mv: variance nodes of the surface; ny: terminal-variance quadrature nodes;
    Nomega: Gauss-Legendre nodes on the Nyquist band [-omega_N, omega_N] (omega_N = C.DSINC_OMEGA_N).

    Returns dict with 'price', 'european', 'eep', 'seconds', 'iterations', 'residual' and, if return_surface,
    'surface' = dict(t, v, x_star, S_star) and 'spline' = callable (t, v) -> S_star.
    """
    tic = time.perf_counter()
    if payoff == "call":
        out = dsinc_price(dual_model(model), K, S0, v0, "put", 0.0, n, l, Mv, ny, Nomega, v_nodes, spline_var,
                          cond_var_mean, near_bs, return_surface)
        out["dual"] = True
        return out
    if payoff not in ("put", "ff"):
        raise ValueError(f"unknown payoff {payoff!r}")
    T = model.T
    x0 = float(np.log(S0 / K))
    if payoff == "put":
        european = european_price(model, S0, K, v0, "put")
    else:
        european = float(K * model.Dd(0.0, T) - S0 * model.Df(0.0, T))
    con = _contract(model, payoff, T1)
    if payoff == "put" and not np.isfinite(con.x_end):
        return dict(price=european, european=european, eep=0.0, seconds=time.perf_counter() - tic, iterations=0, residual=0.0)
    vn = default_v_nodes(model, v0, Mv) if v_nodes is None else np.asarray(v_nodes, float)
    eng = _Engine(model, con, vn, n, l, ny, Nomega, C.DSINC_OMEGA_N, C.DSINC_CHI, spline_var, cond_var_mean, near_bs)
    X, its, res = _solve_surface(eng)
    eep = _premium(eng, X, x0, v0, K)
    out = dict(price=european + eep, european=european, eep=eep, seconds=time.perf_counter() - tic,
               iterations=its, residual=res)
    if return_surface:
        out.update(_surface_output(eng, X, K))
    return out


def _surface_output(eng: _Engine, X: np.ndarray, K: float) -> dict:
    """Surface at the collocation dates (increasing calendar time, terminal row x_end last) and an interpolant."""
    s = eng.surf
    Xfull = np.vstack([X[::-1], np.full((1, X.shape[1]), eng.con.x_end)])
    t = np.concatenate([s.t[1:][::-1], [s.T]])

    def spline(tq, vq):
        tq, vq = np.broadcast_arrays(np.asarray(tq, float), np.asarray(vq, float))
        flat_t, flat_v = tq.ravel(), vq.ravel()
        out = np.empty(flat_t.shape)
        for k in range(len(flat_t)):
            xs = s.levels_at_dates(X, np.array([flat_t[k]]))[0]
            out[k] = K * np.exp(s.var_weights(flat_v[k]) @ xs)
        return out.reshape(tq.shape)

    return dict(surface=dict(t=t, v=s.vnodes, x_star=Xfull, S_star=K * np.exp(Xfull)), spline=spline)


# ---------------------------------------------------------------------------------------------
# Exercise probability over a short lag (Section 9.1)
# ---------------------------------------------------------------------------------------------
def _surface_levels(surface: dict, K: float):
    """Callable (t, v) -> x* = log(S*/K) from the output of dsinc_price(return_surface=True) (or its 'surface' entry)."""
    if "spline" in surface:
        return lambda t, v: np.log(surface["spline"](t, v) / K)
    s = surface.get("surface", surface)
    tt, vv, X = np.asarray(s["t"], float), np.asarray(s["v"], float), np.asarray(s["x_star"], float)
    cs = [CubicSpline(np.sqrt(vv), X[i], extrapolate=True) for i in range(len(tt))]
    return lambda t, v: float(np.interp(t, tt, [c(np.sqrt(max(v, 0.0))) for c in cs]))


def exercise_probability_short_lag(model: HestonModel, K: float, surface, t: float, v: float, u: float,
                                   method: str = "fourier", Nomega: int = C.DSINC_NOMEGA, ny: int = C.DSINC_NY,
                                   omega_N: float | None = None) -> float:
    """Q(x_u <= x*(u, v_u) | v_t = v, x_t = x*(t, v)) for a boundary state, Section 9.1 diagnostic.

    'fourier': damped-Sinc quadrature on the band [-omega_N, omega_N] (default C.DSINC_OMEGA_N), the truncation
    of which is the error source of Section 9.1; 'direct': the same conditional law without frequency
    truncation, i.e. the band edge is only limited by the decay of the conditional CF (equivalent to integrating
    the conditional Gaussian law of x_u over the conditional law of the integrated variance).
    """
    if method not in ("fourier", "direct"):
        raise ValueError(f"unknown method {method!r}")
    lev = _surface_levels(surface, K)
    chi = C.DSINC_CHI
    x_t = float(lev(t, v))
    ref = midpoint_ref(model, t, u)
    k_mid = model.piece(0.5 * (t + u))
    alpha, nu = _alpha_nodes(ny)
    yq = reference_nodes(ref, v, alpha)
    mu0, mu1 = mu_terms(model, t, u, 0.0, v)
    cap = (C.DSINC_OMEGA_N if omega_N is None else omega_N) if method == "fourier" else C.DSINC_DIRECT_OMEGA_MAX
    probe = np.geomspace(1.0, cap, C.DSINC_BAND_PROBES)
    gam = gamma_tilt(model, k_mid, -probe - 1j * chi)[:, None]
    mag = np.abs(np.exp(log_density_ratio(ref, v, yq[None, :], gam))).max(axis=1) / probe
    above = np.nonzero(mag >= C.DSINC_BAND_TOL)[0]
    edge = float(probe[0]) if len(above) == 0 else float(probe[min(above[-1] + 1, len(probe) - 1)])
    M = Nomega // 2 if method == "fourier" else C.DSINC_DIRECT_NODES
    w, gw = _band_nodes(edge, M)
    rho = density_ratio(model, t, u, v, yq, -w - 1j * chi, ref, gamma_tilt(model, k_mid, -w - 1j * chi)[:, None])
    Kb = np.array([float(lev(u, y)) for y in yq])
    rel = Kb - x_t - (mu0 + mu1 * yq)
    E = np.exp((1j * w[:, None] - chi) * rel[None, :]) * rho * nu[None, :]
    return float(np.real(np.sum(E.sum(axis=1) * gw / (np.pi * (1j * w - chi)))))
