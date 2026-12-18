"""Experiment parameters. Each variable: meaning, unit, source."""

# ---- Table 1 (Section 9): time-dependent Heston coefficients, Eq. (52) ----
A_THETA = 0.4            # a_theta in theta(t)=b e^{c(T-t)}+a (Table 1)
B_THETA = 0.2            # b_theta (Table 1)
C_THETA = -5.0           # c_theta (Table 1)
A_RD = 0.02              # A_rd in r_d(t)=B e^{-C t}+A (Table 1)
B_RD = 0.01              # B_rd (Table 1)
C_RD = -1.0              # C_rd (Table 1)
A_RF = 0.015             # A_rf (Table 1)
B_RF = 0.01              # B_rf (Table 1)
C_RF = -0.5              # C_rf (Table 1)
KAPPA_BENCH = 0.5        # mean reversion speed (Table 1)
V0_BENCH = 0.5           # initial variance (Table 1)
T_BENCH = 0.25           # maturity in years (Table 1)
T1_FF = 1.0 / 12.0       # start of FF delivery window (Table 1)
TABLE1_BREAKS = (1.0 / 12.0, 2.0 / 12.0, 0.25)   # t_i (Table 1)
TABLE1_XI = (0.80, 0.70, 0.60)                   # xi_i (Table 1)
TABLE1_RHO = (-0.40, -0.45, -0.50)               # rho_i (Table 1)
XI_CONST_BENCH = 0.80    # xi_1 of Table 1, used for the time-homogeneous modification (xi_i = xi_1)
RHO_CONST_BENCH = -0.40  # rho_1 of Table 1 (time-homogeneous modification)
S0_BENCH = 100.0         # spot (Section 9.1)
K_BENCH = 100.0          # strike (Section 9.1)

# ---- DSINC standard settings (Table 3) ----
DSINC_N = 5              # polynomial degree in time collocation
DSINC_L = 6              # Gauss-Legendre nodes for the time integral
DSINC_NY = 40            # terminal-variance quadrature nodes
DSINC_MV = 12            # variance nodes of the surface
DSINC_NOMEGA = 600       # frequency nodes of the Nyquist band; used as N_omega/2 composite Gauss-Legendre nodes on [0, omega_N] by conjugate symmetry
DSINC_OMEGA_N = 400.0    # half-width omega_N = pi/dx of the Nyquist band Omega (Section 9.1 uses 400 for the short-lag check; standard value not specified in the paper)
DSINC_BAND_TOL = 1e-9    # per-node band cut: |Psi/Psi_0| / omega below this ends the band (not specified in the paper)
DSINC_BAND_PROBES = 48   # geometric probe frequencies used to locate the band cut (not specified in the paper)
DSINC_ALPHA_SMOOTH = 4   # order k of the Beta smoothing map of the Gauss-Legendre rule in alpha = F_0(y) (not in the paper; 0 = plain rule)
DSINC_PANEL0 = 2.0       # width of the first frequency panel next to the payoff pole at omega = i chi (not specified in the paper)
DSINC_PANEL0_SHARE = 6   # the first panel gets N_omega / (2 SHARE) nodes (not specified in the paper)
DSINC_PANEL_MAX = 40.0   # maximum width of the remaining frequency panels (not specified in the paper)
DSINC_L_FINAL = 24       # time nodes of the single final premium integral at (x0, v0) (cheap, one conditioning state; not specified in the paper)
DSINC_EULER_A = 18.4     # Bromwich-line offset A (discretization error ~ e^{-A}) of the Euler inversion of the variance transform (not specified in the paper)
DSINC_EULER_N = 20       # plain terms of the Euler-summed series (not specified in the paper)
DSINC_EULER_M = 12       # Euler averaging order (not specified in the paper)
DSINC_OMEGA_CHEB = 24    # Chebyshev nodes in omega at which the inverted transform difference is evaluated (not specified in the paper)
DSINC_ALPHA_FLOOR = 1e-7  # nodes with reference CDF below this are not inverted; the transform-difference ratio is frozen there (not specified in the paper)
DSINC_EULER_GROUP = 5    # variance nodes per Euler-inversion batch (each batch uses its own Riccati sub-step count; numerical choice)
DSINC_DIRECT_OMEGA_MAX = 1.0e4   # frequency cap of the untruncated ('direct') short-lag exercise probability (not specified in the paper)
DSINC_DIRECT_NODES = 4000        # half-band nodes of the untruncated short-lag exercise probability (not specified in the paper)
DSINC_Y_TINY = 1e-300    # smallest variance node returned by the low-Feller quantile bisection (numerical choice)
DSINC_Y_RESOLVED_MIN = 1e-9   # nodes below this variance are not Laplace-inverted, value frozen from the first resolved node (not specified in the paper)
DSINC_COARSE = (2, 3, 16, 200)   # (n, l, n_y, N_omega) of the coarse solve providing X_0 (Section 6.1; values not specified in the paper)
DSINC_BS_ETA_RANGE = 9.0     # half-range of the standardized terminal variance, near-BS check (Section 9.1)
DSINC_BS_KMAX = 14.0         # half-width of the standardized Fourier grid of the tilted density (not specified in the paper)
DSINC_BS_NK = 561            # nodes of that Fourier grid (not specified in the paper)
DSINC_CHI = -1.0         # damping factor (Remark 1)
DSINC_DIRECT_SD_MIN = 6.0   # cond_var_mean: nodes with omega_N * sd(x_u | endpoints) below this use the Gaussian formula (not specified in the paper)
ANDERSON_DEPTH = 4       # Anderson acceleration depth (Section 6.1)
FP_TOL = 1e-6            # sup-norm tolerance of the fixed point (Section 6.1)
FP_MAXITER = 40          # maximum fixed-point iterations (Section 6.1)
X_MIN = -8.0             # lower clip of log-exercise levels (Section 6.1)
V_NODE_MIN = 1e-6        # lowest variance node (Section 9.1)
V_NODE_QUANTILE = 1e-6   # upper variance node at the 1-q CIR quantile (not specified in the paper)

# ---- IECOS ----
IECOS_NT = 51            # non-uniform time grid points (Section 9)
IECOS_NX = 64            # cosine terms in log-price (Section 9.1)
IECOS_NV = 64            # cosine terms in variance (Section 9.1)
IECOS_EPS = 1e-6         # quantile level for variance truncation (Section 4.1)
IECOS_FILTER_ORDER = 4   # order of the exponential frequency filter
IECOS_ALPHA_V = 36.841361487904734   # -log(1e-16), filter strength
IECOS_LX = 10.0          # l_x log-price truncation multiplier of Eq. (22); paper states 20 but with our cumulants and N_x=64 that under-resolves short lags (EEP +8%); 10 reproduces the paper's prices
IECOS_L3 = 0.5           # l_3 Lord-Kahl skew shift multiplier on the third log-price cumulant (Eq. 22)
IECOS_LV = 12.0          # l_v variance truncation multiplier for the cumulant rule, in [12,15] (Eq. 21)
IECOS_VFLOOR = 0.5       # floor on the upper variance bound b_v of the cumulant rule (Eq. 21)
IECOS_NE = 256           # cosine terms of the European leg inside the boundary equation (not specified in the paper)
IECOS_AA_DEPTH = 4       # Anderson depth of the per-date fixed point (Section 6.1)
IECOS_FP_TOL = 1e-10     # sup-norm tolerance of the per-date fixed point on log-levels (paper: 1e-6; tighter here)
IECOS_FP_MAXITER = 60    # max fixed-point iterations per date (paper: 40 for the global system)
IECOS_XMIN = -8.0        # lower clip of log-exercise levels (Section 6.1)
IECOS_LANCZOS_FRAC = 1.0  # sigma_m = sinc(m/(FRAC N_v)), zero at FRAC*N_v (Section 4.1: 'hit zero at N_v'); 0.5 (cut at N_v/2) is ~3x less accurate
IECOS_CUM_H = 0.1        # finite-difference step of the cumulant stencils in units of 1/std (numerical choice)

# ---- FD reference (Appendix J) ----
FD_GRID_1 = (100, 50, 120)   # (N_S, N_V, N_t) coarsest grid
FD_NREF = 3                  # number of nested grids
FD_RANNACHER_STEPS = 4       # implicit Euler half-steps
FD_DC_TOL = 1e-13            # relative tolerance of defect correction (paper Appendix J)
FD_DC_MAXIT = 30             # maximum defect-correction iterations (not specified in the paper)
FD_SMAX_MIN_FACTOR = 4.0     # minimum S_max / max(S0,K), dimensionless (not specified in the paper)
FD_SMAX_NSD = 5.0            # S_max/max(S0,K) >= exp(NSD*sqrt(vbar*T)) (not specified in the paper)
FD_VMAX_NSD = 6.0            # V_max = vbar + NSD*xi_max*sqrt(vbar*min(T,1)) (not specified in the paper)
FD_CS_FRAC = 0.2             # sinh stretching c_S = FRAC*K, spot units (not specified in the paper)
FD_CV_FRAC = 0.1             # sinh stretching c_v = FRAC*V_max, variance units (not specified in the paper)
FD_EX_TOL = 1e-10            # tolerance U-G for flagging the exercise region, relative to max|G| (not specified)
FD_RICHARDSON_P_RANGE = (1.0, 3.0)   # admissible observed order (paper Appendix J)
FD_RICHARDSON_P_DEFAULT = 2.0        # order used outside the range (paper Appendix J)

# ---- Experiment 1 (Section 4, Figure 1) ----
EXP1_TAU = 0.25
EXP1_LOW_KAPPA, EXP1_LOW_THETA, EXP1_LOW_XI, EXP1_LOW_V0 = 0.5, 0.05, 0.8, 0.05   # Fe=0.078
EXP1_HIGH_KAPPA, EXP1_HIGH_THETA, EXP1_HIGH_XI, EXP1_HIGH_V0 = 2.0, 0.09, 0.3, 0.09  # Fe=4
EXP1_NV = 64             # COS terms (Section 4)
EXP1_LV = 12.0           # cumulant truncation multiplier l_v in [12,15] (Eq. 21)
EXP1_FLOOR = 0.5         # floor on b_v (Eq. 21)
EXP1_VMAX_PLOT = 0.3     # plot range upper limit for v
EXP1_QUANTILE_EPS = 1e-6  # quantile level of the alternative truncation rule (Section 4.1; sensitivity)
EXP1_V_STEP = 0.0005     # spacing of the plot/error grid in v (numerical choice)
EXP1_V_NEAR0 = 1e-5      # extra evaluation point near the variance origin (numerical choice)
EXP1_V_REPORT = 0.05     # variance at which exact and reconstructed values are compared (Figure 1 discussion)
EXP1_M_MAX = 512         # largest cosine index of the coefficient decay study (numerical choice)
EXP1_FIT_RANGE = (32, 512)   # index range of the log-log slope fit, dyadic blocks [2^k, 2^(k+1)) (numerical choice)

# ---- Experiment 4 (Section 9.1, Proposition 2: American Put-Call duality) ----
EXP4_RHO_HIGH = 0.9      # second constant-coefficient case: rho = 0.9 (Section 9.1)
EXP4_GRIDS = ((100, 50, 120), (200, 100, 240), (400, 200, 480))   # (N_S, N_V, N_t), j=1,2,3 doubling all (Appendix J)
EXP4_S0_ALT = 90.0       # spot of the time-dependent case with interchanged spot/strike (Section 9.1)
EXP4_MAX_WORKERS = 2     # concurrent processes (resource limit, not from the paper)
# paper deltas Delta_j = P(M) - C(M_hat), Delta_ext (Section 9.1): case -> (Delta_1, Delta_2, Delta_3, Delta_ext)
EXP4_PAPER = {
    "const_rho-0.4": (-5.17e-5, -1.43e-5, -3.69e-6, -1.55e-7),
    "const_rho0.9": (-1.49e-4, -4.11e-5, -1.07e-5, -5.79e-7),
    "timedep_S100": (-6.79e-5, -1.89e-5, None, None),
    "timedep_S90": (-8.32e-5, -2.25e-5, None, None),
}

# ---- Experiment 2 (Section 9.1, near Black-Scholes limit) ----
EXP2_KAPPA, EXP2_XI, EXP2_THETA, EXP2_RHO = 200.0, 0.001, 0.05, 0.0
EXP2_RD, EXP2_RF, EXP2_T = 0.03, 0.025, 0.25
EXP2_SETTINGS = ((8, 12, 9, 56), (10, 18, 11, 64))   # (n, l, M_v, n_y)
EXP2_ETA_RANGE = 9.0     # standardized terminal-variance integration range [-9, 9]
EXP2_N_ETA = 401         # Fourier-inversion nodes in the standardized variable (not specified)

# ---- Experiment 3 (Section 9.1, Table 2) ----
EXP3_KAPPA, EXP3_XI, EXP3_THETA = 0.5, 0.8, 0.05
EXP3_RD, EXP3_RF, EXP3_T = 0.03, 0.025, 0.25
EXP3_RHOS = (-1.0, -0.9, -0.7, -0.5, -0.3, 0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
EXP3_MC_PATHS = 400_000
EXP3_MC_STEPS = 128
EXP3_NODES_ORIG = 12
EXP3_NODES_REFINED = 18

# ---- Experiment 6 (Section 9.2, Appendix J.1) ----
EXP6_K = (95.0, 100.0, 105.0)
EXP6_T = (0.25, 1.0, 2.0)
EXP6_RD = (0.025, 0.05)
EXP6_RF = (0.025, 0.05)
EXP6_V0 = (0.05, 0.09)
EXP6_RHO = (-0.7, 0.0, 0.7)
EXP6_XI = (0.5, 0.9)
EXP6_KAPPA = 2.0

# ---- Experiment 8 (Section 9.3) ----
EXP8_VMAX = 2.56489      # upper end of the variance interval for N_x, N_S
EXP8_RHO_ALT = 0.8       # correlation of Figure 5(b)
EXP8_V0_ALT = 0.05       # initial variance of Figure 5(a)

# ---- Experiment 10 (Section 9.3, flexible forwards) ----
FF_S0 = 80.0
FF_K = 80.0
FF_V0 = 0.05
FF_LOWFELLER_KAPPA = 0.05
FF_LOWFELLER_XI = 2.0
FF_LOWFELLER_V0 = 0.5
