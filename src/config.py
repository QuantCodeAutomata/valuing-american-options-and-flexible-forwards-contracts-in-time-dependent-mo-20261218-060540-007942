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
EXP2_S0, EXP2_K, EXP2_V0 = 100.0, 100.0, 0.05   # spot, strike, initial variance (Section 9.1)
EXP2_PAPER = {           # Section 9.1 targets: method -> (American, EEP); European put 4.36565
    "european": (None, None), "fd_reference": (4.37764, 0.01199), "iecos": (4.37768, 0.01203),
    "dsinc_8_12_9_56": (4.37764, 0.01199), "dsinc_10_18_11_64": (4.37764, 0.01199),
}
EXP2_PAPER_EUROPEAN = 4.36565   # European put (Section 9.1)
EXP2_STD_BOUND = 1.12e-5        # paper bound on the standard deviation of v_t (Section 9.1)
EXP2_BS_GRID1 = (200, 100)      # (N_S, N_t) coarsest grid of the 1D Black-Scholes FD; doubled twice (numerical choice)
EXP2_BS_SMAX_MIN_FACTOR = 4.0   # S_max/K >= this, dimensionless (numerical choice)
EXP2_BS_SMAX_NSD = 5.0          # S_max/K >= exp(NSD sigma sqrt(T)) (numerical choice)
EXP2_BS_C_FRAC = 0.1            # sinh stretching c = FRAC*K, spot units (numerical choice)
EXP2_BS_PENALTY = 1e10          # penalty parameter of the American constraint, 1/time (numerical choice)
EXP2_BS_RANNACHER_STEPS = 2     # initial Crank-Nicolson steps replaced by two implicit-Euler half-steps (Appendix J)
EXP2_IECOS_TRUNCATION = 'cumulant'   # IECOS truncation rule; the default 'quantile' rule fails (singular least squares) at xi=0.001 (numerical choice)
EXP2_HESTON_FD_MAX_SECONDS = 60.0   # optional Heston FD reference is kept only if the first grid is cheap enough

# ---- Experiment 3 (Section 9.1, Table 2) ----
EXP3_KAPPA, EXP3_XI, EXP3_THETA = 0.5, 0.8, 0.05
EXP3_RD, EXP3_RF, EXP3_T = 0.03, 0.025, 0.25
EXP3_RHOS = (-1.0, -0.9, -0.7, -0.5, -0.3, 0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
EXP3_MC_PATHS = 400_000
EXP3_MC_STEPS = 128
EXP3_NODES_ORIG = 12
EXP3_NODES_REFINED = 18
EXP3_S0, EXP3_K, EXP3_V0 = 100.0, 100.0, 0.05   # spot, strike, initial variance (Section 9.1)
EXP3_FD_GRID1 = (100, 50, 120)   # coarsest FD grid, doubled twice (Appendix J)
EXP3_IECOS_N = 64                # IECOS Nx = Nv (Section 9.1)
EXP3_PAPER_FD = (0.01033, 0.01119, 0.01261, 0.01378, 0.01481, 0.01620, 0.01751, 0.01842, 0.01944, 0.02081, 0.02207)   # Table 2
EXP3_PAPER_IECOS = (0.01370, 0.01123, 0.01225, 0.01292, 0.01341, 0.01390, 0.01422, 0.01435, 0.01446, 0.01465, 0.01495)  # Table 2
EXP3_PAPER_DSINC = (None, 0.01113, 0.01261, 0.01366, 0.01449, 0.01573, 0.01664, 0.01704, 0.01745, 0.01821, None)       # Table 2
EXP3_RHO_HIGH = 0.9              # correlation of the refinement / spot / interpolation sub-experiments (Section 9.1)
EXP3_SPOT_VS = (0.0, 0.005, 0.02)        # variances of the exercise-spot check at t=0 (Section 9.1)
EXP3_PAPER_SPOTS = (88.9, 74.6, 68.0)    # paper exercise spots at rho=0.9 (Section 9.1)
EXP3_LOWV_LEVEL = 0.005          # variance level of the low-variance occupation probability (Section 9.1)
EXP3_PAPER_LOWV_PROB = 0.27      # paper time-averaged P(v_t < 0.005) (Section 9.1)
EXP3_NT_PROB = 400               # time points of the occupation-probability average (numerical choice)
EXP3_REFINED_NEW_NODES = (1e-5, 0.02, 6)   # six extra geometric nodes between 1e-5 and 0.02 (Section 9.1)
EXP3_PAPER_REFINE = {"baseline": 0.125, "all": 0.009}   # relative EEP error vs FD at rho=0.9 (Section 9.1)
EXP3_PAPER_SECONDS = {"dsinc_all": 27.0, "fd_reference": 13.0}   # paper run times in seconds (Section 9.1)
EXP3_INTERP_V_RANGE = (1e-6, 0.005, 23)    # geometric 'original' nodes below 0.005 (numerical choice, count from Section 9.1)
EXP3_INTERP_N_DATES = 49         # interior dates t_k = T k/50 (Section 9.1)
EXP3_PAPER_INTERP = {"12_sqrt": 0.02178, "18_sqrt": 0.00811, "12_quarter": 0.00401, "18_quarter": 0.00148}  # Section 9.1 (assignment of labels as given by the task)
EXP3_SHORT_T, EXP3_SHORT_U, EXP3_SHORT_V = 0.005, 0.01, 0.0   # short-lag test: dates and boundary variance (Section 9.1)
EXP3_SHORT_OMEGA_N = 400.0       # Nyquist limit of the Fourier quadrature in the short-lag test (Section 9.1)
EXP3_PAPER_SHORT = {"fourier": 0.5163, "direct": 0.6662, "mc": 0.6649, "mc_se": 0.0007}   # Section 9.1
EXP3_MC_SEED = 12345             # RNG seed (numerical choice)
EXP3_MC_CHUNK = 20_000           # paths per chunk, bounds memory (numerical choice)
EXP3_SHORT_GRID = 1000           # points of the dense sqrt(v) grid used to evaluate x*(u, .) in the MC (numerical choice)
EXP3_SHORT_VMAX = 0.05           # upper end of that grid, variance units (numerical choice)

# ---- Experiment 6 (Section 9.2, Appendix J.1) ----
EXP6_K = (95.0, 100.0, 105.0)
EXP6_T = (0.25, 1.0, 2.0)
EXP6_RD = (0.025, 0.05)
EXP6_RF = (0.025, 0.05)
EXP6_V0 = (0.05, 0.09)
EXP6_RHO = (-0.7, 0.0, 0.7)
EXP6_XI = (0.5, 0.9)
EXP6_KAPPA = 2.0
EXP6_S0 = 100.0          # spot (Appendix J.1)
EXP6_N_RUN = 96          # cases priced in the default run (paper: all 432; reduced to fit the time limit)
EXP6_N_PAPER = 432       # cases of the paper's suite
EXP6_SEED = 20260101     # seed of the random subset of cases (not specified in the paper)
EXP6_FD_GRID_RUN = (400, 200, 480)    # finest FD grid of Section 9.2 / Appendix J (N_S, N_V, N_t)
EXP6_WORKERS = 4         # parallel processes

# ---- Experiment 8 (Section 9.3, Eq. 53, Figures 4-5) ----
EXP8_VMAX = 2.56489      # upper end of the variance interval I for N_x, N_S (Section 9.3)
EXP8_VMIN = 1.0e-6       # lower end of I (Section 9.3)
EXP8_RHO_ALT = 0.8       # correlation of Figure 5(b)
EXP8_V0_ALT = 0.05       # initial variance of Figure 5(a)
EXP8_NV = 2001           # points of the uniform variance grid for the integral of Eq. (53) (numerical choice)
EXP8_DATES = (0.0, 0.05, 0.10, 0.15, 0.20)   # dates of Figure 5
EXP8_FIG4_DATES = (0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21, 0.23)   # dates of the Figure 4 projections
EXP8_FIG4_V = (0.0, 0.5, 2.5)                # variances of the Figure 4(b) projections
EXP8_PAPER_NX0 = 0.133   # paper N_x(0)
EXP8_PAPER_NS0 = 0.254   # paper N_S(0)
EXP8_PAPER_FIG5A = (0.2565, 0.2485, 0.2415, 0.2335, 0.2205)   # Figure 5(a), N(t) at EXP8_DATES (both v0)
EXP8_PAPER_FIG5B_LOW = (0.254, 0.249, 0.243, 0.234, 0.220)    # Figure 5(b), rho = -0.4
EXP8_PAPER_FIG5B_HIGH = (0.294, 0.287, 0.278, 0.264, 0.242)   # Figure 5(b), rho = 0.8
EXP8_FD_GRID = (200, 100, 240)   # FD grid of the surface cross-check (numerical choice)
EXP8_PAPER_PRICES = (13.66332, 0.02212, 13.68544)   # European, EEP, American of the benchmark put (Section 9.3)

# ---- Experiment 9 (Section 9.3, Figure 6) ----
EXP9_DATES = (0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21, 0.23)   # common dates t_i of Delta S*
EXP9_VMAX = 2.5          # upper end of the common variance grid
EXP9_NV = 126            # points of the common variance grid (numerical choice)
EXP9_V_FAR = 1.0         # variance above which the far-field mean of Delta S* is taken
EXP9_PAPER_HOM = (13.66332, 0.02212, 13.68544)   # European, EEP, American, time-homogeneous (Section 9.3)
EXP9_PAPER_INH = (13.57561, 0.02509, 13.60070)   # European, EEP, American, time-inhomogeneous (Section 9.3)
EXP9_PAPER_MAX = 1.7     # paper: largest |Delta S*| (near v = 0)
EXP9_PAPER_V0_RANGE = (0.29, 1.30)   # paper: range of Delta S*(t_i, 0) over t_i
EXP9_PAPER_FAR = 0.3     # paper: Delta S* ~ 0.3 for v > 1
EXP9_QUICK_KW = dict(n=3, l=4, Mv=6, ny=16, Nomega=200)   # coarse DSINC settings of the default (non --full) run (numerical choice)

# ---- Experiment 10 (Section 9.3, flexible forwards) ----
FF_S0 = 80.0
FF_K = 80.0
FF_V0 = 0.05
FF_LOWFELLER_KAPPA = 0.05
FF_LOWFELLER_XI = 2.0
FF_LOWFELLER_V0 = 0.5
FF_T1 = 1.0 / 12.0       # start of the delivery window (Table 1)
FF_PAPER_ROWS = {        # paper values per regime: european, bound, fdr, dsinc, eep_fdr (Section 9.3); None = not stated
    "i_const": dict(european=-0.0993, bound=-0.0333, fdr=None, dsinc=-0.03315, eep_fdr=None, level_lo=78.0, level_hi=96.0),
    "ii_table1": dict(european=-0.1134, bound=-0.03470, fdr=-0.03465, dsinc=-0.03470, eep_fdr=0.0787, level_lo=None, level_hi=None),
    "iii_switched": dict(european=0.0993, bound=0.0993, fdr=None, dsinc=0.10074, eep_fdr=0.0014, level_lo=54.0, level_hi=66.6),
    "iv_lowfeller": dict(european=-0.1134, bound=-0.0347, fdr=-0.0268, dsinc=-0.0257, eep_fdr=0.0866, level_lo=55.0, level_hi=99.7),
}
FF_PAPER_TERMINAL = {"i_const": 95.6, "iii_switched": 66.6}   # paper terminal exercise level at v = 0
FF_NU = 400              # dates of the grid on [T1, T] for the bound of Eq. (54) (numerical choice)
FF_VMAX_SURFACE = 7.0    # largest variance shown on the FF surfaces (Figure 10)
FF_NV_SURFACE = 71       # variance grid points of the surface figures / monotonicity check (numerical choice)
FF_NT_SURFACE = 41       # date grid points of the surface figures / monotonicity check (numerical choice)
FF_FD_GRID = (100, 50, 120)   # coarsest of the three nested FD grids of the FF reference (Appendix J)
FF_FD_GRID_LOWFELLER = (100, 50, 120)   # coarsest of the three nested FD grids for regime (iv)
FF_PIP = 1.0e-4          # one pip of the exchange rate
FF_QUICK_KW = dict(n=3, l=4, Mv=6, ny=16, Nomega=200)   # coarse DSINC settings of the default (non --full) run (numerical choice)
FF_QUICK_FD_GRID = (40, 20, 40)   # coarsest FD grid (three nested) of the default (non --full) run (numerical choice)

# ---- Experiment 5 (Section 9.2, Table 3) ----
EXP5_CONV_STEPS = {"n": (6, 8), "Mv": (16, 24), "ny": (32, 48)}   # DSINC convergence study: parameter -> (lower, higher) values (Table 3 discussion)
EXP5_CONV_PAPER = {"n": 1e-7, "Mv": 2e-8, "ny": 1e-6}   # price changes reported by the paper for the steps above, dollars (Section 9.2)
EXP5_STD_COS_N = 2000    # cosine terms of the textbook Heston COS used as independent European check (numerical choice)
EXP5_STD_COS_L = 14.0    # truncation multiplier of that COS check on the standard deviation of log-spot (numerical choice)
EXP5_EURO_TOL = 1e-7     # agreement target recursive piecewise-CF COS vs textbook Heston COS, dollars (task specification)
EXP5_EURO_PAPER = {"homog": 13.66332, "inhomog": 13.57561}   # European put of Table 3, dollars
# Table 3 American Put: model -> method -> (price, error vs FD reference, seconds); None = not reported
EXP5_PAPER = {
    "homog": {"FD1": (13.68507, -3.8e-4, 0.3), "FD2": (13.68533, -1.2e-4, 1.2), "FD3": (13.68541, -4.0e-5, 17.1),
              "FD3_noCV": (13.68503, None, None), "FDR": (13.68545, None, 18.6),
              "IECOS": (13.68558, 1.3e-4, 13.7), "DSINC": (13.68544, -7.2e-6, 8.6)},
    "inhomog": {"FD1": (13.60027, -4.4e-4, 0.6), "FD2": (13.60057, -1.4e-4, 6.1), "FD3": (13.60066, -4.7e-5, 75.3),
                "FD3_noCV": (13.60028, None, None), "FDR": (13.60071, None, 82.0),
                "IECOS": (13.60085, 1.4e-4, 68.4), "DSINC": (13.60070, -1.2e-5, 22.0)},
}

# ---- Experiment 7 (Section 9.2, Tables 4-5) ----
EXP7_T = 0.25            # maturity in years (Haentjens & in't Hout benchmarks, Tables 4-5)
EXP7_RF = 0.0            # foreign rate (Tables 4-5)
EXP7_SPOTS = (8.0, 9.0, 10.0, 11.0, 12.0)   # spots S0 of groups A, B and Table 4 (strike K = 10)
EXP7_MAIN = dict(kappa=5.0, theta=0.16, xi=0.9, rho=0.1, rd=0.1, K=10.0)   # coefficients of Table 4 and groups A, B
EXP7_V0_A = 0.0625       # initial variance of group A (Table 5)
EXP7_V0_B = 0.25         # initial variance of group B and Table 4
EXP7_GROUP_C = dict(kappa=1.15, theta=0.0348, xi=0.39, rho=-0.64, rd=0.04, K=100.0, v0=0.0348, spots=(90.0, 100.0, 110.0))   # group C (Table 5)
EXP7_PUB_A = (2.0, 1.1076, 0.5199, 0.2135, 0.082)   # published values, group A, dollars (Table 5)
EXP7_PUB_B = (2.0785, 1.3336, 0.7959, 0.4482, 0.2427)   # published values, group B, dollars (Table 5)
EXP7_PUB_C = (10.0039, 3.2126, 0.9305)   # published values, group C, dollars (Table 5)
EXP7_PUB_MCS_IT = (2.07880, 1.33390, 0.79620, 0.44860, 0.24330)   # published MCS-IT values, Table 4, dollars
EXP7_PAPER_FDR_T4 = (2.07837, 1.33364, 0.79598, 0.44828, 0.24281)   # paper FDR, Table 4, dollars
EXP7_PAPER_IECOS_T4 = (2.07849, 1.33374, 0.79606, 0.44833, 0.24284)   # paper IECOS, Table 4, dollars
EXP7_PAPER_FD_A = (2.000003, 1.107626, 0.520034, 0.213679, 0.082045)   # paper FD values, group A, dollars (Table 5)
EXP7_PAPER_FD_B = (2.078372, 1.333641, 0.795984, 0.448277, 0.242808)   # paper FD values, group B, dollars (Table 5)
EXP7_PAPER_FD_C = (10.002651, 3.209088, 0.928424)   # paper FD values, group C, dollars (Table 5)
EXP7_PAPER_MAXDIFF_T4 = 1.2e-6   # paper: max |DSINC - FDR| in Table 4, dollars
EXP7_PAPER_MAXDIFF_T5 = 2.6e-5   # paper: max |DSINC - FDR| in Table 5, dollars
EXP7_PAPER_PUB_ABOVE_C = (1.2e-3, 3.5e-3)   # paper: published minus FDR range in group C, dollars
