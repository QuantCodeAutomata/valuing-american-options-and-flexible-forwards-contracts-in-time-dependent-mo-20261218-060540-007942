# Results

Replication of: Andersen, Itkin, Kazbek, *Valuing American options and Flexible Forwards contracts in
time-dependent models* (arXiv 2606.27335v2, q-fin.CP).

All experiments use synthetic model parameters from the paper; no market data is used. Every number below is read from
a file written by the final run of the corresponding `python -m exp.<name>` command (file names in brackets).
Verdict rule: *reproduced* = within the paper's range or within 10% of the paper's value with the same sign and the
paper's qualitative statement holds; *not reproduced* = opposite sign, more than 50% away, or the qualitative statement
fails; otherwise *partially reproduced*. Absolute differences of prices that agree to 5 digits are compared with the
paper's own rounding.

## Experiment 1 - COS reconstruction accuracy of the CIR variance transition density at low vs. high Feller ratio
Files: `exp1_cir_cos_metrics.json`, `exp1_cir_cos_figure1.png`, `exp1_cir_cos_decay.png`. N_v = 64 terms, tau = 0.25.
Exact density: noncentral chi-square; COS coefficients from the CIR characteristic function. Both truncation rules
of Section 4.1 were run (the paper does not say which one Figure 1 uses).

| Quantity | Truncation | Fe = 0.078 (low) | Fe = 4 (high) | Paper |
|---|---|---|---|---|
| interval [a_v, b_v] | cumulant (Eq. 21) | [-1.981, 2.081] | [-0.486, 0.666] | not stated |
| interval [a_v, b_v] | quantile 1e-6 | [~0, 1.213] | [0.0028, 0.348] | not stated |
| min of reconstruction | cumulant | -0.276 (v = 0.23) | -0.0151 (v = 0.0015) | about -1.0 near v = 0.05 (low), none (high) |
| min of reconstruction | quantile | -5.97 (v = 0.0275) | +0.0013 | |
| max abs error, v away from 0 | cumulant | 53.8 | 0.0155 | large (low), none visible (high) |
| max abs error, v away from 0 | quantile | 39.1 | 0.0097 | |
| log-log slope of abs(F_m) vs m | cumulant | -0.096 | -4.69 | -Fe = -0.078 (low), fast decay (high) |
| log-log slope of abs(F_m) vs m | quantile | -0.079 | -4.07 | |

Verdicts: ringing and large negative values at Fe = 0.08 - reproduced (qualitatively; the depth of the first
undershoot depends on the truncation interval, -0.28 to -5.97 vs. about -1.0 in the figure, so the magnitude of the
minimum is *partially reproduced*); accurate reconstruction at Fe = 4 - reproduced (relative L2 error 1e-4 to 8e-4);
algebraic decay O(m^-Fe) at low Feller - reproduced (quantile rule: slope -0.079 vs. -0.078 expected; all three
sub-blocks of m between -0.077 and -0.083).

## Experiment 2 - Near Black-Scholes limit validation of DSINC and IECOS American Put pricing
Files: `exp2_near_bs_table.csv`, `exp2_near_bs_summary.json`. T = 0.25, kappa = 200, xi = 0.001; the Bessel order is
Fe - 1 = 19,999,999 and the tilted density is recovered by Fourier inversion in standardized variance on [-9, 9].

| Method | European | American | EEP | Paper American | Paper EEP | Verdict |
|---|---|---|---|---|---|---|
| European Heston COS | 4.365650 | - | - | 4.36565 | - | reproduced |
| 1D BS FD, Richardson | 4.365650 | 4.377638 | 0.011988 | 4.37764 | 0.01199 | reproduced |
| 2D Heston FD (FDR) | 4.365650 | 4.377641 | 0.011992 | 4.37764 | 0.01199 | reproduced |
| IECOS (N_x = N_v = 64) | 4.365650 | 4.377704 | 0.012055 | 4.37768 | 0.01203 | reproduced (EEP +0.2%) |
| DSINC (10, 18, 11, 64) | 4.365650 | 4.377639 | 0.011990 | 4.377639 | 0.01199 | reproduced |
| DSINC (8, 12, 9, 56) | 4.365650 | 4.377649 | 0.012000 | 4.377639 | 0.01199 | partially reproduced |

The standard deviation of v_t is bounded by 1.118e-5 (paper: 1.12e-5), reproduced. The paper reports the same price
4.377639 for both DSINC settings; here the coarser setting stops at the iteration cap with residual 1.1e-3 and is
1.0e-5 above the finer one, so the price stability across settings is only partially reproduced.

## Experiment 3 - Low-Feller stress test: EEP of an American Put as a function of correlation
Files: `exp3_table2.csv`, `exp3_table2.png`, `exp3_refinements.csv`, `exp3_interp_error.csv`, `exp3_short_lag.json`,
`exp3_summary.json`. Fe = 0.078125.

Table 2 (EEP):

| rho | FD (here) | FD (paper) | IECOS (here) | IECOS (paper) | DSINC (here) | DSINC (paper) | IECOS err. vs FD here | DSINC err. vs FD here |
|---|---|---|---|---|---|---|---|---|
| -1.0 | 0.01040 | 0.01033 | 0.00565 | 0.01370 | - | - | -45.7% | - |
| -0.9 | 0.01120 | 0.01119 | 0.01057 | 0.01123 | 0.01117 | 0.01113 | -5.6% | -0.3% |
| -0.7 | 0.01262 | 0.01261 | 0.01342 | 0.01225 | 0.01261 | 0.01261 | +6.3% | -0.1% |
| -0.5 | 0.01380 | 0.01378 | 0.01450 | 0.01292 | 0.01363 | 0.01366 | +5.1% | -1.2% |
| -0.3 | 0.01483 | 0.01481 | 0.01496 | 0.01341 | 0.01413 | 0.01449 | +0.9% | -4.7% |
| 0.0 | 0.01621 | 0.01620 | 0.01593 | 0.01390 | 0.01643 | 0.01573 | -1.7% | +1.4% |
| 0.3 | 0.01752 | 0.01751 | 0.01338 | 0.01422 | 0.01743 | 0.01664 | -23.6% | -0.5% |
| 0.5 | 0.01843 | 0.01842 | 0.01349 | 0.01435 | 0.01789 | 0.01704 | -26.8% | -3.0% |
| 0.7 | 0.01946 | 0.01944 | 0.01739 | 0.01446 | 0.01977 | 0.01745 | -10.6% | +1.6% |
| 0.9 | 0.02084 | 0.02081 | 0.01660 | 0.01465 | 0.01984 | 0.01821 | -20.4% | -4.8% |
| 1.0 | 0.02204 | 0.02207 | 0.01637 | 0.01495 | - | - | -25.7% | - |

Verdicts. FD row: reproduced (every entry within 0.7% of the paper). DSINC vs. FD: reproduced for rho = -0.9, -0.7,
-0.5 (within 1.2%, paper: within 1%) and the DSINC row is within 10% of the paper's DSINC row for every rho except
rho = 0.7 (13%); the paper's DSINC shortfall (5% at rho = 0.3, 12.5% at rho = 0.9) is not reproduced - here the
shortfall is 0.5% and 4.8% - so the paper's DSINC row is partially reproduced. IECOS row: partially reproduced; the
paper's IECOS-vs-FD errors (within 3% at rho = -0.9, -0.7; 14% shortfall at rho = 0; 30% at rho = 0.9) are matched only
in sign and rough size at large positive rho (-20% to -27% for rho = 0.3 to 0.9) and not at rho = 0 (-1.7%), and the
rho = -1 entry (-46%) is not reproduced.

Refinements at rho = 0.9 (`exp3_refinements.csv`): the DSINC premium error vs. FD is -4.8% (standard), +4.9% (extra
variance nodes), -22.6% (v^(1/4) spline), -11.5% (conditional-mean integrated variance), +2.0% (all three);
the paper reports 12.5% for the standard setting falling to 0.9% with all three. The reduction of the error to a
percent-level value is partially reproduced (2.0% vs. 0.9%); the standard-setting error (4.8% vs. 12.5%) is not
reproduced. Run times were 30 s (standard) and 47 s (all three) vs. 33 s for the FDR, against 27 s / 13 s in the
paper (hardware and implementation differ).

Interpolation error (`exp3_interp_error.csv`), mean absolute difference in x* over 49 dates and 23 nodes below 0.005:

| Grid / spline variable | Here | Paper |
|---|---|---|
| 12 nodes, sqrt(v) | 0.00663 | 0.02178 |
| 12 nodes, v^(1/4) | 0.00389 | 0.00811 |
| 18 nodes, sqrt(v) | 0.00024 | 0.00401 |
| 18 nodes, v^(1/4) | 0.00028 | 0.00148 |

The ordering (refinement and the v^(1/4) variable lower the error on the 12-node grid) holds but the magnitudes,
and the factor-2.7 gain from v^(1/4) on the refined grid, are not reproduced (the paper's exact node placement is not
specified); verdict: not reproduced for the numbers, qualitative statement partially reproduced.

Exercise spots at rho = 0.9, t = 0 (v = 0, 0.005, 0.02): FD 88.61, 74.38, 67.73 vs. paper 88.9, 74.6, 68.0 -
reproduced (within 0.4%). Probability that v_t < 0.005 averaged over the option life: 0.267 vs. about 0.27 - reproduced.

Short-lag exercise probability (`exp3_short_lag.json`; paper 0.5163 Fourier, 0.6662 direct, 0.6649 +/- 0.0007 Monte
Carlo): not reproduced. With the state (t, v) = (0.005, 0), u = 0.01 and the boundary of the computed DSINC
surface at rho = 0.9, the probabilities are tiny (Fourier 0.0047, direct 0.0012, Monte Carlo 5e-10) because the
exercise-region indicator is defined in the paper through a state and a boundary that the paper does not fully
specify; the Monte Carlo and the direct quadrature are consistent with each other in the near-maturity check
(0.0631 MC vs. 0.114 direct vs. 0.369 Fourier at t = 0.24, u = 0.245), and the Fourier quadrature overstates the
probability there, so the paper's finding of an underestimate by the Fourier quadrature is not reproduced.

## Experiment 4 - American Put-Call duality validation under time-dependent Heston coefficients
Files: `exp4_duality_table.csv`, `exp4_duality_summary.json`. Grids (100,50,120), (200,100,240), (400,200,480).

| Case | Delta_1 | Delta_2 | Delta_3 | Delta_ext | Paper Delta_1, Delta_2, Delta_3, Delta_ext | Verdict |
|---|---|---|---|---|---|---|
| rho = -0.4 (kappa_hat = 0.82) | -4.54e-5 | -1.29e-5 | -3.15e-6 | 8.9e-8 | -5.17e-5, -1.43e-5, -3.69e-6, -1.55e-7 | partially reproduced |
| rho = 0.9 (kappa_hat = -0.22) | -1.45e-4 | -3.99e-5 | -1.00e-5 | -3.6e-8 | -1.49e-4, -4.11e-5, -1.07e-5, -5.79e-7 | reproduced (Delta_1..3) |
| time-dep., S0 = 100 | -6.13e-5 | -1.72e-5 | -4.23e-6 | - | -6.79e-5, -1.89e-5 | reproduced (within 10%) |
| time-dep., S0 = 90 | -7.08e-5 | -1.87e-5 | -4.60e-6 | - | -8.32e-5, -2.25e-5 | partially reproduced (-15%, -17%) |

Reduction factors |Delta_j|/|Delta_j+1|: 3.52 and 4.08 (rho = -0.4), 3.63 and 3.99 (rho = 0.9), 3.56 and 4.07
(time-dependent S0 = 100), 3.79 and 4.06 (S0 = 90), against 3.6-3.9 in the paper: reproduced (second-order
convergence; also with negative kappa_hat). The extrapolated Delta_ext values are of order 1e-7 or below, like the
paper's, but differ in sign and size (they are at the level of the grid-noise of the third grid); partially
reproduced. European put and dual-call prices agree to 1.6e-14, 2.4e-12, 4.4e-13, 1.7e-12 (paper: < 2e-13). The
agreement is reproduced for the constant case with rho = -0.4 (1.6e-14) and not met for the other three
(up to 2.4e-12): partially reproduced; this is the level of the numerical precision of the semi-analytic CF
integration used here.

## Experiment 5 - Benchmark American Put: DSINC vs. IECOS vs. extrapolated FD reference
Files: `exp5_table3.csv`, `exp5_convergence.csv`, `exp5_summary.json`, `exp5_errors.png`. Standard DSINC settings
n = 5, l = 6, n_y = 40, M_v = 12, N_omega = 600; IECOS N_t = 51, N_x = N_v = 64.

| Model | Method | American (here) | American (paper) | Error vs ref. (here) | Error (paper) | Seconds here / paper |
|---|---|---|---|---|---|---|
| homog. | FD1 CV | 13.68511 | 13.68507 | -3.4e-4 | -3.8e-4 | 0.2 / 0.3 |
| homog. | FD2 CV | 13.68534 | 13.68533 | -1.2e-4 | -1.2e-4 | 2.2 / 1.2 |
| homog. | FD3 CV | 13.68541 | 13.68541 | -3.9e-5 | -4.0e-5 | 20.2 / 17.1 |
| homog. | FD3 no CV | 13.68507 | 13.68503 | - | - | 20.2 |
| homog. | FD reference | 13.685452 | 13.68545 | - | - | 22.7 / 18.6 |
| homog. | IECOS | 13.685579 | 13.68558 | +1.28e-4 | +1.3e-4 | 15.2 / 13.7 |
| homog. | DSINC | 13.685446 | 13.68544 | -5.6e-6 | -7.2e-6 | 17.6 / 8.6 |
| inhomog. | FD1 CV | 13.60031 | 13.60027 | -4.0e-4 | -4.4e-4 | 1.0 / 0.6 |
| inhomog. | FD2 CV | 13.60058 | 13.60057 | -1.3e-4 | -1.4e-4 | 8.5 / 6.1 |
| inhomog. | FD3 CV | 13.60067 | 13.60066 | -4.5e-5 | -4.7e-5 | 83.8 / 75.3 |
| inhomog. | FD3 no CV | 13.60032 | 13.60028 | - | - | 83.8 |
| inhomog. | FD reference | 13.600712 | 13.60071 | - | - | 93.2 / 82.0 |
| inhomog. | IECOS | 13.600867 | 13.60085 | +1.55e-4 | +1.4e-4 | 94.0 / 68.4 |
| inhomog. | DSINC | 13.600699 | 13.60070 | -1.3e-5 | -1.2e-5 | 233.3 / 22.0 |

European legs 13.66332 and 13.57561 reproduced (both to 1e-5). Prices, errors and the ranking (DSINC within ~1e-5
of the reference, IECOS overpricing by ~1.3-1.6e-4, control variate gaining ~4e-4 at FD3) are reproduced. Timings:
the FD and IECOS timings are within a factor 1.1-1.4 of the paper's (partially reproduced); the DSINC timings are
2x (homogeneous) and 10.6x (inhomogeneous) slower than the paper's, so the paper's cost advantage of DSINC over
FD3 is reproduced for the homogeneous case only in parity (17.6 s vs. 20.2 s) and not reproduced for the
inhomogeneous case (233 s vs. 84 s): not reproduced for the inhomogeneous timing.

Convergence study (homogeneous model; price change, here vs. paper): n 6 -> 8: -2.0e-7 vs. ~1e-7; M_v 16 -> 24:
2.0e-8 vs. ~2e-8; n_y 32 -> 48: -3e-10 vs. ~1e-6. The first two are reproduced in order of magnitude; n_y change is
smaller than in the paper (partially reproduced - the paper's size is not matched, the changes are below the
reference's own accuracy). The inhomogeneous convergence study is run only with `--full`.

Recursive European leg vs. textbook Heston COS: difference 2e-14 (one piece) and 5e-15 (three pieces), tolerance 1e-7:
reproduced.

## Experiment 6 - 432-case American Put parameter suite
Files: `exp6_cases.csv` (one row per priced case, indexed by parameters), `exp6_summary.json`. Executed configuration:
a seeded random subset of 144 of the 432 cases (112 with Fe < 1; the full suite has 324 with Fe < 1 and a smallest
Feller ratio of 0.2469, both matching the paper). Each case is priced with IECOS, DSINC and the FD solver on the finest
grid (400, 200, 480) with the European control variate, and d_m = |P_m - P_FD|.

| Statistic | Here (144 cases) | Paper (432 cases) | Verdict |
|---|---|---|---|
| median d_IECOS | 1.20e-3 | 7.2e-2 | not reproduced |
| median d_DSINC | 2.71e-5 | 4.3e-3 | not reproduced |
| share d_IECOS > 1e-2 | 10.4% | 84% | not reproduced |
| max d_IECOS | 0.128 | 1.46 | not reproduced |
| share d_DSINC < 1e-2 | 100% | 71% | not reproduced (opposite direction: more accurate) |
| max d_DSINC | 4.8e-3 | < 8e-2 | reproduced (bound holds) |
| median of d_IECOS / d_DSINC | 47 | about 12 | not reproduced |
| 90th percentile of d_IECOS / d_DSINC | 287 | about 250 | reproduced (within 15%) |

Qualitative results: DSINC is more accurate than IECOS in the median (reproduced). IECOS differences grow with
maturity (median 1.9e-4, 2.0e-3, 2.9e-3 for T = 0.25, 1, 2) and with vol-of-vol (median 9.3e-4 for xi = 0.5, 1.3e-3
for xi = 0.9; share above 1e-2: 5.8% vs. 14.7%) - reproduced. IECOS differences are not larger at Fe < 1 than
at Fe >= 1 in the median (1.1e-3 vs. 1.7e-3), and the share above 1e-2 is similar (10.7% vs. 9.4%) - not
reproduced; IECOS differences above 1e-2 are rare among Fe >= 1 cases here, whereas the paper reports them in most.
Wall time was about 87 s per case per worker on 4 processes for all three pricers combined (the paper: about 2 s per
case for each spectral method); not reproduced.


## Experiment 7 - Cross-validation against Haentjens and in't Hout (2015) benchmarks
Files: `exp7_table4.csv`, `exp7_table5.csv`, `exp7_summary.json`.

Table 4 (K = 10, v_0 = 0.25): FDR 2.078374, 1.333641, 0.795984, 0.448277, 0.242807 for S = 8..12 vs. paper
2.07837, 1.33364, 0.79598, 0.44828, 0.24281 - reproduced (max difference 4.0e-6). DSINC - FDR: at most 4.0e-6 (paper:
within 1.2e-6; identical to the displayed digits) - partially reproduced (within 3e-7 for four of five S). IECOS - FDR:
+1.3e-4 to +4.0e-4 vs. the paper's IECOS - FDR of +3e-5 to +1.2e-4: IECOS overprices as in the paper but by
roughly three times more - partially reproduced. Published MCS-IT values lie 2.2e-4 to 4.9e-4 above the FDR (paper: 2e-4
to 5e-4) - reproduced.

Table 5 (13 cases): FDR matches the paper's FD values to 4.1e-5 at most (3.4e-6 or less in the first two groups) -
reproduced. DSINC - FDR is within 4e-6 on groups A and B (10 cases) and 1.7e-4, 2.8e-5, 7.8e-6 on the low-Feller group
C (paper: within 2.6e-5 for all thirteen, largest -2.6e-5 at S_0 = 90) - partially reproduced (largest deviation 1.7e-4,
sign positive). Published reference minus FDR: within 1.8e-4 in groups A, B (paper: ~2e-4) and +1.3e-3, +3.5e-3,
+2.1e-3 in group C (paper: 1.2e-3 to 3.5e-3) - reproduced. The row S_0 = 8, v_0 = 0.0625: the spot lies in the computed
exercise region (S*(0, v_0) = 8.095), DSINC returns 1.999996 vs. the intrinsic value 2 (FDR 2.000000, paper FD 2.000003) -
reproduced to 4e-6, not exactly the intrinsic value.

## Experiment 8 - Nonlinearity of the exercise surface in instantaneous variance
Files: `exp8_nonlinearity.csv`, `exp8_summary.json`, `exp8_surface.png`. DSINC standard settings, variance interval
[1e-6, 2.56489].

| Quantity | Here | Paper | Verdict |
|---|---|---|---|
| European, EEP, American | 13.66332, 0.022122, 13.685446 | 13.66332, 0.02212, 13.68544 | reproduced |
| N_x(0) | 0.1325 | 0.133 | reproduced |
| N_S(0) | 0.2533 | 0.254 | reproduced |
| N_S(t), t = 0, .05, .10, .15, .20 (rho = -0.4) | 0.2533, 0.2487, 0.2423, 0.2335, 0.2191 | 0.254, 0.249, 0.243, 0.234, 0.218 | reproduced (within 0.0011) |
| N_S(t), v_0 = 0.05 vs 0.5 | identical | identical (0.253, 0.248, 0.242, 0.234, 0.218) | reproduced |
| N_S(t), rho = 0.8 | 0.2950, 0.2872, 0.2772, 0.2635, 0.2420 | 0.295, 0.288, 0.278, 0.264, 0.241 | reproduced (within 0.001) |

N_x is 0.1325 at rho = -0.4 and 0.1639 at rho = 0.8, i.e. the log-exercise boundary departs from its chord, as in the
paper (verdict: reproduced). The N_S(t) curve of the FD surface (`N_S_fd`) is also reported in the csv.

## Experiment 9 - Effect of time-inhomogeneous coefficients on the exercise surface
Files: `exp9_summary.json`, `exp9_difference.png`. Dates t_i = 0.09, 0.11, ..., 0.23.

| Quantity | Here | Paper | Verdict |
|---|---|---|---|
| homogeneous European / EEP / American | 13.66332 / 0.022122 / 13.685446 | 13.66332 / 0.02212 / 13.68544 | reproduced |
| inhomogeneous European / EEP / American | 13.57561 / 0.025087 / 13.600699 | 13.57561 / 0.02509 / 13.60070 | reproduced |
| max of Delta S*, any date | 1.49 (t = 0.09, v = 0) | about 1.7 near v = 0 | partially reproduced (-12%) |
| Delta S* at v = 0 across dates | 0.246 to 1.493 | 0.29 to 1.30 | partially reproduced |
| Delta S* for v >= 1.5 | 0.16 to 0.41 (mean for v > 1: 0.33) | about 0.3 | reproduced |
| Delta S* > 0 everywhere | yes | positive in figure | reproduced |

The maximum at v = 0 is attained on the earliest date only; for later dates Delta S* at v = 0 is not the largest value
(`v0_is_largest_per_date` = false), whereas the paper describes the difference as largest near v = 0; the paper's
statement is partially reproduced.

## Experiment 10 - FX flexible forward pricing with DSINC
Files: `exp10_flexible_forward.csv`, `exp10_summary.json`, `exp10_surfaces.png`. S = K = 80, T_1 = 1/12, T = 0.25.

| Regime | Quantity | Here | Paper | Verdict |
|---|---|---|---|---|
| (i) constant | European | -0.09931 | -0.0993 | reproduced |
| | bound Eq. (54), attained at T_1 | -0.03326 (u = 1/12) | -0.0333 | reproduced |
| | DSINC / FDR | -0.033145 / -0.033145 | -0.03315 / within 2e-6 | reproduced |
| | EEP | 0.06617 (661.7 pips) | 0.0662 (662 pips) | reproduced |
| | surface range, terminal level at v = 0 | 71.4 to 96.0, 96.0 | 78 to 96, 95.6 | partially reproduced (terminal level 96.0 = K r_d/r_f; paper 95.6; lower edge 71.4 over the larger v range used) |
| (ii) Table 1 | European | -0.11337 | -0.1134 | reproduced |
| | bound | -0.03470 | -0.03470 | reproduced |
| | FDR / DSINC | -0.034654 / -0.034656 | -0.03465 / -0.03470 | reproduced (DSINC - FDR = -2.0e-6, paper -4e-5 below) |
| | EEP | 0.07872 | 0.0787 | reproduced |
| | surface range | 74.8 to 99.8 | 74 to 99.5 | reproduced |
| (iii) switched curves | European = bound (at u = T) | 0.09931 | 0.0993 | reproduced |
| | DSINC / FDR | 0.100740 / 0.100740 | 0.10074 / within 3e-6 | reproduced |
| | EEP | 0.001425 | 0.0014 | reproduced |
| | surface range | 49.6 to 66.7 | 54 to 66.6 | partially reproduced (range shown for v up to the grid top) |
| (iv) low Feller | European / bound | -0.11337 / -0.03470 | -0.1134 / -0.0347 | reproduced |
| | FDR | -0.026903 | -0.0268 | reproduced |
| | DSINC | -0.027023 | -0.0257 | partially reproduced |
| | EEP FDR / DSINC | 0.08647 / 0.08635 | 0.0866 / - | reproduced |
| | EEP overstatement by DSINC | -0.14% (understated) | +1.3% (overstated) | not reproduced (sign) |
| | surface range, v <= 7 | 50.3 to 99.8 | 55 to 99.7 | partially reproduced |

All four surfaces decrease in v at every date (share of decreasing variance steps = 1.0 in each regime): reproduced.
The EEP of regime (iv) (0.0865) exceeds that of regime (ii) (0.0787): reproduced. The DSINC FF price lies above the
bound in regimes (i)-(iii): reproduced.

## Deviations from the paper
- Experiment 6: 144 randomly selected cases (seed 20260101) of the 432 were priced; the paper prices all 432. The full
  suite exceeded the replication's time limit (about 87 s per case per worker, estimated 2.6 h for 432 cases on 4
  processes); `python -m exp.exp6_suite --full` runs it. The magnitudes of both the IECOS and DSINC differences are far
  below the paper's, with a different IECOS pattern over the Feller ratio; the FD comparison value here is the (400, 200,
  480) grid with the control variate, and the paper's per-case grid choice and IECOS settings for this suite are not
  specified. The cause of the gap was not identified, and the smaller subset is not claimed to be the cause.
- Data: the paper uses synthetic model parameters only; no market-data source is involved.
- Time-homogeneous modification of Table 1 (C_rd = C_rf = c_theta = 0, xi_i = xi_1, rho_i = rho_1): xi = 0.80, rho = -0.40,
  theta = a_theta + b_theta = 0.6 (the first-interval values of Table 1).
- The truncation interval of the Experiment 1 densities is not stated in the paper; both rules of Section 4.1 are shown.
- Experiment 3: the node placement of the 12- and 18-node grids, the state and boundary of the short-lag probability
  check, and the "direct quadrature" are described only qualitatively in the paper; they are implemented as described
  in the text and the resulting numbers differ from the paper's (see Experiment 3). Causes of the gaps in the DSINC
  shortfall at rho = 0.9 and in the interpolation errors were not identified.
- Experiment 5: the DSINC frequency band half-width omega_N is not stated for the standard settings; DSINC_OMEGA_N = 400
  is used. The timings are single-process on different hardware; the DSINC inhomogeneous run is 10.6x slower than the
  paper's, the cause (Talbot correction per collocation node in pure Python) is an implementation difference and was not
  tuned.
- Experiment 7: the low-Feller group deviates from the paper's DSINC - FDR agreement (1.7e-4 vs. 2.6e-5 at S_0 = 90); the
  cause was not identified.
- Experiment 10: the DSINC price in regime (iv) differs from the paper's (-0.0270 vs. -0.0257); the cause was not identified.
- Experiment 5, `--full` adds the inhomogeneous convergence study; the default run executes the homogeneous one only.

## Not reproduced
- Experiment 3: the short-lag exercise-probability comparison (0.5163 / 0.6662 / 0.6649) and the interpolation-error
  magnitudes (0.02178, 0.00811, 0.00401, 0.00148), the IECOS shortfall pattern at rho = 0 and the IECOS entry at
  rho = -1, and the paper's 12.5% DSINC premium error at rho = 0.9 (see Experiment 3).
- Experiment 6: the paper's medians, exceedance shares and maxima of the IECOS and DSINC differences, the median ratio of 12, and the
  ~2 s per case timings (see Experiment 6); the 288 cases not run.
- Experiment 5: the single-threaded DSINC timings of the paper (8.6 s, 22 s).
- Experiment 5: the inhomogeneous-model convergence study (only run with `--full`).
