"""All experiment parameters (module-level variables), grouped by experiment.

Each variable states its meaning, unit and source. Paper = "Generalized
Expected-Shortfall Functionals and Applications".
"""

# ---------------------------------------------------------------- common
SEED = 20241211  # base seed of every random number generator; not specified in the paper
RESULTS_DIR = "results"  # output folder for aggregate tables and static figures
DIM_LIST = [2, 3, 5, 10, 29, 50]  # dimensions n used in the numerical verifications (29 = d-1 of Section 4)
DISTORTION_NAMES = ["identity", "square", "cube", "sqrt", "quartic_root"]  # g(u)=u, u^2, u^3, sqrt(u), u^(1/4); u, u^2, sqrt(u) are used in the paper, the others are extra test cases
CONVEX_DISTORTIONS = ["identity", "square", "cube"]  # convex g (Corollary 2.4 / 3.2)
CONCAVE_DISTORTIONS = ["sqrt", "quartic_root"]  # concave g (Example 3.9 uses sqrt)
ALPHA_UNIFORM_POINTS = 11  # uniform alpha points in [0,1) added to every alpha grid; not specified in the paper
ALPHA_NEAR_C_EPS = 1e-6  # offset (in alpha) used to probe just below/above a cumulative weight C_i; not specified in the paper
ALPHA_NEAR_ONE = [0.9, 0.95, 0.99, 0.999]  # alpha values close to 1 in the grids; not specified in the paper

# ---------------------------------------------------------------- exp 1
EXP1_N_VECTORS = 200  # random vectors per (n, distribution); not specified in the paper
EXP1_DISTRIBUTIONS = ["gaussian", "uniform", "student_t"]  # data-generating laws of the random vectors
EXP1_STUDENT_DF = 3  # degrees of freedom of the heavy-tailed vectors
EXP1_AGREEMENT_RTOL = 1e-9  # relative tolerance for min-form vs weighted-form agreement
EXP1_WEIGHT_SUM_TOL = 1e-12  # tolerance for |sum w_i - 1|
EXP1_ALPHA_FINE_POINTS = 401  # points of the fine alpha grid for the monotonicity check
EXP1_CROSSCHECK_VECTORS = 50  # vectors per n for the Rockafellar-Uryasev cross-check at identity g
EXP1_CROSSCHECK_N = [2, 3, 5, 10]  # dimensions for the cross-check

# ---------------------------------------------------------------- exp 2
EXP2_N_VECTORS = 10_000  # random vectors for positive definiteness (>= 1e4 in the protocol)
EXP2_N_PAIRS = 100_000  # random pairs for triangle inequality / midpoint convexity per configuration (>= 1e5 in the protocol; paper value, run with --full)
EXP2_N_PAIRS_RUN = 100_000  # executed number of pairs per configuration
EXP2_PAIR_CHUNK = 20_000  # pairs per vectorised chunk (memory control)
EXP2_HOMOGENEITY_LAMBDAS = [-3.7, -1.0, 0.5, 2.0, 10.0]  # scalars for absolute homogeneity
EXP2_CONSTANT_C = [-2.0, -0.3, 1.0, 5.0]  # c in <<c*1>> = |c|
EXP2_VIOLATION_TOL = 1e-10  # a violation is counted if the excess exceeds this tolerance
EXP2_WEIGHT_ORDER_TOL = 1e-12  # tolerance in the condition w_i <= w_{i+1}
EXP2_PHASE_ALPHA_POINTS = 4001  # alpha grid size for the n=2, g=sqrt phase-transition scan
EXP2_PHASE_PAIRS = 2_000  # random pairs per alpha in the phase-transition scan

# ---------------------------------------------------------------- exp 3
EXP3_DIMS = [2, 3, 4, 5]  # dimensions with full half-space enumeration (n! 2^n <= 3840)
EXP3_N_Y_CLOSED = 10_000  # random y per configuration for closed form vs OWL dual
EXP3_N_Y_LP = 300  # random y per configuration solved by LP (reduced for run time)
EXP3_N_Y_LP_FULL = 2_000  # LP sample size with --full
EXP3_N_PAIRS_HOELDER = 2_000  # random (x, y) pairs for the Hoelder check
EXP3_DUAL_LP_RTOL = 1e-7  # relative tolerance closed form vs LP
EXP3_DUAL_OWL_TOL = 1e-12  # tolerance closed form vs OWL dual
EXP3_LARGE_DIMS = [10, 29, 50]  # dimensions where only closed form vs OWL is checked

# ---------------------------------------------------------------- exp 4
EXP4_ALPHAS_G1 = [0.0, 0.125, 0.2, 0.25]  # alpha levels for g1(u)=u^2 (Figure 1a)
EXP4_ALPHAS_G2 = [0.0, 0.2, 0.4, 0.5]  # alpha levels for g2(u)=u (Figure 1b)
EXP4_P_VALUES = [1.0, 2.0, 2.718281828459045, float("inf")]  # p of scaled L_p^S balls (Figure 1d)
EXP4_THETA_POINTS = 2001  # directions for the radial boundary plot
EXP4_THRESHOLD_SCAN_POINTS = 2001  # alpha points in the g3 convexity threshold scan
EXP4_HALFSPACE_DIRECTIONS = 3601  # directions for the half-space vs functional boundary check

# ---------------------------------------------------------------- exp 5
BTC_TICKER = "X:BTCUSD"  # Bitcoin / USD daily bars in the Dataloader; data source not specified in the paper
BTC_START = "2020-01-01"  # first date of the Bitcoin sample (Section 4.1: 2020 to 2024)
BTC_END = "2024-12-31"  # last date of the Bitcoin sample (Section 4.1: 2020 to 2024)
GES_WINDOW = 30  # d, rolling window size (Section 4.1); reference vector has d-1 = 29 observations
GES_ALPHAS = [0.90, 0.95, 0.99]  # confidence levels (Section 4.1)
GES_DISTORTIONS = ["square", "identity"]  # g1(x)=x^2, g2(x)=x (Section 4.1)
EXP5_PAPER_COUNT_IDENTITY_095 = 69  # detections for g(x)=x, alpha=0.95 (Section 4.2)
EXP5_PAPER_COUNT_SQUARE_095 = 58  # detections for g(x)=x^2, alpha=0.95 (Section 4.2)

# ---------------------------------------------------------------- exp 6
GES_COMPARE_ALPHA = 0.95  # confidence level of both GES detectors in Figure 3 / Table 1
MZ_WINDOW = 30  # modified Z-score rolling window (Section 4.2)
MZ_THRESHOLD = 3.0  # anomaly if |Z| >= 3 (Section 4.2)
MZ_CONSTANT = 0.6745  # Iglewicz-Hoaglin scaling constant; not specified in the paper
POT_WINDOW = 180  # POT rolling window (Section 4.2)
POT_INIT_QUANTILE = 0.90  # initial threshold quantile (Section 4.2)
POT_ANOMALY_QUANTILE = 0.99  # anomaly threshold quantile (Section 4.2)
IF_WINDOW = 180  # Isolation Forest rolling window (Section 4.2)
IF_SCORE_THRESHOLD = 0.7  # anomaly if original Isolation Forest score exceeds 0.7 (Section 4.2)
IF_N_ESTIMATORS = 100  # trees; not specified in the paper
IF_SEED = 0  # random_state of Isolation Forest; not specified in the paper
EXP6_METHODS = ["GES-linear", "GES-square", "Isolation Forest", "Modified Z-score", "POT"]  # row/column order of Table 1
EXP6_PAPER_TOTALS = [69, 58, 49, 110, 156]  # Table 1 diagonal, in the order of EXP6_METHODS
EXP6_REF_INCLUDES_CURRENT = False  # comparators use the preceding W observations as reference; not specified in the paper

# ---------------------------------------------------------------- exp 7
VIX_YAHOO_TICKER = "^VIX"  # Yahoo Finance symbol of the CBOE Volatility Index
VIX_START = "2018-01-01"  # first date of the VIX sample (Section 4.3: 2018 to 2024)
VIX_WARMUP_START = "2017-08-01"  # earlier history used only as reference window for the first 2018 dates (>= 89 trading days before VIX_START); not specified in the paper
VIX_END = "2024-12-31"  # last date of the VIX sample (Section 4.3: 2018 to 2024)
VIX_ALPHA = 0.95  # confidence level (Section 4.3)
VIX_DISTORTION = "square"  # g1(x)=x^2 (Section 4.3)
VIX_WINDOW = 30  # d; not specified for VIX in the paper, the Bitcoin value is used
VIX_WINDOW_SENSITIVITY = [10, 20, 30, 60, 90]  # alternative window sizes for the sensitivity analysis
VIX_PAPER_YEARS = [2018, 2020, 2022, 2024]  # years for which counts are listed beside Figure 4
VIX_PAPER_YEAR_COUNTS = [15, 18, 22, 14]  # anomalies per year in VIX_PAPER_YEARS (beside Figure 4)
VIX_EPISODE_NAMES = ["Feb 2018 sell-off", "COVID-19 2020", "2021-2022 uncertainty", "Aug 2024 surge"]  # named episodes of Section 4.3
VIX_EPISODE_STARTS = ["2018-01-26", "2020-02-15", "2021-01-01", "2024-07-25"]  # episode start dates (inclusive); window around the named event, not specified in the paper
VIX_EPISODE_ENDS = ["2018-02-28", "2020-04-30", "2022-12-31", "2024-08-15"]  # episode end dates (inclusive)
