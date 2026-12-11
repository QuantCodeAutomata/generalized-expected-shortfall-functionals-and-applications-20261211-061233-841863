# Results — Generalized Expected-Shortfall Functionals and Applications

Paper: *Generalized Expected-Shortfall Functionals and Applications*. All numbers below are read from the files in `results/` written by the final run. Verdict rule: "reproduced" if within 10% of the paper's value (or exact/qualitative result holds), "not reproduced" if the difference exceeds 50% or a qualitative result fails, otherwise "partially reproduced". Exp1-exp4 are analytical identities verified numerically on synthetic vectors; exp5-exp7 use market data.

## Numerical verification of the generalized-ES functional and its ordered weighted representation (Definition 2.1, Proposition 2.2, Example 2.1, Proposition 2.3) — exp1
Files: `exp1_core_checks.csv`, `exp1_example_2_1.csv`, `exp1_comparison.csv`, `exp1_es_crosscheck.csv`. Vectors: Gaussian, uniform, Student-t (df 3) plus ties, zeros and dominant-component vectors, n in {2,3,5,10,29,50}, five distortions (u, u^2, u^3, sqrt u, u^{1/4}), alpha grids at 0, at every C_i, between consecutive C_i, and near 1.

| Metric | Paper / required | Result | Verdict |
|---|---|---|---|
| Minimization form vs weighted form (max relative difference) | <= 1e-9 | 2.2e-14 | reproduced |
| Weights nonnegative; max abs(sum w - 1) | >= 0; <= 1e-12 | min weight 0.0; 2.2e-16 | reproduced |
| Example 2.1: identity g, x=(0,2), y=(1,1) | 1, 1 | 1.0, 1.0 | reproduced |
| Example 2.1: g=u^2 | 3/2, 1 | 1.5, 1.0 | reproduced |
| Monotone in alpha (min increment) | >= 0 | -1.8e-15 (rounding) | reproduced |
| alpha=0 equals sum c_i abs(x)_(i); alpha=1 equals max abs(x_i) (max error) | 0 | 0.0 / 0.0 | reproduced |
| Special levels / interpolation formula (max error) | machine precision | 2.2e-14 / 2.2e-14 | reproduced |
| Comparison chain u^2 <= u <= sqrt(u), Corollary 2.4 (all cases hold) | holds | True | reproduced |
| Cross-check vs Rockafellar-Uryasev optimizer (identity g, max relative difference) | agree | 3.2e-8 (optimizer tolerance) | reproduced |

## Numerical verification of the norm characterization theorem (Theorem 3.1) and its corollaries (Corollaries 3.2, 3.3) — exp2
Files: `exp2_summary.csv`, `exp2_configurations.csv`, `exp2_counterexample_2d.csv`, `exp2_phase_transition.csv`, `exp2_linf_and_constants.csv`. 1e4 vectors and 1e5 random pairs per configuration (paper protocol sizes; the paper proves the results analytically and does not specify a sampling protocol).

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| Predicted (sorted weights) vs empirical norm status, 2334 configurations (1514 predicted norms) | zero mismatches | 0 mismatches | reproduced |
| Necessity construction of Theorem 3.1 (midpoint convexity fails iff w_{n-k} > w_{n-k+1}) | exact | 0 mismatches | reproduced |
| Convex g (u, u^2, u^3) always norms (Corollary 3.2) | all norms | all configurations predicted and empirically norms | reproduced |
| Positive-definiteness failures | 0 | 0 | reproduced |
| 2-D counterexample, g=sqrt(u), alpha=0: sum of norms | 2(1-1/sqrt 2) = 0.5858 | 0.5858; norm(x+y) = 1 > sum | reproduced |
| Phase transition sqrt(u), n=2 at alpha = sqrt 2 - 1 = 0.4142 | switch exactly at threshold | violations found at 1659 of 1659 alphas below, none among 2342 above; first sorted grid point 0.41434 | reproduced |
| Corollary 3.3 (alpha >= C_{n-1} gives max abs) and constant vectors | exact | all cases ok; max constant-vector error 8.9e-16 | reproduced |

## Numerical verification of the dual norm formula (Proposition 3.5, Lemma 3.4, Corollary 3.6) — exp3
Files: `exp3_small_dims.csv` (n in 2..5, full half-space enumeration, 2000 LPs per configuration with `--full`, 10009 y vectors for closed form vs OWL), `exp3_large_dims.csv`, `exp3_standard_es.csv`.

| Metric | Required | Result | Verdict |
|---|---|---|---|
| Closed-form dual vs LP dual (max relative difference, 422 configurations) | <= 1e-7 | 1.1e-14 | reproduced |
| Closed form vs OWL dual (Lemma 3.4), n <= 5 / n in {10,29,50} (max abs) | <= 1e-12 (absolute, small scale) | 9.1e-13 / 8.7e-11 (sums of magnitude up to about 1e3; relative error stays at machine precision) | reproduced |
| Corollary 3.6 (identity g) max abs difference | 0 | 4.4e-11 | reproduced |
| C_{n-1} <= alpha < 1 gives dual = L1 norm | exact | True in all configurations | reproduced |
| Hoelder violations; tightness gap at LP optimum | 0; 0 | 0; 1.5e-12 | reproduced |

## Geometry and convexity of two-dimensional generalized-ES unit sublevel sets: Figure 1 and Example 3.9 — exp4
Files: `exp4_figure1.png`, `exp4_vertices.csv`, `exp4_threshold_scan.csv`, `exp4_lp_balls.csv`.

| Item | Paper (Figure 1 table) | Result | Verdict |
|---|---|---|---|
| (a) g=u^2, alpha 0 / 0.125 / 0.2 / 0.25: intercepts | 1.33 / 1.17 / 1.07 / 1 | 4/3 / 7/6 / 16/15 / 1 (differences to the rounded values at most 0.0033) | reproduced |
| (b) g=u, alpha 0 / 0.2 / 0.4 / 0.5 | 2 / 1.6 / 1.2 / 1 | identical | reproduced |
| (c) g=sqrt u, alpha 0 / sqrt2-1 / 2-sqrt2 / sqrt2/2 | 3.4 / 2 / 1.4 / 1 | 3.4142 / 2 / 1.4142 / 1 | reproduced |
| (c) at alpha=0 midpoint of intercepts lies outside the set | outside | functional value 1.707 > 1 | reproduced |
| Convex iff w_1 <= w_2 (Proposition 3.8); threshold scan | exact | 1173 alphas below sqrt2-1 all nonconvex, 828 above all convex, matching the weight criterion | reproduced |
| Half-space representation (Proposition 3.7) vs functional | equal | max radius difference <= 6.7e-16 | reproduced |
| (d) scaled L_p^S intercepts p=1,2,e,inf | 2 / 1.41 / 1.3 / 1 | 2 / 1.4142 / 1.2905 / 1 | reproduced |

## Generalized-ES rolling-window point-anomaly detection in daily Bitcoin returns, 2020-2024 (Section 4.1, Figure 2) — exp5
Files: `exp5_figure2.png`, `exp5_sample.csv`, `exp5_structural_checks.csv`, `exp5_monotonicity.csv`, `exp5_paper_comparison.csv`, `exp5_return_definition_sensitivity.csv`. Window d=30 (previous 29 returns), simple daily returns of the Bitcoin/USD daily close, 1826 returns from 2020-01-02 to 2024-12-31.

| alpha | identity detections | quadratic detections |
|---|---|---|
| 0.90 | 99 | 69 |
| 0.95 | 69 | 62 |
| 0.99 | 62 | 62 |

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| Detections, identity g, alpha=0.95 | 69 | 69 | reproduced |
| Detections, quadratic g, alpha=0.95 | 58 | 62 (+6.9%) | reproduced |
| Quadratic detections nested in identity detections; threshold ordering | holds | holds at every alpha; min threshold difference >= 0 (0 at alpha=0.99) | reproduced |
| Counts non-increasing in alpha | holds | holds for both distortions | reproduced |
| alpha=0.99 identical sets equal to rolling-max exceedances; quadratic alpha=0.95 threshold equals rolling max | holds | True / True | reproduced |

With logarithmic returns the alpha=0.95 counts are 76 (identity) and 61 (quadratic); see `exp5_return_definition_sensitivity.csv`. The paper's per-date tables of Figure 2 are not legible, so only counts are compared.

## Comparison of generalized-ES anomaly detection with modified Z-score, POT, and Isolation Forest on Bitcoin returns (Section 4.2, Figure 3, Table 1) — exp6
Files: `exp6_figure3.png`, `exp6_table1_counts.csv`, `exp6_table1_percent.csv` (percentages relative to the column method's total), `exp6_paper_comparison.csv`, `exp6_summary.csv`. Comparators use the preceding W observations (excluding the evaluated one) as reference window.

| Method | Paper total | Result | Rel. diff. | Verdict |
|---|---|---|---|---|
| GES-linear | 69 | 69 | 0% | reproduced |
| GES-square | 58 | 62 | +6.9% | reproduced |
| Modified Z-score | 110 | 104 | -5.5% | reproduced |
| Isolation Forest | 49 | 37 | -24.5% | partially reproduced |
| POT | 156 | 40 | -74.4% | not reproduced |

| Pair (row, column) | Paper overlap | Result | Verdict |
|---|---|---|---|
| GES-linear, GES-square | 58 | 62 | reproduced (+6.9%) |
| GES-linear, Modified Z-score | 56 | 56 | reproduced |
| GES-square, Modified Z-score | 51 | 54 | reproduced (+5.9%) |
| GES-linear, Isolation Forest | 34 | 27 | partially reproduced (-20.6%) |
| GES-linear, POT | 41 | 27 | partially reproduced (-34.1%) |
| GES-square, Isolation Forest | 31 | 26 | partially reproduced (-16.1%) |
| GES-square, POT | 35 | 25 | partially reproduced (-28.6%) |
| Isolation Forest, Modified Z-score | 42 | 34 | partially reproduced (-19.0%) |
| Isolation Forest, POT | 22 | 33 | partially reproduced (+50.0%) |
| Modified Z-score, POT | 51 | 35 | partially reproduced (-31.4%) |

Qualitative results: complete inclusion of GES-square detections in GES-linear detections holds (reproduced). The paper's ordering of totals POT > modified Z-score > GES-linear > GES-square > Isolation Forest does not hold: here modified Z-score > GES-linear > GES-square > POT > Isolation Forest (not reproduced, driven by POT). The comparison is descriptive; no anomaly labels exist.

## Generalized-ES anomaly detection in daily VIX highs, 2018-2024 (Section 4.3, Figure 4) — exp7
Files: `exp7_figure4.png`, `exp7_summary.csv`, `exp7_episodes.csv`, `exp7_window_sensitivity.csv`, `exp7_detections_per_year.csv`. Quadratic g, alpha=0.95, d=30 (not specified for VIX in the paper; the Bitcoin value is used), 1761 daily highs from 2018-01-02, with earlier history (from 2017-08) used only as reference window for the first dates.

| Metric | Paper | Result | Verdict |
|---|---|---|---|
| Threshold equals rolling 29-day maximum (Corollary 3.3); no look-ahead | holds | True; True | reproduced |
| 2018-02-02 flagged | flagged | True | reproduced |
| Episode clustering: Feb 2018, COVID 2020, 2021-2022, Aug 2024 | detections present | 5, 11, 26, 4 detections; 63 of 109 detections fall outside the named windows | reproduced (episodes present; detections outside them are not sparse) |
| Annual counts 2018 / 2020 / 2022 / 2024 | 15 / 18 / 22 / 14 | 19 / 23 / 14 / 19 (+27% / +28% / -36% / +36%) | partially reproduced |
| Window sensitivity d in {10,20,30,60,90} | not reported | 249 / 145 / 109 / 69 / 54 detections; all four episodes detected at every d | reported |

## Deviations from the paper
- Bitcoin source: the paper does not name its source; the QuantX Dataloader series `X:BTCUSD` (data source `massive`, daily bars stamped at UTC midnight) is used, with simple returns of the close. Sample 2020-01-02 to 2024-12-31 (first return date follows the first close in 2020-01-01 to 2024-12-31 window).
- VIX source: the paper does not name its source (CBOE data implied); the CBOE index is not served by the Dataloader or entitled on Massive (`NOT_AUTHORIZED`), so daily highs come from Yahoo Finance `^VIX`. This series is the only one from a different source than the rest of the data. History from 2017-08 is loaded only as reference window.
- VIX window d=30 is assumed (not specified in the paper).
- Comparator details not specified in the paper and chosen here: modified Z-score constant 0.6745 (|Z| >= 3 on the 30 preceding observations; MAD = 0 gives no detection); POT fits a generalized Pareto distribution by maximum likelihood to the exceedances above the rolling 90th percentile of the 180 preceding observations and uses the GPD quantile estimator x_p with p = 0.99 for each tail separately; Isolation Forest (100 trees, seed 0) fitted on the 180 preceding observations, flagging when the original score 2^{-E[h]/c(n)} exceeds 0.7.
- POT gap (40 vs 156 detections) and Isolation Forest gap (37 vs 49): the cause was not identified. Three alternative readings of the unspecified POT choices were checked and none reproduces 156: including the evaluated observation in the 180-observation window (14 detections against 18 for the base reading on the first 900 observations); taking the 99th percentile of the fitted exceedance distribution added to the threshold (6 on the same slice); and an empirical window percentile without a GPD fit (44 detections at the 99th percentile, 183 at the 95th). Isolation Forest depends on unreported hyperparameters and seeds. The remaining overlap differences follow from these.
- Exp7 episode windows (e.g. 2018-01-26 to 2018-02-28) are chosen here around the named events; the paper gives no dates.
- Exp2 and exp3 sampling protocols (distributions, sample sizes, seeds) are not specified in the paper; distortions u^3 and u^{1/4} are additional to those used in the paper.

## Not reproduced
- Per-date detection tables of Figures 2-4: the paper's date tables are not legible, so detected dates cannot be compared.
- POT total and its overlaps with the other methods (see exp6): not matched.
