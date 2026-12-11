"""Rolling-window point-anomaly detectors (paper Section 4).

Public signatures
-----------------
ges_thresholds(values, window, alpha, distortion) -> pd.Series
    I_t = <<v_{t-d+1:t-1}>>_alpha^g from the previous d-1 observations (NaN for the first d-1 dates).
ges_detect(values, window, alpha, distortion) -> pd.Series[bool]
    |v_t| > I_t.
modified_zscore_detect(values, window, threshold, constant) -> pd.Series[bool]
pot_detect(values, window, init_quantile, anomaly_quantile) -> tuple[pd.Series[bool], dict]
isolation_forest_detect(values, window, score_threshold, n_estimators, seed) -> pd.Series[bool]

Comparator windows are the W observations preceding the evaluated date (the current
observation is not part of its own reference window).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import genpareto
from sklearn.ensemble import IsolationForest

from src import config
from src.ges import effective_weights, get_distortion


def _reference_windows(values: np.ndarray, n: int) -> np.ndarray:
    """Matrix (T-n, n) whose row k holds values[k : k+n], the n observations preceding date k+n."""
    return sliding_window_view(values, n)[:-1]


def ges_thresholds(values: pd.Series, window: int, alpha: float, distortion: str) -> pd.Series:
    """Generalized-ES threshold I_t on the previous d-1 = window-1 observations (Section 4).

    The threshold is sum_i w_i(alpha, g) |x|_(i) over the ordered absolute reference values (eq. 2.5).
    """
    n = window - 1
    if n < 1 or len(values) <= n:
        raise ValueError("series shorter than the reference window")
    w = effective_weights(get_distortion(distortion), n, alpha)
    ref = np.sort(np.abs(_reference_windows(values.to_numpy(float), n)), axis=1)
    out = np.full(len(values), np.nan)
    out[n:] = ref @ w
    return pd.Series(out, index=values.index, name=f"I_{distortion}_{alpha}")


def ges_detect(values: pd.Series, window: int, alpha: float, distortion: str) -> pd.Series:
    """Flag |v_t| > I_t; dates without a full reference window are not flagged."""
    thr = ges_thresholds(values, window, alpha, distortion)
    flag = (values.abs() > thr) & thr.notna()
    return flag.rename(f"GES_{distortion}_{alpha}")


def modified_zscore_detect(values: pd.Series, window: int = config.MZ_WINDOW,
                           threshold: float = config.MZ_THRESHOLD,
                           constant: float = config.MZ_CONSTANT) -> pd.Series:
    """Modified Z-score Z_t = c (v_t - median) / MAD on the preceding window; flag |Z_t| >= threshold.

    Windows with MAD = 0 are not flagged (the score is undefined).
    """
    ref = _reference_windows(values.to_numpy(float), window)
    med = np.median(ref, axis=1)
    mad = np.median(np.abs(ref - med[:, None]), axis=1)
    v = values.to_numpy(float)[window:]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = constant * (v - med) / mad
    flag = np.zeros(len(values), dtype=bool)
    flag[window:] = (mad > 0) & (np.abs(z) >= threshold)
    return pd.Series(flag, index=values.index, name="Modified Z-score")


def gpd_threshold(sample: np.ndarray, init_quantile: float, anomaly_quantile: float) -> tuple[float, bool]:
    """Peaks-over-threshold quantile estimate for the upper tail of ``sample``.

    u = init_quantile of the sample; GPD (xi, sigma) fitted by maximum likelihood to the
    exceedances; x_p = u + sigma/xi [ (N/N_u (1-p))^(-xi) - 1 ] (u - sigma log(N/N_u (1-p)) if xi = 0).
    Returns (threshold, fitted); falls back to the empirical anomaly quantile when fewer than
    3 distinct exceedances exist or the fit fails.
    """
    u = np.quantile(sample, init_quantile)
    exc = sample[sample > u] - u
    if len(np.unique(exc)) >= 3:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                xi, _, sigma = genpareto.fit(exc, floc=0.0)
            if np.isfinite(xi) and np.isfinite(sigma) and sigma > 0:
                ratio = len(sample) / len(exc) * (1.0 - anomaly_quantile)
                if abs(xi) < 1e-9:
                    return float(u - sigma * np.log(ratio)), True
                return float(u + sigma / xi * (ratio ** (-xi) - 1.0)), True
        except (RuntimeError, FloatingPointError, ValueError):
            pass
    return float(np.quantile(sample, anomaly_quantile)), False


def pot_detect(values: pd.Series, window: int = config.POT_WINDOW,
               init_quantile: float = config.POT_INIT_QUANTILE,
               anomaly_quantile: float = config.POT_ANOMALY_QUANTILE) -> tuple[pd.Series, dict]:
    """Rolling POT detector, upper tail on v and lower tail on -v (separately).

    Returns the boolean flags and diagnostics (number of fallback thresholds per tail).
    """
    ref = _reference_windows(values.to_numpy(float), window)
    v = values.to_numpy(float)
    flag = np.zeros(len(v), dtype=bool)
    fallback = {"upper": 0, "lower": 0}
    for k in range(ref.shape[0]):
        t = k + window
        up, ok_up = gpd_threshold(ref[k], init_quantile, anomaly_quantile)
        lo, ok_lo = gpd_threshold(-ref[k], init_quantile, anomaly_quantile)
        fallback["upper"] += int(not ok_up)
        fallback["lower"] += int(not ok_lo)
        flag[t] = (v[t] > up) or (-v[t] > lo)
    fallback["windows"] = int(ref.shape[0])
    return pd.Series(flag, index=values.index, name="POT"), fallback


def isolation_forest_detect(values: pd.Series, window: int = config.IF_WINDOW,
                            score_threshold: float = config.IF_SCORE_THRESHOLD,
                            n_estimators: int = config.IF_N_ESTIMATORS,
                            seed: int = config.IF_SEED) -> pd.Series:
    """Rolling Isolation Forest: fit on the preceding window, flag score s(v_t) > threshold.

    s = 2^(-E[h]/c(n)) is the original score of Liu et al. (2008); scikit-learn's
    score_samples returns -s.
    """
    ref = _reference_windows(values.to_numpy(float), window)
    v = values.to_numpy(float)
    flag = np.zeros(len(v), dtype=bool)
    for k in range(ref.shape[0]):
        t = k + window
        model = IsolationForest(n_estimators=n_estimators, random_state=seed)
        model.fit(ref[k].reshape(-1, 1))
        flag[t] = (-model.score_samples(np.array([[v[t]]]))[0]) > score_threshold
    return pd.Series(flag, index=values.index, name="Isolation Forest")


def overlap_table(flags: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 1 layout: counts (diagonal = totals) and column-relative percentages of common detections."""
    names = list(flags)
    counts = pd.DataFrame(0, index=names, columns=names, dtype=int)
    pct = pd.DataFrame(np.nan, index=names, columns=names)
    for r in names:
        for c in names:
            counts.loc[r, c] = int((flags[r] & flags[c]).sum())
            if r != c:
                total_c = int(flags[c].sum())
                pct.loc[r, c] = 100.0 * counts.loc[r, c] / total_c if total_c else np.nan
    return counts, pct
