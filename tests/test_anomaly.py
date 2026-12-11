"""Tests for the rolling-window detectors (Section 4) and the experiment workflows in exp/."""
import numpy as np
import pandas as pd
import pytest

from exp import exp4, exp5, exp6, exp7
from src.anomaly import (ges_detect, ges_thresholds, isolation_forest_detect, modified_zscore_detect,
                         overlap_table, pot_detect)
from src.ges import effective_weights, ges_minimization, get_distortion


@pytest.fixture(scope="module")
def series() -> pd.Series:
    rng = np.random.default_rng(7)
    x = rng.standard_t(3, size=500) * 0.03
    return pd.Series(x, index=pd.bdate_range("2020-01-01", periods=500))


def test_threshold_uses_only_past_and_matches_direct_functional(series):
    thr = ges_thresholds(series, 30, 0.9, "identity")
    assert thr.iloc[:29].isna().all() and thr.iloc[29:].notna().all()
    t = 200
    direct = ges_minimization(series.iloc[t - 29:t].to_numpy(), get_distortion("identity"), 0.9)
    assert thr.iloc[t] == pytest.approx(float(direct))
    changed = series.copy()
    changed.iloc[t:] *= 10
    assert ges_thresholds(changed, 30, 0.9, "identity").iloc[t] == pytest.approx(thr.iloc[t])


def test_weight_anchors_for_n29():
    g = get_distortion("identity")
    w = effective_weights(g, 29, 0.95)
    assert w[-2:] == pytest.approx([0.3103448, 0.6896552], abs=1e-6) and (w[:-2] == 0).all()
    w90 = effective_weights(g, 29, 0.90)
    assert w90[-3:] == pytest.approx([0.3103448, 0.3448276, 0.3448276], abs=1e-6)


def test_nesting_monotonicity_and_rolling_max(series):
    cnt = {}
    for g in ("identity", "square"):
        for a in (0.90, 0.95, 0.99):
            cnt[g, a] = ges_detect(series, 30, a, g)
    for a in (0.90, 0.95, 0.99):
        assert (ges_thresholds(series, 30, a, "square").dropna() >= ges_thresholds(series, 30, a, "identity").dropna() - 1e-15).all()
        assert not (cnt["square", a] & ~cnt["identity", a]).any()
    for g in ("identity", "square"):
        assert cnt[g, 0.90].sum() >= cnt[g, 0.95].sum() >= cnt[g, 0.99].sum()
    rolling_max = series.abs().rolling(29).max().shift(1)
    assert (cnt["identity", 0.99] == cnt["square", 0.99]).all()
    assert (cnt["square", 0.95] == ((series.abs() > rolling_max) & rolling_max.notna())).all()
    assert np.allclose(ges_thresholds(series, 30, 0.95, "square").dropna(), rolling_max.dropna())


def test_short_series_rejected():
    with pytest.raises(ValueError):
        ges_thresholds(pd.Series(np.ones(10)), 30, 0.95, "identity")


def test_modified_zscore_flags_spike_and_handles_constant_window():
    x = pd.Series(np.r_[np.random.default_rng(0).normal(size=60) * 0.01, 0.5, np.zeros(40)])
    f = modified_zscore_detect(x)
    assert f.iloc[60] and not f.iloc[:30].any()


def test_pot_and_isolation_forest_flag_extreme_point():
    rng = np.random.default_rng(1)
    x = pd.Series(np.r_[rng.standard_t(4, size=250) * 0.02, 0.6, rng.standard_t(4, size=20) * 0.02])
    pf, diag = pot_detect(x)
    assert pf.iloc[250] and not pf.iloc[:180].any()
    assert isolation_forest_detect(x).iloc[250]


def test_overlap_table_column_relative_percentages(series):
    flags = {"A": ges_detect(series, 30, 0.9, "identity"), "B": ges_detect(series, 30, 0.95, "identity")}
    counts, pct = overlap_table(flags)
    assert counts.loc["A", "B"] == counts.loc["B", "A"] == flags["B"].sum()
    assert pct.loc["A", "B"] == pytest.approx(100.0)


def test_exp4_polytope_equals_boundary():
    for g, a in [("square", 0.1), ("identity", 0.3), ("sqrt", 0.5)]:
        w = exp4.weights_2d(g, a)
        u = exp4.unit_vectors(360)
        r = 1 / (np.sort(np.abs(u), axis=1) @ w)
        assert np.allclose(r, exp4.halfspace_radius(w, u))


def test_exp6_comparison_table_layout(series):
    flags = {m: ges_detect(series, 30, 0.9, "identity") for m in exp6.config.EXP6_METHODS}
    counts, _ = overlap_table(flags)
    comp = exp6.comparison_table(counts)
    assert len(comp) == 10 + len(exp6.config.EXP6_METHODS)


def test_exp7_episode_and_lookahead(series):
    high = series.abs() * 100 + 15
    assert exp7.lookahead_check(high)
    ep = exp7.episode_table(ges_detect(high, 30, 0.95, "square"))
    assert ep.n_detections.sum() == ges_detect(high, 30, 0.95, "square").sum()


@pytest.mark.market_data
def test_btc_slice_detector_properties(btc_slice):
    assert len(btc_slice) > 300 and btc_slice.abs().max() < 1
    f1, f2 = (ges_detect(btc_slice, 30, 0.95, g) for g in ("identity", "square"))
    assert not (f2 & ~f1).any()


@pytest.mark.market_data
def test_vix_slice_threshold_is_rolling_max(vix_slice):
    thr = ges_thresholds(vix_slice, 30, 0.95, "square").dropna()
    assert np.allclose(thr, vix_slice.rolling(29).max().shift(1).dropna())
