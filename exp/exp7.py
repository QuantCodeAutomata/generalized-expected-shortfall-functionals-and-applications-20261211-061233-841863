"""Exp 7: generalized-ES anomaly detection in daily VIX highs, 2018-2024 (Section 4.3, Figure 4).

Run: python -m exp.exp7
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_vix_highs
from src import config
from src.anomaly import ges_detect, ges_thresholds
from src.report import save_table


def episode_table(flag: pd.Series) -> pd.DataFrame:
    rows = []
    in_any = pd.Series(False, index=flag.index)
    for name, s, e in zip(config.VIX_EPISODE_NAMES, config.VIX_EPISODE_STARTS, config.VIX_EPISODE_ENDS):
        m = (flag.index >= s) & (flag.index <= e)
        in_any |= m
        rows.append({"episode": name, "start": s, "end": e, "n_detections": int(flag[m].sum()),
                     "first_detection": str(flag.index[m & flag.values][0].date()) if (m & flag.values).any() else ""})
    rows.append({"episode": "outside named episodes", "start": "", "end": "", "n_detections": int(flag[~in_any].sum()),
                 "first_detection": ""})
    return pd.DataFrame(rows)


def sensitivity(high: pd.Series) -> pd.DataFrame:
    rows = []
    for d in config.VIX_WINDOW_SENSITIVITY:
        f = ges_detect(high, d, config.VIX_ALPHA, config.VIX_DISTORTION)
        f = f[f.index >= config.VIX_START]
        ep = episode_table(f)
        row = {"window_d": d, "n_detections": int(f.sum()),
               "feb_2018_detected": bool(ep.iloc[0].n_detections > 0), "covid_2020_detected": bool(ep.iloc[1].n_detections > 0),
               "episode_2021_2022_detected": bool(ep.iloc[2].n_detections > 0), "aug_2024_detected": bool(ep.iloc[3].n_detections > 0),
               "outside_named_episodes": int(ep.iloc[4].n_detections),
               "feb_2_2018_flagged": bool(f.get(pd.Timestamp("2018-02-02"), False)),
               "n_equal_rolling_max_rule": None}
        n = d - 1
        w_max = high.rolling(n).max().shift(1)
        row["n_equal_rolling_max_rule"] = int(((high > w_max) & w_max.notna())[high.index >= config.VIX_START].sum())
        row["threshold_equals_rolling_max"] = bool(
            np.allclose(ges_thresholds(high, d, config.VIX_ALPHA, config.VIX_DISTORTION).dropna(), w_max.dropna()))
        rows.append(row)
    return pd.DataFrame(rows)


def lookahead_check(high: pd.Series) -> bool:
    """Perturbing v_t and all later values must leave the threshold I_t unchanged (strictly causal)."""
    base = ges_thresholds(high, config.VIX_WINDOW, config.VIX_ALPHA, config.VIX_DISTORTION)
    t = len(high) // 2
    pert = high.copy()
    pert.iloc[t:] = pert.iloc[t:] * 3.0 + 7.0
    alt = ges_thresholds(pert, config.VIX_WINDOW, config.VIX_ALPHA, config.VIX_DISTORTION)
    return bool(np.allclose(base.iloc[: t + 1].dropna(), alt.iloc[: t + 1].dropna()))


def plot_figure(high: pd.Series, flag: pd.Series, path: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(high.index, high.values, color="0.5", lw=0.7, label="VIX daily high")
    ax.scatter(high.index[flag.values], high[flag.values], color="red", s=12, label=f"anomalies ({int(flag.sum())})")
    ax.axvspan(pd.Timestamp("2020-02-15"), pd.Timestamp("2020-04-30"), color="orange", alpha=0.2, label="COVID-19 turmoil")
    ax.set_xlabel("date")
    ax.set_ylabel("VIX daily high")
    ax.set_title(r"Generalized-ES anomalies in VIX daily highs, $g(x)=x^2$, $\alpha$=0.95, d=30")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    high_all, meta = load_vix_highs(config.VIX_WARMUP_START, config.VIX_END)
    in_sample = high_all.index >= config.VIX_START
    flag = ges_detect(high_all, config.VIX_WINDOW, config.VIX_ALPHA, config.VIX_DISTORTION)[in_sample]
    high = high_all[in_sample]
    ep, sens = episode_table(flag), sensitivity(high_all)
    years = pd.DataFrame([{"year": y, "n_detections": int(flag[flag.index.year == y].sum()),
                           "paper_count": c if y in config.VIX_PAPER_YEARS else None}
                          for y, c in zip(range(2018, 2025), [None] * 7)])
    for y, c in zip(config.VIX_PAPER_YEARS, config.VIX_PAPER_YEAR_COUNTS):
        years.loc[years.year == y, "paper_count"] = c
    summary = pd.DataFrame([{**{k: meta[k] for k in ("source",)},
                             "n_detections": int(flag.sum()),
                             "feb_2_2018_flagged": bool(flag.get(pd.Timestamp("2018-02-02"), False)),
                             "threshold_equals_rolling_29d_max": bool(sens.loc[sens.window_d == 30, "threshold_equals_rolling_max"].iloc[0]),
                             "no_lookahead": lookahead_check(high_all), "sample_rows": int(len(high)),
                             "first_sample_date": str(high.index[0].date())}])
    for name, df in [("exp7_summary", summary), ("exp7_episodes", ep), ("exp7_window_sensitivity", sens),
                     ("exp7_detections_per_year", years)]:
        save_table(df, name)
    plot_figure(high, flag, "results/exp7_figure4.png")
    pd.set_option("display.width", 220)
    for df in (summary, ep, sens, years):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
