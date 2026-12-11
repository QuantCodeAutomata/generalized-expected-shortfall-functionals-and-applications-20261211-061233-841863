"""Exp 5: generalized-ES rolling-window anomaly detection in daily Bitcoin returns (Section 4.1, Figure 2).

Run: python -m exp.exp5
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_btc_returns
from src import config
from src.anomaly import ges_detect, ges_thresholds
from src.report import save_table


def run_detectors(returns: pd.Series) -> tuple[dict, dict]:
    """Thresholds and detection flags for every (distortion, alpha) configuration."""
    thr, flags = {}, {}
    for g in config.GES_DISTORTIONS:
        for a in config.GES_ALPHAS:
            thr[(g, a)] = ges_thresholds(returns, config.GES_WINDOW, a, g)
            flags[(g, a)] = ges_detect(returns, config.GES_WINDOW, a, g)
    return thr, flags


def structural_checks(returns: pd.Series, thr: dict, flags: dict) -> pd.DataFrame:
    n = config.GES_WINDOW - 1
    roll_max = returns.abs().rolling(n).max().shift(1)
    rows = []
    for a in config.GES_ALPHAS:
        sq, idn = thr[("square", a)], thr[("identity", a)]
        valid = sq.notna()
        rows.append({
            "alpha": a,
            "min_threshold_square_minus_identity": float((sq - idn)[valid].min()),
            "square_detections_subset_of_identity": bool((flags[("square", a)] & ~flags[("identity", a)]).sum() == 0),
            "n_identity": int(flags[("identity", a)].sum()), "n_square": int(flags[("square", a)].sum()),
            "n_common": int((flags[("identity", a)] & flags[("square", a)]).sum()),
            "square_threshold_equals_rolling_max": bool(np.allclose(sq[valid], roll_max[valid])),
            "identity_threshold_equals_rolling_max": bool(np.allclose(idn[valid], roll_max[valid])),
        })
    out = pd.DataFrame(rows)
    return out


def monotonicity(flags: dict) -> pd.DataFrame:
    rows = []
    for g in config.GES_DISTORTIONS:
        counts = [int(flags[(g, a)].sum()) for a in config.GES_ALPHAS]
        rows.append({"g": g, **{f"n_alpha_{a}": c for a, c in zip(config.GES_ALPHAS, counts)},
                     "non_increasing_in_alpha": bool(np.all(np.diff(counts) <= 0))})
    return pd.DataFrame(rows)


def paper_comparison(flags: dict) -> pd.DataFrame:
    rows = []
    for g, paper in [("identity", config.EXP5_PAPER_COUNT_IDENTITY_095), ("square", config.EXP5_PAPER_COUNT_SQUARE_095)]:
        n = int(flags[(g, 0.95)].sum())
        rows.append({"g": g, "alpha": 0.95, "count": n, "paper_count": paper,
                     "relative_difference": (n - paper) / paper})
    return pd.DataFrame(rows)


def sensitivity(close_returns: dict[str, pd.Series]) -> pd.DataFrame:
    """Counts at alpha = 0.95 for alternative return definitions (not specified in the paper)."""
    rows = []
    for name, r in close_returns.items():
        for g in ("identity", "square"):
            rows.append({"return_definition": name, "g": g, "alpha": 0.95,
                         "count": int(ges_detect(r, config.GES_WINDOW, 0.95, g).sum())})
    return pd.DataFrame(rows)


def plot_figure(returns: pd.Series, flags: dict, path: str) -> None:
    fig, axes = plt.subplots(len(config.GES_ALPHAS), 2, figsize=(14, 9), sharex=True, sharey=True)
    for i, a in enumerate(config.GES_ALPHAS):
        for j, g in enumerate(["identity", "square"]):
            ax, f = axes[i, j], flags[(g, a)]
            ax.plot(returns.index, 100 * returns.values, color="0.6", lw=0.5)
            ax.scatter(returns.index[f.values], 100 * returns[f.values], color="red", s=10,
                       label=f"anomalies ({int(f.sum())})")
            ax.set_title(rf"$g(x)={'x' if g == 'identity' else 'x^2'}$, $\alpha$={a}")
            ax.set_ylabel("daily return (%)")
            ax.legend(loc="lower left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("date")
    fig.suptitle("Generalized-ES anomalies in daily Bitcoin returns, d = 30")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    returns, meta = load_btc_returns()
    print("BTC returns:", len(returns), returns.index[0].date(), returns.index[-1].date(),
          "details:", [(d["ticker"], d.get("data_source"), d.get("warnings")) for d in meta["ticker_details"]])
    thr, flags = run_detectors(returns)
    checks, mono, comp = structural_checks(returns, thr, flags), monotonicity(flags), paper_comparison(flags)
    bars_close = returns  # simple returns are the primary definition
    log_r = np.log1p(returns)
    sens = sensitivity({"simple": bars_close, "log": log_r})
    sample = pd.DataFrame([{"n_returns": len(returns), "first_return_date": str(returns.index[0].date()),
                            "last_return_date": str(returns.index[-1].date()),
                            "data_source": meta["ticker_details"][0].get("data_source")}])
    for name, df in [("exp5_sample", sample), ("exp5_structural_checks", checks), ("exp5_monotonicity", mono),
                     ("exp5_paper_comparison", comp), ("exp5_return_definition_sensitivity", sens)]:
        save_table(df, name)
    plot_figure(returns, flags, "results/exp5_figure2.png")
    pd.set_option("display.width", 200)
    for df in (sample, checks, mono, comp, sens):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
