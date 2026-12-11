"""Exp 6: generalized-ES detection versus modified Z-score, POT and Isolation Forest on Bitcoin returns
(Section 4.2, Figure 3, Table 1).

Run: python -m exp.exp6
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_btc_returns
from src import config
from src.anomaly import (ges_detect, isolation_forest_detect, modified_zscore_detect, overlap_table, pot_detect)
from src.report import save_table

# Table 1 of the paper: off-diagonal pairwise overlaps (row method, column method)
PAPER_OVERLAPS = {("GES-linear", "GES-square"): 58, ("GES-linear", "Isolation Forest"): 34,
                  ("GES-linear", "Modified Z-score"): 56, ("GES-linear", "POT"): 41,
                  ("GES-square", "Isolation Forest"): 31, ("GES-square", "Modified Z-score"): 51,
                  ("GES-square", "POT"): 35, ("Isolation Forest", "Modified Z-score"): 42,
                  ("Isolation Forest", "POT"): 22, ("Modified Z-score", "POT"): 51}


def detect_all(returns: pd.Series) -> tuple[dict, dict]:
    a, d = config.GES_COMPARE_ALPHA, config.GES_WINDOW
    pot_flags, pot_diag = pot_detect(returns)
    flags = {"GES-linear": ges_detect(returns, d, a, "identity"),
             "GES-square": ges_detect(returns, d, a, "square"),
             "Isolation Forest": isolation_forest_detect(returns),
             "Modified Z-score": modified_zscore_detect(returns),
             "POT": pot_flags}
    return flags, pot_diag


def comparison_table(counts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (r, c), paper in PAPER_OVERLAPS.items():
        n = int(counts.loc[r, c])
        rows.append({"row": r, "column": c, "overlap": n, "paper_overlap": paper,
                     "relative_difference": (n - paper) / paper})
    for m, paper in zip(config.EXP6_METHODS, config.EXP6_PAPER_TOTALS):
        n = int(counts.loc[m, m])
        rows.append({"row": m, "column": m, "overlap": n, "paper_overlap": paper,
                     "relative_difference": (n - paper) / paper})
    return pd.DataFrame(rows)


def plot_figure(returns: pd.Series, flags: dict, path: str) -> None:
    fig, axes = plt.subplots(len(flags), 1, figsize=(13, 11), sharex=True, sharey=True)
    for ax, (name, f) in zip(axes, flags.items()):
        ax.plot(returns.index, 100 * returns.values, color="0.6", lw=0.5)
        ax.scatter(returns.index[f.values], 100 * returns[f.values], color="red", s=9, label=f"{name} ({int(f.sum())})")
        ax.set_ylabel("return (%)")
        ax.legend(loc="lower left", fontsize=8)
    axes[-1].set_xlabel("date")
    fig.suptitle("Detected anomalies in daily Bitcoin returns by method")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    returns, _ = load_btc_returns()
    flags, pot_diag = detect_all(returns)
    ev = flags  # each method is evaluated wherever its own reference window is complete
    counts, pct = overlap_table(ev)
    nesting_ok = bool((ev["GES-square"] & ~ev["GES-linear"]).sum() == 0)
    comp = comparison_table(counts)
    ordering = list(counts.values.diagonal().argsort()[::-1])
    save_table(counts, "exp6_table1_counts", index=True)
    save_table(pct.round(1), "exp6_table1_percent", index=True)
    save_table(comp, "exp6_paper_comparison")
    save_table(pd.DataFrame([{"n_returns": len(returns),
                              "ges_square_subset_of_ges_linear": nesting_ok,
                              "pot_fallback_upper": pot_diag["upper"], "pot_fallback_lower": pot_diag["lower"],
                              "pot_windows": pot_diag["windows"],
                              "ordering_by_total_desc": " > ".join(counts.index[ordering])}]), "exp6_summary")
    plot_figure(returns, ev, "results/exp6_figure3.png")
    pd.set_option("display.width", 200)
    print(counts.to_string())
    print(pct.round(0).to_string())
    print(comp.to_string(index=False))
    print("nesting:", nesting_ok, " pot diag:", pot_diag, " ordering:", [counts.index[i] for i in ordering])


if __name__ == "__main__":
    main()
