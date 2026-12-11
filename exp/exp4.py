"""Exp 4: geometry of two-dimensional generalized-ES unit sublevel sets (Figure 1, Example 3.9, Props. 3.7-3.8).

Run: python -m exp.exp4
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.dual import halfspace_matrix
from src.ges import effective_weights, ges_from_weights, get_distortion
from src.norm_checks import weights_sorted
from src.report import save_table

SQ2 = np.sqrt(2.0)
PANELS = [  # (panel label, distortion, title, alphas)
    ("a", "square", r"$g_1(u)=u^2$", config.EXP4_ALPHAS_G1),
    ("b", "identity", r"$g_2(u)=u$", config.EXP4_ALPHAS_G2),
    ("c", "sqrt", r"$g_3(u)=\sqrt{u}$", [0.0, SQ2 - 1.0, 2.0 - SQ2, SQ2 / 2.0]),
]
# intercepts printed in the paper's Figure 1 table (rounded) per panel / alpha index
PAPER_INTERCEPTS = {"a": [1.33, 1.17, 1.07, 1.0], "b": [2.0, 1.6, 1.2, 1.0], "c": [3.4, 2.0, 1.4, 1.0]}


def weights_2d(gname: str, alpha: float) -> np.ndarray:
    return effective_weights(get_distortion(gname), 2, alpha)


def unit_vectors(m: int) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * np.pi, m)
    return np.stack([np.cos(th), np.sin(th)], axis=1)


def boundary(w: np.ndarray, m: int = config.EXP4_THETA_POINTS) -> np.ndarray:
    """Radial boundary r(theta) (u) with r = 1/<<u>>, u = (cos, sin); returns (m, 2) points."""
    u = unit_vectors(m)
    r = 1.0 / ges_from_weights(u, w)
    return u * r[:, None]


def halfspace_radius(w: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Boundary radius of {x : v x <= 1 for all v_{pi,s}} (Proposition 3.7) in directions u."""
    A = halfspace_matrix(w)
    return 1.0 / np.max(u @ A.T, axis=1)


def vertex_table() -> pd.DataFrame:
    rows = []
    for label, gname, _, alphas in PANELS:
        for k, a in enumerate(alphas):
            w = weights_2d(gname, a)
            xint = 1.0 / w[1]
            sorted_ok = weights_sorted(w)
            # midpoint of the two axis intercepts (xint,0), (0,xint)
            mid = np.array([xint / 2.0, xint / 2.0])
            mid_val = float(ges_from_weights(mid, w))
            row = {"panel": label, "g": gname, "alpha": a, "w1": w[0], "w2": w[1],
                   "axis_intercept": xint, "paper_intercept_rounded": PAPER_INTERCEPTS[label][k],
                   "abs_diff_to_paper_rounded": abs(xint - PAPER_INTERCEPTS[label][k]),
                   "diagonal_value_at_(1,1)": float(ges_from_weights(np.array([1.0, 1.0]), w)),
                   "convex_by_prop_3_8": sorted_ok, "midpoint_of_intercepts_value": mid_val,
                   "midpoint_outside_set": mid_val > 1.0 + 1e-12}
            if sorted_ok:
                u = unit_vectors(config.EXP4_HALFSPACE_DIRECTIONS)
                row["halfspace_vs_functional_max_radius_diff"] = float(
                    np.max(np.abs(halfspace_radius(w, u) - 1.0 / ges_from_weights(u, w))))
            else:
                row["halfspace_vs_functional_max_radius_diff"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def lp_table() -> pd.DataFrame:
    rows = []
    for p in config.EXP4_P_VALUES:
        inter = 2.0 ** (1.0 / p) if np.isfinite(p) else 1.0
        diag = ((1 + 1) / 2.0) ** (1.0 / p) if np.isfinite(p) else 1.0
        rows.append({"p": p, "axis_intercept": inter, "value_at_(1,1)": diag})
    return pd.DataFrame(rows)


def threshold_scan() -> pd.DataFrame:
    """g3 = sqrt, alpha in [0, sqrt(2)/2): the set is convex (w1 <= w2) iff alpha >= sqrt(2)-1 (Proposition 3.8)."""
    alphas = np.linspace(0.0, SQ2 / 2.0, config.EXP4_THRESHOLD_SCAN_POINTS, endpoint=False)
    rng = np.random.default_rng(config.SEED + 4)
    rows = []
    for a in alphas:
        w = weights_2d("sqrt", float(a))
        pts = boundary(w, 721)
        i, j = rng.integers(0, len(pts), size=(2, 400))
        mid = 0.5 * (pts[i] + pts[j])
        convex_numeric = bool(np.all(ges_from_weights(mid, w) <= 1.0 + 1e-9))
        rows.append({"alpha": float(a), "w1_le_w2": weights_sorted(w), "convex_by_midpoint_test": convex_numeric})
    df = pd.DataFrame(rows)
    return df


def plot_figure(path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    colors = ["tab:red", "tab:orange", "tab:green", "tab:blue"]
    for ax, (label, gname, title, alphas) in zip(axes.flat[:3], PANELS):
        for col, a in zip(colors, alphas):
            pts = boundary(weights_2d(gname, a))
            ax.plot(pts[:, 0], pts[:, 1], color=col, label=rf"$\alpha$={a:.4g}")
        ax.set_title(f"({label}) {title}")
    for ax, p, col in zip([axes.flat[3]] * 4, config.EXP4_P_VALUES, colors):
        if np.isfinite(p):
            th = np.linspace(0, 2 * np.pi, 2001)
            c, s = np.cos(th), np.sin(th)
            r = 2.0 ** (1.0 / p) / (np.abs(c) ** p + np.abs(s) ** p) ** (1.0 / p)
            ax.plot(r * c, r * s, color=col, label=f"p={p:.4g}")
        else:
            ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color=col, label=r"p=$\infty$")
    axes.flat[3].set_title(r"(d) scaled $L_p^S$ unit balls")
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_xlim(-3.7, 3.7)
        ax.set_ylim(-3.7, 3.7)
    fig.suptitle(r"Unit sublevel sets $\{x\in\mathbb{R}^2:\ \langle\langle x\rangle\rangle_\alpha^g\leq 1\}$")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    vt, lp, scan = vertex_table(), lp_table(), threshold_scan()
    save_table(vt, "exp4_vertices")
    save_table(lp, "exp4_lp_balls")
    below, above = scan[scan.alpha < SQ2 - 1 - 1e-9], scan[scan.alpha >= SQ2 - 1 - 1e-12]
    summary = pd.DataFrame([{
        "alphas_below_threshold": len(below), "nonconvex_below": int((~below.convex_by_midpoint_test).sum()),
        "prop38_unsorted_below": int((~below.w1_le_w2).sum()),
        "alphas_above_threshold": len(above), "nonconvex_above": int((~above.convex_by_midpoint_test).sum()),
        "prop38_sorted_above": int(above.w1_le_w2.sum())}])
    save_table(summary, "exp4_threshold_scan")
    plot_figure("results/exp4_figure1.png")
    pd.set_option("display.width", 220)
    print(vt.to_string(index=False))
    print(lp.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
