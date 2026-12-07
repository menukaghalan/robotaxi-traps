"""Figures for the H2 test. Run src/h2_amplification.py first, then:

    python src/h2_figures.py        -> outputs/figures/h2_*.png

    h2_amplification_by_role.png   A for every study-area intersection, by trap role
    h2_detector_auc.png            AUC of A vs degree and plain PageRank, every label
    h2_city_auc.png                hard-trap AUC per city: A vs low out-degree
    h2_escape_vs_amplification.png why A misses "slow to leave" intersections
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from h2_amplification import NO_INFLOW_A, NODES, PRIMARY, TAB
from pagerank_figures import FIG, GRID, INK, INK2, ROLE_COLOR, SURFACE  # shared style and palette

TRAP, BLUE, NEUTRAL = ROLE_COLOR["trap"], ROLE_COLOR["core"], "#9a9890"
DETECTORS = {PRIMARY: (TRAP, "A = PR(0.99) / PR(0.85)"),
             "low out-degree": (BLUE, "low out-degree"),
             "PageRank 0.85": (NEUTRAL, "PageRank, d = 0.85")}
ROLE_ORDER = [("trap sink", "Trap sink\n(can drive in, never out)"),
              ("trap feeder", "Trap feeder\n(road into a sink)"),
              ("isolated fragment", "Isolated fragment\n(no way in or out)"),
              ("no way in", "No way in\n(not a trap)"),
              ("normal", "Normal intersection")]


def fig_by_role(t: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, (role, label) in enumerate(ROLE_ORDER):
        a = t.loc[t["role"] == role, "amp_099"].to_numpy()
        trap = role in ("trap sink", "trap feeder", "isolated fragment")
        alpha = 0.05 if len(a) > 5000 else 0.6
        ax.scatter(a, i + rng.uniform(-0.28, 0.28, len(a)), s=9 if trap else 4, alpha=alpha,
                   color=TRAP if trap else NEUTRAL, linewidths=0, rasterized=True)
        ax.text(1.02, i, f"n = {len(a):,}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=10, color=INK2)
    for x, text in ((NO_INFLOW_A, "1/15: nothing\ndrives in"), (1.0, "1: rank\nunchanged")):
        ax.axvline(x, color=INK2, lw=1, ls="--", zorder=0)
        ax.text(x, -0.75, text, ha="center", va="top", fontsize=9, color=INK2)
    top_normal = t.loc[~t["hard_trap"], "amp_099"].max()
    ax.axvline(top_normal, color=TRAP, lw=1, ls=":", zorder=0)
    ax.text(top_normal * 1.08, 4.0, f"{top_normal:.2f}: highest\nnormal intersection", ha="left", va="center",
            fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_yticks(range(len(ROLE_ORDER)), [lab for _, lab in ROLE_ORDER])
    ax.set_ylim(len(ROLE_ORDER) - 0.5, -1.4)
    ax.set_xlabel("PageRank amplification A (log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Amplification separates trap sinks from everything else", pad=12)
    fig.tight_layout()
    fig.savefig(FIG / "h2_amplification_by_role.png", dpi=200)
    plt.close(fig)


def fig_detector_auc(summary: pd.DataFrame) -> None:
    rows = ["hard trap", "trap-like 1%", "trap-like 5%", "trap-like 10%",
            "trap sink", "closed-loop sink", "trap feeder", "isolated fragment", "soft trap (eps top 5%, not hard)"]
    nice = {"soft trap (eps top 5%, not hard)": "soft trap (top 5% escape\nratio, not hard)"}
    fig, ax = plt.subplots(figsize=(9, 6.2))
    offsets = dict(zip(DETECTORS, (-0.22, 0.0, 0.22)))
    for det, (color, label) in DETECTORS.items():
        s = summary[summary["detector"] == det].set_index("label").loc[rows]
        y = np.arange(len(rows)) + offsets[det]
        ax.errorbar(s["macro_auc"], y, xerr=[s["macro_auc"] - s["macro_auc_lo"], s["macro_auc_hi"] - s["macro_auc"]],
                    fmt="o", ms=7, color=color, ecolor=color, elinewidth=1.5, capsize=0, label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1)
    ax.axvline(0.5, color=INK2, lw=1, ls="--", zorder=0)
    ax.text(0.51, -0.85, "chance", ha="left", va="center", fontsize=9, color=INK2)
    ax.axhline(3.5, color=GRID, lw=1.5)
    ax.text(1.01, 1.5, "pre-registered\n(team plan)", transform=ax.get_yaxis_transform(), fontsize=9,
            color=INK2, va="center")
    ax.text(1.01, 6.0, "exploratory\n(by trap role)", transform=ax.get_yaxis_transform(), fontsize=9,
            color=INK2, va="center")
    ax.set_yticks(range(len(rows)), [nice.get(r, r) for r in rows])
    ax.set_ylim(len(rows) - 0.5, -1.2)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("ROC AUC, mean over cities (95% CI from resampling cities)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncols=3)
    ax.set_title("H2: amplification finds trap sinks, not trap-like intersections", pad=12)
    fig.tight_layout()
    fig.savefig(FIG / "h2_detector_auc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_city_auc(per_city: pd.DataFrame, cities: pd.DataFrame) -> None:
    p = per_city[per_city["label"] == "hard trap"].pivot_table(index="stem", columns="detector", values="auc")
    p = p[[PRIMARY, "low out-degree"]].dropna().sort_values(PRIMARY)
    names = cities.set_index("stem")["city"]
    fig, ax = plt.subplots(figsize=(8, 10))
    y = np.arange(len(p))
    ax.hlines(y, p.min(axis=1), p.max(axis=1), color=GRID, lw=2, zorder=1)
    for det, size in (("low out-degree", 70), (PRIMARY, 30)):  # A drawn smaller on top, so ties stay visible
        color, label = DETECTORS[det]
        ax.scatter(p[det], y, s=size, color=color, label=label, zorder=2, edgecolors=SURFACE, linewidths=1)
    ax.axvline(0.5, color=INK2, lw=1, ls="--", zorder=0)
    ax.set_yticks(y, [names[s] for s in p.index], fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-1, len(p))
    ax.set_xlabel("ROC AUC for hard traps")
    ax.grid(axis="y", visible=False)
    wins = int((p[PRIMARY] > p["low out-degree"]).sum())
    ax.set_title(f"Hard traps, city by city: A beats low out-degree in {wins} of {len(p)} cities", pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.05), ncols=2)
    fig.tight_layout()
    fig.savefig(FIG / "h2_city_auc.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_escape_vs_amplification(t: pd.DataFrame) -> None:
    s = t[np.isfinite(t["escape_ratio"]) & ~t["hard_trap"]]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    hb = ax.hexbin(s["amp_099"], s["escape_ratio"], gridsize=60, xscale="log", yscale="log", bins="log",
                   cmap="Blues", mincnt=1, linewidths=0.2, edgecolors=SURFACE)
    cut = t.loc[np.isfinite(t["escape_ratio"]), "escape_ratio"].quantile(0.95)
    ax.axhline(cut, color=TRAP, lw=1.2, ls="--")
    ax.text(ax.get_xlim()[0] * 1.08, cut * 1.06, f"top 5% escape ratio (eps >= {cut:.2f}): trap-like",
            color=INK, fontsize=9)
    ax.axvline(1.0, color=INK2, lw=1, ls=":")
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("intersections (log)")
    cb.outline.set_visible(False)
    rho = s[["amp_099", "escape_ratio"]].corr(method="spearman").iat[0, 1]
    ax.set_xlabel("PageRank amplification A (log)")
    ax.set_ylabel("escape ratio eps (log)")
    ax.grid(False)
    ax.set_title(f"Slow-to-leave intersections have LOW amplification (Spearman {rho:.2f})", pad=12)
    fig.tight_layout()
    fig.savefig(FIG / "h2_escape_vs_amplification.png", dpi=200)
    plt.close(fig)


def main() -> None:
    t = pd.read_parquet(NODES)
    summary = pd.read_csv(TAB / "h2_detection.csv")
    per_city = pd.read_csv(TAB / "h2_city_auc.csv")
    cities = pd.read_csv(TAB / "h2_cities.csv")
    FIG.mkdir(parents=True, exist_ok=True)
    fig_by_role(t)
    fig_detector_auc(summary)
    fig_city_auc(per_city, cities)
    fig_escape_vs_amplification(t)
    print(f"wrote 4 figures to {FIG}")


if __name__ == "__main__":
    main()
