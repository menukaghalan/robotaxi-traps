"""H1 figure and correlation: one-way share vs how hard each downtown is to leave.

Run src/h1_city_summary.py first, then:
    python src/h1_figures.py
        -> outputs/figures/h1_oneway_vs_escape.png
           outputs/tables/h1_correlation.csv
           outputs/tables/h1_thirds.csv

Main measure (chosen before looking at the correlation): % of a city's usable
intersections with eps at or above the POOLED 95th-percentile cutoff, the same
5% used for the trap-like label ("somewhat hard", about a 20% longer way out).
The eps >= 1.5 measure ("very hard", 50%+ longer) is the check. Spearman's rho
is the test: 50 cities, and no straight-line assumption.

The figure splits the 50 cities into thirds by one-way share and shows the
median city of each third, so both halves of the answer show at a glance.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pagerank_figures import FIG, INK, ROLE_COLOR  # shared style and palette

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "outputs" / "tables" / "h1_city_escape.csv"
CORR = ROOT / "outputs" / "tables" / "h1_correlation.csv"
THIRDS = ROOT / "outputs" / "tables" / "h1_thirds.csv"

MEASURES = [  # (column, role)
    ("hard_to_leave_pct_p95", "main"),
    ("hard_to_leave_pct_1_5", "check"),
]
NEUTRAL = "#9a9890"  # the grey used in Member 2's figures


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, role in MEASURES:
        rho, p = spearmanr(df["oneway_pct"], df[col])
        rows.append({"measure": col, "role": role, "n_cities": len(df),
                     "spearman_rho": round(float(rho), 4), "p_value": float(f"{p:.3g}")})
    return pd.DataFrame(rows)


def thirds(df: pd.DataFrame) -> pd.DataFrame:
    """Cities split into equal-count thirds by one-way share; median of each measure."""
    third = pd.qcut(df["oneway_pct"], 3, labels=["low", "medium", "high"])
    g = df.groupby(third, observed=True).agg(
        oneway_min=("oneway_pct", "min"), oneway_max=("oneway_pct", "max"), n_cities=("city", "size"),
        median_pct_p95=("hard_to_leave_pct_p95", "median"),
        median_pct_1_5=("hard_to_leave_pct_1_5", "median"))
    return g.rename_axis("oneway_third").reset_index()


def figure(t: pd.DataFrame, corr: pd.DataFrame, cutoff: float, path: Path) -> None:
    rho = dict(zip(corr["measure"], corr["spearman_rho"]))
    bars = [  # (column, colour, legend label)
        ("median_pct_p95", ROLE_COLOR["core"],
         f"somewhat hard (≈{(cutoff - 1) * 100:.0f}%+ detour) · ρ = {rho['hard_to_leave_pct_p95']:.2f}"),
        ("median_pct_1_5", NEUTRAL,
         f"very hard (50%+ detour) · ρ = {rho['hard_to_leave_pct_1_5']:.2f}"),
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    pos = np.arange(len(t))
    w = 0.36
    for k, (col, color, label) in enumerate(bars):
        drawn = ax.bar(pos + (k - 0.5) * (w + 0.02), t[col], w, color=color, label=label, zorder=3)
        for b in drawn:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{b.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(pos, [f"{r.oneway_third} one-way\n({r.oneway_min:.0f}–{r.oneway_max:.0f}%, {int(r.n_cities)} cities)"
                        for r in t.itertuples()])
    ax.set_ylabel("hard-to-leave intersections (median city, %)")
    ax.set_title("Moderate detours rise with one-way streets; severe ones don't")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_ylim(0, t[[c for c, _, _ in bars]].to_numpy().max() * 1.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(TABLE)
    if len(df) != 50:
        raise ValueError(f"expected 50 cities in {TABLE.name}, found {len(df)}")
    corr = correlations(df)
    corr.to_csv(CORR, index=False)
    t = thirds(df)
    t.round(3).to_csv(THIRDS, index=False)
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "h1_oneway_vs_escape.png"
    figure(t, corr, float(df["cutoff_p95"].iloc[0]), out)
    print(corr.to_string(index=False))
    print()
    print(t.round(2).to_string(index=False))
    print(f"wrote {CORR}\nwrote {THIRDS}\nwrote {out}")


if __name__ == "__main__":
    main()
