"""Escape-ratio figures for one city: a histogram and a map.

Run src/city_pagerank.py and src/escape.py for the city first, then:
    python src/escape_figures.py --city Boston
        -> outputs/figures/escape_ratio_hist_<stem>.png
           outputs/figures/escape_ratio_map_<stem>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from cities import city_tables, find_city
from city_pagerank import EARTH_R

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"

# Same palette as src/pagerank_figures.py: blue = sequential magnitude,
# orange = hard traps (as on the city trap maps).
SURFACE, INK, INK2, GRID, ROAD = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#c3c2b7"
BLUE, TRAP = "#2a78d6", "#eb6834"
EPS_RAMP = LinearSegmentedColormap.from_list(
    "eps", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
# --deck variant: the team slides use teal (#169C9A) as their accent, and blue
# already means "top 1% amplification" on the PageRank trap map, so ε gets a
# teal ramp there to avoid reading as the same thing.
TEAL, TEAL_RAMP = "#169c9a", LinearSegmentedColormap.from_list(
    "eps_teal", ["#d3efee", "#8fd4d2", "#4ab8b5", "#169c9a", "#0f716f", "#09494a"])
EPS_CLIP = 3.0  # colour scale tops out here; the long tail all reads as "very hard"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def load(stem: str) -> pd.DataFrame:
    pr = pd.read_parquet(ROOT / "data" / "pagerank" / f"{stem}.parquet", columns=["osmid", "x", "y", "dist_m"])
    esc = pd.read_parquet(ROOT / "data" / "escape" / f"{stem}.parquet")
    return esc.merge(pr, on="osmid", how="left", validate="1:1")


def fig_hist(df: pd.DataFrame, title: str | None, path: Path, color: str = BLUE) -> None:
    eps = df["escape_ratio"]
    finite = eps[np.isfinite(eps)]
    n_inf, n_skip = int(np.isinf(eps).sum()), int(eps.isna().sum())
    p95, p99 = finite.quantile([0.95, 0.99])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.geomspace(1, max(20, finite.max() * 1.05), 41)
    ax.hist(finite, bins=bins, color=color, edgecolor=SURFACE, linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [1, 1.5, 2, 3, 5, 10, 20]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.grid(axis="x", visible=False)
    yt = [1, 10, 100, 1000]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:,}" for t in yt])
    for q, label in ((p95, "95th"), (p99, "99th")):
        ax.axvline(q, color=INK2, lw=1, ls="--")
        ax.annotate(f"{label} pct\nε = {q:.2f}", (q, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -4), textcoords="offset points", va="top", fontsize=9, color=INK2)
    ax.set_xlabel("escape ratio ε  (legal drive out ÷ drive if all streets were two-way, log scale)")
    ax.set_ylabel("intersections (log scale)")
    if title:
        ax.set_title(title)
    ax.text(1, -0.22, f"Not shown: {n_inf} cannot leave (ε = ∞, the hard traps) · "
            f"{n_skip} skipped (< 200 m from an exit)  ·  median ε = {finite.median():.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_map(df: pd.DataFrame, edges: pd.DataFrame, nodes: pd.DataFrame, title: str | None, radius_m: float,
            path: Path, cmap=EPS_RAMP, legend: bool = True, scale_text_pt: float = 11) -> None:
    """`title=None, legend=False` for slides, where the slide carries both."""
    xy = nodes.drop_duplicates("osmid").set_index("osmid")[["x", "y"]]
    e = edges[edges["u"].isin(xy.index) & edges["v"].isin(xy.index)]
    segs = np.stack([xy.loc[e["u"]].to_numpy(), xy.loc[e["v"]].to_numpy()], axis=1)

    eps = df["escape_ratio"]
    pts = df[np.isfinite(eps)].sort_values("escape_ratio")  # hardest drawn last, on top
    traps = df[np.isinf(eps)]

    fig, ax = plt.subplots(figsize=(8, 8.4))
    ax.set_facecolor(SURFACE)
    ax.add_collection(LineCollection(segs, colors=ROAD, linewidths=0.4, zorder=1))
    sc = ax.scatter(pts["x"], pts["y"], c=pts["escape_ratio"].clip(upper=EPS_CLIP), cmap=cmap,
                    norm=Normalize(1, EPS_CLIP), s=np.where(pts["escape_ratio"] > 1.2, 22, 8),
                    edgecolors=SURFACE, linewidths=0.5, zorder=2)
    ax.scatter(traps["x"], traps["y"], s=46, color=TRAP, edgecolors=SURFACE, linewidths=1.5, zorder=3,
               label=f"cannot leave, ε = ∞ ({len(traps)})")

    centre = df.loc[df["dist_m"].idxmin(), ["x", "y"]].to_numpy(float)
    lat0 = np.radians(centre[1])
    theta = np.linspace(0, 2 * np.pi, 361)
    ax.plot(centre[0] + np.degrees(radius_m / (EARTH_R * np.cos(lat0))) * np.cos(theta),
            centre[1] + np.degrees(radius_m / EARTH_R) * np.sin(theta),
            color=INK2, lw=1, ls="--", label="study area (exits lie outside)", zorder=4)
    ax.set_aspect(1 / np.cos(lat0))
    ax.autoscale()
    ax.set_axis_off()
    if title:
        ax.set_title(title, loc="left", weight="bold")

    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02, aspect=40)
    label = (f"escape ratio ε  (1 = no detour; {EPS_CLIP:g}+ = at least {EPS_CLIP:g}× the two-way distance)"
             if scale_text_pt <= 12 else "escape ratio ε")
    cb.set_label(label, color=INK2, fontsize=scale_text_pt)
    cb.set_ticks([1, 1.5, 2, 2.5, 3])
    cb.set_ticklabels(["1", "1.5", "2", "2.5", f"{EPS_CLIP:g}+"])
    cb.ax.tick_params(labelsize=scale_text_pt)
    cb.outline.set_visible(False)
    if legend:
        ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", required=True)
    p.add_argument("--state")
    p.add_argument("--deck", action="store_true",
                   help="slide versions (*_deck.png): teal, no title, map legend left to the slide")
    a = p.parse_args(argv)
    row = find_city(a.city, a.state)
    stem, name = row["stem"], f"{row['city']}, {row['state']}"
    radius = float(row.get("study_radius_m", 3000.0))
    df = load(stem)
    nodes, edges = city_tables(stem)
    FIG.mkdir(parents=True, exist_ok=True)
    sfx = "_deck" if a.deck else ""
    hist, mp = FIG / f"escape_ratio_hist_{stem}{sfx}.png", FIG / f"escape_ratio_map_{stem}{sfx}.png"
    if a.deck:
        fig_hist(df, None, hist, color=TEAL)
        # the slide shows the map at ~4.8 in wide, so the scale text must be ~2x
        fig_map(df, edges, nodes, None, radius, mp, cmap=TEAL_RAMP, legend=False, scale_text_pt=22)
    else:
        fig_hist(df, f"{name}: most intersections cost almost nothing to leave", hist)
        fig_map(df, edges, nodes, f"{name}: escape ratio across the inner {radius / 1000:g} km", radius, mp)
    print(f"wrote {hist}\nwrote {mp}")


if __name__ == "__main__":
    main()
