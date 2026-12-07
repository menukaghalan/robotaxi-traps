"""Run PageRank, amplification and hard-trap tagging on real cities.

Input = the per-city Parquet tables from data collection:
    nodes: osmid, x, y            (x = longitude, y = latitude, unprojected)
    edges: u, v, key, length, oneway
OSMnx already stores a two-way street as two directed edges (u->v and v->u),
so the edge table IS the directed graph; no `oneway` handling is needed here.

PageRank and SCCs are computed on the FULL downloaded graph (4 km), then nodes
are flagged as in the study area if they lie within the study radius
(configs/cities.csv, 3 km) of the centre, using the same haversine distance as
the exploration notebooks.

Dead ends get self-loops (dangling="self") by default: a car at a dead end
stays there. Pass --dangling teleport for the textbook alternative.

Examples:
    python src/city_pagerank.py --city Boston --plot
    python src/city_pagerank.py --city Portland --state OR
    python src/city_pagerank.py --all
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cities import city_tables, find_city, load_cities
from pagerank import amplification, pagerank
from scc import hard_traps

ROOT = Path(__file__).resolve().parents[1]
EARTH_R = 6_371_000.0


def distance_m(x, y, lon0, lat0) -> np.ndarray:
    """Great-circle distance in metres from (lon0, lat0); falls back to
    Euclidean if the coordinates look projected (already in metres)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.abs(x).max() > 180 or np.abs(y).max() > 90:
        return np.hypot(x - lon0, y - lat0)
    lon, lat, lon0, lat0 = map(np.radians, (x, y, lon0, lat0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def analyse_city(nodes: pd.DataFrame, edges: pd.DataFrame, lon0: float, lat0: float,
                 radius_m: float = 3000.0, d_low: float = 0.85, d_high: float = 0.99,
                 dangling: str = "self") -> pd.DataFrame:
    """Return one row per node with PageRank, amplification and SCC labels."""
    nodes = nodes.drop_duplicates("osmid").reset_index(drop=True)
    idx = pd.Series(np.arange(len(nodes)), index=nodes["osmid"].to_numpy())
    known = edges["u"].isin(idx.index) & edges["v"].isin(idx.index)
    if not known.all():
        print(f"warning: dropping {int((~known).sum())} edges whose endpoints are not in the node table")
    e = edges[known]
    n = len(nodes)
    src = idx.loc[e["u"].to_numpy()].to_numpy()
    dst = idx.loc[e["v"].to_numpy()].to_numpy()

    dist = distance_m(nodes["x"], nodes["y"], lon0, lat0)
    study = dist <= radius_m

    lo = pagerank(n, src, dst, d=d_low, dangling=dangling)
    hi = pagerank(n, src, dst, d=d_high, dangling=dangling)
    for r, d in ((lo, d_low), (hi, d_high)):
        if not r.converged:
            print(f"warning: PageRank d={d} did not converge in {r.iterations} iterations")
    labels = hard_traps(n, src, dst, in_study_area=study)

    out = nodes[["osmid", "x", "y"]].copy()
    out["dist_m"] = dist
    out["in_study_area"] = study
    out["in_degree"] = np.bincount(dst, minlength=n)
    out["out_degree"] = np.bincount(src, minlength=n)
    out["pr_085"] = lo.ranks * n  # scaled so 1.0 = average node; ratios are unaffected
    out["pr_099"] = hi.ranks * n
    out["amplification"] = amplification(hi.ranks, lo.ranks)
    for k in ("scc_label", "scc_size", "in_largest_scc", "reaches_largest_scc", "hard_trap"):
        out[k] = labels[k]
    out.attrs["iterations"] = {d_low: lo.iterations, d_high: hi.iterations}
    out.attrs["dangling"] = dangling
    return out


def summarise(df: pd.DataFrame, name: str) -> dict:
    s = df[df["in_study_area"]]
    return {
        "city": name,
        "nodes_total": len(df),
        "nodes_study": len(s),
        "largest_scc_share_study": round(float(s["in_largest_scc"].mean()), 4),
        "hard_traps": int(s["hard_trap"].sum()),
        "amp_gt_1_study": int((s["amplification"] > 1).sum()),
        "amp_p99_study": round(float(s["amplification"].quantile(0.99)), 4),
        "dangling": df.attrs.get("dangling"),
        "iterations": df.attrs.get("iterations"),
    }


def _label_cases(fig, ax, cases) -> None:
    """Number each case on the map, nudging labels so they do not overlap."""
    import matplotlib.patheffects as pe

    fig.canvas.draw()  # fixes the axes layout so data coordinates map to the page
    to_points = 72 / fig.dpi
    width, height = 14, 10  # approximate label size in points
    points = [ax.transData.transform((c["x"], c["y"])) * to_points for c in cases]
    taken = [tuple(pt) for pt in points]  # keep labels off the markers too
    directions = ((1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1.3), (1.3, 0), (0, -1.3), (-1.3, 0))
    for c, (px, py) in zip(cases, points):
        offset = (9.0, 9.0)
        found = False
        for r in (9, 14, 20, 28, 38, 50, 64):
            for dx, dy in directions:
                x, y = px + dx * r, py + dy * r
                if all(abs(x - a) > width or abs(y - b) > height for a, b in taken):
                    offset, found = (dx * r, dy * r), True
                    break
            if found:
                break
        taken.append((px + offset[0], py + offset[1]))
        leader = dict(arrowstyle="-", color="#52514e", lw=0.6, shrinkA=0, shrinkB=2)
        ax.annotate(str(c["case_id"]), (c["x"], c["y"]), xytext=offset, textcoords="offset points",
                    ha="center", va="center", fontsize=9, weight="bold", color="#0b0b0b", zorder=5,
                    arrowprops=leader if max(abs(offset[0]), abs(offset[1])) > 12 else None,
                    path_effects=[pe.withStroke(linewidth=3, foreground="#fcfcfb")])


def plot_city(df: pd.DataFrame, edges: pd.DataFrame, name: str, radius_m: float, path: Path,
              cases=None, dpi: int = 200, centre=None):
    """Map one city. `cases` (x, y, case_id) adds numbered labels for hand-tagging.
    `centre` = (lon, lat) of the study-area centre from configs/cities.csv; without
    it the circle is drawn around the intersection nearest the centre."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    xy = df.set_index("osmid")[["x", "y"]]
    e = edges[edges["u"].isin(xy.index) & edges["v"].isin(xy.index)]
    segs = np.stack([xy.loc[e["u"]].to_numpy(), xy.loc[e["v"]].to_numpy()], axis=1)

    s = df[df["in_study_area"]]
    top = s[s["amplification"] >= s["amplification"].quantile(0.99)]
    traps = s[s["hard_trap"]]

    fig, ax = plt.subplots(figsize=(8, 8), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.add_collection(LineCollection(segs, colors="#c3c2b7", linewidths=0.4))
    ax.scatter(top["x"], top["y"], s=14, color="#2a78d6", label=f"top 1% amplification ({len(top)})", zorder=3)
    ax.scatter(traps["x"], traps["y"], s=40, color="#eb6834", edgecolors="#fcfcfb", linewidths=1,
               label=f"hard trap ({len(traps)})", zorder=4)
    geographic = df["y"].abs().max() <= 90
    centre = (np.asarray(centre, float) if centre is not None
              else df.loc[df["dist_m"].idxmin(), ["x", "y"]].to_numpy(float))
    theta = np.linspace(0, 2 * np.pi, 361)
    if geographic:  # study-area circle drawn in degrees
        lat0 = np.radians(centre[1])
        ax.plot(centre[0] + np.degrees(radius_m / (EARTH_R * np.cos(lat0))) * np.cos(theta),
                centre[1] + np.degrees(radius_m / EARTH_R) * np.sin(theta),
                color="#52514e", lw=1, ls="--", label="study area")
        ax.set_aspect(1 / np.cos(lat0))
    else:
        ax.plot(centre[0] + radius_m * np.cos(theta), centre[1] + radius_m * np.sin(theta),
                color="#52514e", lw=1, ls="--", label="study area")
        ax.set_aspect(1)
    ax.autoscale()
    ax.set_axis_off()
    ax.set_title(f"{name}: hard traps and PageRank amplification (inner {radius_m / 1000:g} km)",
                 loc="left", weight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0), ncols=3, frameon=False)
    fig.tight_layout()
    if cases:
        _label_cases(fig, ax, cases)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def run_city(row, plot: bool = False, dangling: str = "self") -> dict:
    nodes, edges = city_tables(row["stem"])
    radius = float(row.get("study_radius_m", 3000.0))
    df = analyse_city(nodes, edges, float(row["longitude"]), float(row["latitude"]), radius, dangling=dangling)
    out_dir = ROOT / "data" / "pagerank"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"{row['stem']}.parquet", index=False)
    summary = {"state": row["state"], **summarise(df, row["city"])}
    if plot:
        fig_dir = ROOT / "outputs" / "figures" / "city_traps"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_city(df, edges, f"{row['city']}, {row['state']}", radius,
                  fig_dir / f"{row['stem']}_traps_amplification.png",
                  centre=(float(row["longitude"]), float(row["latitude"])))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--city", help="city name as in configs/cities.csv")
    g.add_argument("--all", action="store_true", help="run every city in configs/cities.csv")
    p.add_argument("--state", help="two-letter state, needed only for duplicate names (Portland)")
    p.add_argument("--plot", action="store_true", help="save a trap/amplification map per city")
    p.add_argument("--dangling", default="self", choices=["self", "teleport", "leak"],
                   help="dead-end handling for PageRank (default: self)")
    a = p.parse_args(argv)

    rows = [r for _, r in load_cities().iterrows()] if a.all else [find_city(a.city, a.state)]
    summaries = []
    for row in rows:
        s = run_city(row, plot=a.plot, dangling=a.dangling)
        summaries.append(s)
        print(s)
    if a.all:
        table = ROOT / "outputs" / "tables" / "pagerank_city_summary.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summaries).drop(columns="iterations").to_csv(table, index=False)
        print(f"wrote {table}")


if __name__ == "__main__":
    main()
