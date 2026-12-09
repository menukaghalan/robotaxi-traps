"""Escape ratio for each study-area intersection (team plan definition).

    eps(v) = d_directed(v -> exits) / d_undirected(v -> exits)

Exits = nodes outside the study area (dist_m > study radius) that can still
reach the largest SCC, so the distance is "how far you must drive to leave the
circle into the main road network". With this choice eps = inf exactly for
hard traps.
  d_directed   : multi-source Dijkstra from the exits on the REVERSED graph
                 (distance exits->v there = distance v->exits in the real graph)
  d_undirected : same, with every street treated as two-way
eps = 1 means one-way rules cost nothing; inf means v cannot leave at all.
Nodes with d_undirected < 200 m are skipped (eps = NaN): the ratio is noisy there.
A node with no legal route out is always inf, never skipped.

Run on the full 4 km graph; report only study-area nodes.

    python src/escape.py --city Boston
    python src/escape.py --all         # every city -> data/escape/<stem>.parquet
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from cities import city_tables, find_city, load_cities

ROOT = Path(__file__).resolve().parents[1]
SKIP_NEAR_EXIT_M = 200.0


def length_matrix(n: int, src, dst, length) -> sp.csr_matrix:
    """Weighted adjacency with the SHORTEST length per (u, v).

    csr_matrix would sum parallel edges (OSM `key`), so take the minimum
    first. Self-loops never help a shortest path, so they are dropped.
    """
    e = pd.DataFrame({"u": src, "v": dst, "w": length})
    e = e[e["u"] != e["v"]].groupby(["u", "v"], as_index=False)["w"].min()
    return sp.csr_matrix((e["w"].to_numpy(float), (e["u"], e["v"])), shape=(n, n))


def escape_ratio(n: int, src, dst, length, exits) -> pd.DataFrame:
    """NaN means "skipped, near an exit"; inf means "no legal way out".

    A node with no legal route to an exit is always inf, even if it is near an
    exit or has no route even with every street two-way (inf / inf).
    """
    exits = np.asarray(exits, dtype=np.int64)
    if len(exits) == 0:
        warnings.warn("escape_ratio: no exit nodes, so every node is unreachable", stacklevel=2)
    W = length_matrix(n, src, dst, length)
    d_dir = dijkstra(W.T.tocsr(), directed=True, indices=exits, min_only=True)
    d_und = dijkstra(W, directed=False, indices=exits, min_only=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        eps = d_dir / d_und
    eps[d_und < SKIP_NEAR_EXIT_M] = np.nan
    eps[np.isinf(d_dir)] = np.inf  # after the skip, so trapped nodes are never hidden as NaN
    return pd.DataFrame({"d_directed_m": d_dir, "d_undirected_m": d_und, "escape_ratio": eps})


def run_city(name: str, state: str | None = None) -> pd.DataFrame:
    row = find_city(name, state)
    stem = row["stem"]
    # Reuse Member 2's per-node table: same node order, study-area flag, hard traps.
    pr = pd.read_parquet(ROOT / "data" / "pagerank" / f"{stem}.parquet")
    _, edges = city_tables(stem)
    idx = pd.Series(np.arange(len(pr)), index=pr["osmid"].to_numpy())
    e = edges[edges["u"].isin(idx.index) & edges["v"].isin(idx.index)]
    src = idx.loc[e["u"].to_numpy()].to_numpy()
    dst = idx.loc[e["v"].to_numpy()].to_numpy()

    # Exit = outside the circle AND still connected to the main network, so a
    # dead-end pocket just past the boundary does not count as escaping.
    exits = np.flatnonzero(~pr["in_study_area"].to_numpy() & pr["reaches_largest_scc"].to_numpy())
    eps = escape_ratio(len(pr), src, dst, e["length"].to_numpy(), exits)
    out = pd.concat([pr[["osmid", "in_study_area", "hard_trap"]], eps], axis=1)
    out = out[out["in_study_area"]].drop(columns="in_study_area").reset_index(drop=True)

    out_dir = ROOT / "data" / "escape"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"{stem}.parquet", index=False)
    return out


def run_all() -> pd.DataFrame:
    """Every city in configs/cities.csv; returns one summary row per city."""
    rows = []
    for c in load_cities().itertuples():
        eps = run_city(c.city, c.state)["escape_ratio"]
        rows.append({"stem": c.stem, "nodes": len(eps), "skipped": int(eps.isna().sum()),
                     "inf": int(np.isinf(eps).sum())})
        print(f"{c.stem:<20} {len(eps):>6} nodes  {rows[-1]['skipped']:>5} skipped  {rows[-1]['inf']:>3} inf")
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--city", help="city name as in configs/cities.csv")
    g.add_argument("--all", action="store_true", help="run every city in configs/cities.csv")
    p.add_argument("--state", help="two-letter state, needed only for duplicate names (Portland)")
    a = p.parse_args(argv)
    if a.all:
        s = run_all()
        print(f"\n{len(s)} cities, {s['nodes'].sum()} study-area nodes, {s['skipped'].sum()} skipped, "
              f"{s['inf'].sum()} with eps = inf")
        return
    df = run_city(a.city, a.state)
    eps = df["escape_ratio"]
    finite = eps[np.isfinite(eps)]
    print(f"study-area nodes: {len(df)}")
    print(f"skipped (< {SKIP_NEAR_EXIT_M:g} m from exit): {int(eps.isna().sum())}")
    print(f"cannot leave (eps = inf): {int(np.isinf(eps).sum())}   hard traps: {int(df['hard_trap'].sum())}")
    print(finite.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(3).to_string())


if __name__ == "__main__":
    main()
