"""Local street features and trap-like labels for each study-area intersection.

Features are STRICTLY LOCAL (team rule: within 2 hops). Never add SCC values,
distance to exit, distance to the city centre, escape ratio, PageRank or
amplification: those are the label, a proxy for it, or the competing detector.
Features are computed on the full 4 km graph so nodes near the circle's edge
still see their whole neighbourhood; only study-area rows are kept.

Labels (team plan):
    hard_trap    cannot reach the largest SCC (from src/scc.py)
    trap_like    hard trap OR escape ratio >= the top-`pct` cutoff
Nodes skipped by the escape ratio (within 200 m of an exit, eps = NaN) get
trap_like = NaN and are left out of training.

NB: here the cutoff is set on this ONE city, for a first look only. For the
model, the cutoff must come from the training cities of each CV fold.

    python src/features.py --city Boston
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cities import city_tables, find_city

ROOT = Path(__file__).resolve().parents[1]

FEATURES = [
    "out_nbrs", "in_nbrs", "dead_end", "oneway_share",
    "out_reach_2hop", "in_reach_2hop", "und_reach_2hop", "out_reach_share_2hop",
    "mean_edge_m", "min_out_edge_m",
]


def is_oneway(col: pd.Series) -> np.ndarray:
    """OSMnx Parquet stores oneway as the strings 'True' / 'False'."""
    return col.astype(str).str.lower().eq("true").to_numpy()


def _binary(n: int, src, dst) -> sp.csr_matrix:
    """0/1 adjacency, parallel edges merged, self-loops dropped."""
    keep = src != dst
    A = sp.csr_matrix((np.ones(int(keep.sum())), (src[keep], dst[keep])), shape=(n, n))
    A.data[:] = 1.0
    return A


def _reach_2hop(A: sp.csr_matrix) -> np.ndarray:
    """Number of OTHER nodes reachable in 1 or 2 hops along A."""
    R = (A + A @ A).tocsr()
    R.setdiag(0)
    R.eliminate_zeros()
    return np.diff(R.indptr)


def _dedupe(src, dst, length, oneway):
    """One edge per (u, v): keep the SHORTEST parallel edge (and its oneway
    flag), as escape.py does, so duplicate OSM geometry isn't counted twice."""
    e = pd.DataFrame({"u": src, "v": dst, "w": length, "ow": oneway})
    e = e.sort_values("w", kind="stable").drop_duplicates(["u", "v"]).sort_index()
    return e["u"].to_numpy(), e["v"].to_numpy(), e["w"].to_numpy(), e["ow"].to_numpy()


def local_features(n: int, src, dst, length, oneway) -> pd.DataFrame:
    """Per-node local features.

    Edge statistics (oneway_share, mean_edge_m) are over DIRECTED edges
    touching the node: a two-way street is two directed edges (u->v, v->u), so
    it counts twice at each end, and a one-way street counts once.
    """
    oneway = np.asarray(oneway)
    if oneway.dtype.kind in "OUS":
        raise TypeError("oneway must be booleans; pass the Parquet column through is_oneway() first "
                        "(bool('False') is True)")
    src, dst, length, oneway = _dedupe(np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64),
                                       np.asarray(length, dtype=float), oneway.astype(bool))

    A = _binary(n, src, dst)
    U = ((A + A.T) > 0).astype(float).tocsr()
    out_nbrs = np.diff(A.indptr)
    in_nbrs = np.diff(A.T.tocsr().indptr)

    # per-node edge statistics over every incident edge (in or out), self-loops excluded
    keep = src != dst
    ends = np.concatenate([src[keep], dst[keep]])
    n_inc = np.bincount(ends, minlength=n)
    ow_inc = np.bincount(ends, weights=np.tile(oneway[keep], 2).astype(float), minlength=n)
    len_inc = np.bincount(ends, weights=np.tile(length[keep], 2), minlength=n)
    min_out = pd.Series(length[keep]).groupby(src[keep]).min().reindex(range(n)).to_numpy()

    out2 = _reach_2hop(A)
    in2 = _reach_2hop(A.T.tocsr())
    und2 = _reach_2hop(U)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame({
            "out_nbrs": out_nbrs,
            "in_nbrs": in_nbrs,
            "dead_end": out_nbrs == 0,
            "oneway_share": ow_inc / n_inc,
            "out_reach_2hop": out2,
            "in_reach_2hop": in2,
            "und_reach_2hop": und2,
            "out_reach_share_2hop": out2 / und2,  # 1 = one-way rules hide nothing nearby
            "mean_edge_m": len_inc / n_inc,
            "min_out_edge_m": min_out,             # NaN at dead ends
        })


def trap_like(hard_trap, eps, pct: float) -> pd.Series:
    """hard trap OR eps in the top `pct` percent; NaN where eps was skipped."""
    eps = pd.Series(eps, dtype=float)
    cutoff = eps[np.isfinite(eps)].quantile(1 - pct / 100)
    label = (pd.Series(hard_trap, dtype=bool) | (eps >= cutoff)).astype(float)
    label[eps.isna()] = np.nan
    return label


def attach_labels(feats: pd.DataFrame, esc: pd.DataFrame) -> pd.DataFrame:
    """Join the escape-ratio table onto the features by osmid.

    Every feature row must find exactly one escape row. A missing row would
    leave hard_trap = NaN, which pandas turns into True, so fail loudly instead.
    """
    out = feats.merge(esc, on="osmid", how="left", validate="1:1", indicator=True)
    missing = out["_merge"] != "both"
    if missing.any():
        raise ValueError(f"{int(missing.sum())} study-area nodes have no escape-ratio row "
                         "(re-run src/escape.py for this city)")
    return out.drop(columns="_merge")


def run_city(name: str, state: str | None = None) -> pd.DataFrame:
    stem = find_city(name, state)["stem"]
    pr = pd.read_parquet(ROOT / "data" / "pagerank" / f"{stem}.parquet")
    esc = pd.read_parquet(ROOT / "data" / "escape" / f"{stem}.parquet")
    _, edges = city_tables(stem)
    idx = pd.Series(np.arange(len(pr)), index=pr["osmid"].to_numpy())
    e = edges[edges["u"].isin(idx.index) & edges["v"].isin(idx.index)]
    feats = local_features(len(pr), idx.loc[e["u"].to_numpy()].to_numpy(), idx.loc[e["v"].to_numpy()].to_numpy(),
                           e["length"].to_numpy(), is_oneway(e["oneway"]))
    feats.insert(0, "osmid", pr["osmid"].to_numpy())
    out = attach_labels(feats[pr["in_study_area"].to_numpy()], esc)
    out.insert(0, "city", stem)
    for pct in (1, 5, 10):
        out[f"trap_like_{pct}"] = trap_like(out["hard_trap"], out["escape_ratio"], pct)

    out_dir = ROOT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"{stem}.parquet", index=False)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", required=True)
    p.add_argument("--state")
    a = p.parse_args(argv)
    df = run_city(a.city, a.state)
    lab = df["trap_like_5"]
    print(f"study-area nodes: {len(df)}   usable (not skipped): {int(lab.notna().sum())}")
    print(f"trap-like at 5%: {int(lab.sum())}  (1%: {int(df['trap_like_1'].sum())}, 10%: {int(df['trap_like_10'].sum())})")
    print("\nmean feature value, trap-like vs not (5%):")
    print(df.groupby("trap_like_5")[FEATURES].mean().T.round(2).to_string())


if __name__ == "__main__":
    main()
