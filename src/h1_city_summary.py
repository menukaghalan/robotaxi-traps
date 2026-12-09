"""One row per city for a first look at H1: one-way share vs escape difficulty.

H1: downtowns with more one-way streets are harder to leave.

Run src/city_pagerank.py --all and src/escape.py for every city first, then:
    python src/h1_city_summary.py      -> outputs/tables/h1_city_escape.csv

Columns
    oneway_pct            % of directed edges in the 3 km study area marked one-way
                          (both ends inside the circle; the same rule as Member 1's
                          exploration table, which this reproduces exactly)
    usable                study-area intersections with an escape ratio (not skipped
                          for being within 200 m of an exit); the denominator below
    hard_to_leave_pct_1_5 % of usable intersections with eps >= 1.5, inf included:
                          a legal drive at least 50% longer than the two-way one
    hard_to_leave_pct_p95 % with eps >= the 95th percentile of finite eps POOLED over
                          all cities (one cutoff for everyone, printed in `cutoff_p95`)
    hard_trap_pct         % with eps = inf (the hard-trap candidates)

The cutoff must be the same for every city. Each city's own top 5% would put
every city at about 5% by definition and flatten the comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cities import city_tables, load_cities
from features import is_oneway

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "tables" / "h1_city_escape.csv"
FIXED_CUTOFF = 1.5
# Member 1's table lives in the shared Drive, not the repo; used only as a cross-check when present.
MEMBER1_TABLE = ROOT.parent / "Robotaxi-Project_Google-Drive" / "Robotaxi-Project" / "outputs" / "tables" / \
    "all_50_cities_3km_summary.csv"


def oneway_share(stem: str, study_osmids: set) -> tuple[int, int]:
    """(directed edges with both ends in the study area, how many are one-way)."""
    _, edges = city_tables(stem)
    inside = edges["u"].isin(study_osmids) & edges["v"].isin(study_osmids)
    return int(inside.sum()), int((inside & is_oneway(edges["oneway"])).sum())


def share_at_least(eps: np.ndarray, cutoff: float) -> float:
    """% of non-skipped values with eps >= cutoff (inf counts as >= anything)."""
    usable = eps[~np.isnan(eps)]
    return 100.0 * float((usable >= cutoff).mean())


def build() -> pd.DataFrame:
    cities = load_cities()
    types = pd.read_csv(ROOT / "configs" / "city_candidates.csv")[["city", "state", "city_type"]]
    cities = cities.merge(types, on=["city", "state"], how="left", validate="1:1")
    if cities["city_type"].isna().any():
        raise ValueError(f"no category for: {cities.loc[cities['city_type'].isna(), 'city'].tolist()}")

    eps_by_city, rows = {}, []
    for _, c in cities.iterrows():
        stem = c["stem"]
        esc = pd.read_parquet(ROOT / "data" / "escape" / f"{stem}.parquet")
        eps = esc["escape_ratio"].to_numpy(float)
        eps_by_city[stem] = eps
        n_edges, n_oneway = oneway_share(stem, set(esc["osmid"]))
        rows.append({
            "city": c["city"], "state": c["state"], "stem": stem, "city_type": c["city_type"],
            "nodes_study": len(esc), "usable": int((~np.isnan(eps)).sum()),
            "edges_study": n_edges, "oneway_edges": n_oneway,
            "oneway_pct": round(100.0 * n_oneway / n_edges, 2),
            "median_eps": round(float(np.nanmedian(eps[np.isfinite(eps)])), 4),
            "hard_trap_pct": round(100.0 * float(np.isinf(eps).sum()) / int((~np.isnan(eps)).sum()), 3),
            f"hard_to_leave_pct_{str(FIXED_CUTOFF).replace('.', '_')}": round(share_at_least(eps, FIXED_CUTOFF), 3),
        })
    df = pd.DataFrame(rows)

    pooled = np.concatenate([e[np.isfinite(e)] for e in eps_by_city.values()])
    cutoff = float(np.quantile(pooled, 0.95))
    df["cutoff_p95"] = cutoff  # full precision, so the CSV reproduces hard_to_leave_pct_p95 exactly
    df["hard_to_leave_pct_p95"] = [round(share_at_least(eps_by_city[s], cutoff), 3) for s in df["stem"]]
    return df


def check_against_member1(df: pd.DataFrame) -> None:
    if not MEMBER1_TABLE.exists():
        print(f"note: {MEMBER1_TABLE.name} not found; skipped the one-way cross-check")
        return
    m1 = pd.read_csv(MEMBER1_TABLE)[["city", "state", "oneway_pct", "edges_3km", "oneway_edges"]]
    j = df.merge(m1, on=["city", "state"], how="left", suffixes=("", "_m1"), validate="1:1")
    bad = j[(j["oneway_pct"] - j["oneway_pct_m1"]).abs().gt(0.01) | j["oneway_pct_m1"].isna()]
    if len(bad):
        print("WARNING: one-way share differs from Member 1's table for:")
        print(bad[["city", "state", "oneway_pct", "oneway_pct_m1", "edges_study", "edges_3km"]].to_string(index=False))
    else:
        print(f"one-way share matches Member 1's table for all {len(j)} cities")


def main() -> None:
    df = build()
    check_against_member1(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(df)} cities); pooled 95th-percentile cutoff = {df['cutoff_p95'].iloc[0]:.3f}")


if __name__ == "__main__":
    main()
