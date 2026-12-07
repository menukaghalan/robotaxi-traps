"""Build the hard-trap tagging worksheet and numbered maps for all cities.

Run `python src/city_pagerank.py --all` first, then:
    python src/trap_cases.py

Connected hard-trap nodes are grouped into one "case", so a chain of 10 nodes
ending at the same dead end is tagged once. Writes:
    outputs/tables/hard_trap_tagging.csv     one row per case
    outputs/figures/city_traps/*.png         maps with case numbers

The `tag` column is filled in by hand with one of four tags: real, map error,
boundary artifact, or filter artifact (the road continues on a service road,
alley, parking aisle or garage that the `drive` filter drops). All 202 cases
are tagged. Re-running keeps any tags and notes already entered. If src/trap_evidence.py
has been run, its OSM-based `suggested_tag` and `suggested_reason` are shown
next to `tag` as a starting point; they never fill in `tag` itself.
"""
from __future__ import annotations

import ast
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from cities import city_tables, load_cities
from city_pagerank import EARTH_R, plot_city

ROOT = Path(__file__).resolve().parents[1]
WORKSHEET = ROOT / "outputs" / "tables" / "hard_trap_tagging.csv"
EVIDENCE = ROOT / "outputs" / "tables" / "hard_trap_evidence.csv"
NEAR_BOX_EDGE_M = 250.0

COLUMNS = ["city", "state", "stem", "case_id", "tag", "notes", "suggested_tag", "suggested_reason", "n_hard_trap_nodes", "n_case_nodes",
           "end_type", "end_gap_to_box_edge_m", "near_box_edge", "road_names", "road_refs",
           "highway_types", "access_tags", "service_tags", "lat", "lon", "osm_url", "node_ids"]


def box_edge_gap_m(x, y, lon0: float, lat0: float, box_half_m: float) -> np.ndarray:
    """Metres from each point to the nearest side of the square download box."""
    dy = np.radians(np.asarray(y, float) - lat0) * EARTH_R
    dx = np.radians(np.asarray(x, float) - lon0) * EARTH_R * np.cos(np.radians(lat0))
    return box_half_m - np.maximum(np.abs(dx), np.abs(dy))


def find_cases(df: pd.DataFrame, edges: pd.DataFrame, lon0: float, lat0: float,
               box_half_m: float = 4000.0) -> list[dict]:
    """Group hard traps into cases, ordered by distance from the city centre.

    A case is a weakly connected group of nodes that cannot reach the largest
    SCC and contains at least one hard trap. Its ends are the SCCs with no way
    out: a "dead end" is a single node with no out-edges, anything else is a
    "closed loop".
    """
    df = df.reset_index(drop=True)
    n = len(df)
    idx = pd.Series(np.arange(n), index=df["osmid"].to_numpy())
    known = edges["u"].isin(idx.index) & edges["v"].isin(idx.index)
    src = idx.loc[edges.loc[known, "u"].to_numpy()].to_numpy()
    dst = idx.loc[edges.loc[known, "v"].to_numpy()].to_numpy()

    stuck = ~df["reaches_largest_scc"].to_numpy()
    both = stuck[src] & stuck[dst]
    graph = sp.csr_matrix((np.ones(both.sum()), (src[both], dst[both])), shape=(n, n))
    _, group = connected_components(graph, directed=False)

    scc = df["scc_label"].to_numpy()
    crossing = scc[src] != scc[dst]
    is_end = ~np.isin(scc, np.unique(scc[src[crossing]]))
    gaps = box_edge_gap_m(df["x"], df["y"], lon0, lat0, box_half_m)
    out_degree = df["out_degree"].to_numpy()
    hard = df["hard_trap"].to_numpy()
    dist = df["dist_m"].to_numpy()

    cases = []
    for g in np.unique(group[hard]):
        members = np.flatnonzero((group == g) & stuck)
        ends = members[is_end[members]]
        kinds = sorted({"dead end" if out_degree[i] == 0 else "closed loop" for i in ends})
        rep = ends[np.argmin(dist[ends])]
        cases.append({
            "members": members,
            "n_hard_trap_nodes": int(hard[members].sum()),
            "n_case_nodes": len(members),
            "end_type": " + ".join(kinds),
            "end_gap_to_box_edge_m": round(float(gaps[ends].min())),
            "near_box_edge": bool(gaps[ends].min() <= NEAR_BOX_EDGE_M),
            "lat": round(float(df["y"].iat[rep]), 6),
            "lon": round(float(df["x"].iat[rep]), 6),
            "x": float(df["x"].iat[rep]),
            "y": float(df["y"].iat[rep]),
            "node_ids": " ".join(map(str, sorted(df["osmid"].iloc[members[hard[members]]]))),
            "_sort": float(dist[members].min()),
        })
    cases.sort(key=lambda c: c["_sort"])
    for i, c in enumerate(cases, 1):
        c["case_id"] = i
    return cases


def _values(raw) -> list[str]:
    """GraphML stores OSM multi-values as the text of a Python list."""
    if raw is None:
        return []
    text = str(raw)
    if text.startswith("["):
        try:
            return [str(v) for v in ast.literal_eval(text)]
        except (ValueError, SyntaxError):
            pass
    return [text]


def add_road_evidence(cases: list[dict], graphml: Path, df: pd.DataFrame) -> None:
    """Add OSM road names and tags from every edge touching each case."""
    osmids = df["osmid"].to_numpy()
    owner = {int(osmids[i]): k for k, c in enumerate(cases) for i in c["members"]}
    fields = {"road_names": "name", "road_refs": "ref", "highway_types": "highway",
              "access_tags": "access", "service_tags": "service"}
    found = [{col: set() for col in fields} for _ in cases]
    for u, v, attrs in nx.read_graphml(graphml).edges(data=True):
        for k in {owner.get(int(u)), owner.get(int(v))} - {None}:
            for col, key in fields.items():
                found[k][col].update(_values(attrs.get(key)))
    for case, vals in zip(cases, found):
        for col, seen in vals.items():
            case[col] = "; ".join(sorted(seen)[:6])


def write_worksheet(rows: list[dict], path: Path = WORKSHEET) -> pd.DataFrame:
    """Save the worksheet, carrying over tags and notes already entered."""
    out = pd.DataFrame(rows)
    out["tag"], out["notes"] = "", ""
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        kept = {(s, n): (t, c) for s, n, t, c in zip(old["stem"], old["node_ids"], old["tag"], old["notes"])}
        pairs = [kept.get((s, n), ("", "")) for s, n in zip(out["stem"], out["node_ids"])]
        out["tag"], out["notes"] = [p[0] for p in pairs], [p[1] for p in pairs]
    if EVIDENCE.exists():  # OSM-based suggestions from src/trap_evidence.py, matched by case nodes
        ev = pd.read_csv(EVIDENCE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        hint = {(s, n): (t, r) for s, n, t, r in zip(ev["stem"], ev["node_ids"], ev["suggested_tag"], ev["suggested_reason"])}
        pairs = [hint.get((s, str(n)), ("", "")) for s, n in zip(out["stem"], out["node_ids"])]
        out["suggested_tag"], out["suggested_reason"] = [p[0] for p in pairs], [p[1] for p in pairs]
    out = out[[c for c in COLUMNS if c in out.columns]]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return out


def main() -> None:
    fig_dir = ROOT / "outputs" / "figures" / "city_traps"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in load_cities().iterrows():
        stem = row["stem"]
        df = pd.read_parquet(ROOT / "data" / "pagerank" / f"{stem}.parquet")
        _, edges = city_tables(stem)
        lon0, lat0 = float(row["longitude"]), float(row["latitude"])
        cases = find_cases(df, edges, lon0, lat0, float(row["download_radius_m"]))
        if cases:
            add_road_evidence(cases, ROOT / "data" / "raw_graphs" / f"{stem}.graphml.xml", df)
        plot_city(df, edges, f"{row['city']}, {row['state']}", float(row["study_radius_m"]),
                  fig_dir / f"{stem}_traps_amplification.png", cases=cases, dpi=150, centre=(lon0, lat0))
        for c in cases:
            rows.append({"city": row["city"], "state": row["state"], "stem": stem, **c,
                         "osm_url": f"https://www.openstreetmap.org/?mlat={c['lat']}&mlon={c['lon']}"
                                    f"#map=18/{c['lat']}/{c['lon']}"})
    table = write_worksheet([{k: r.get(k, "") for k in COLUMNS if k not in ("tag", "notes")} for r in rows])
    print(f"{len(table)} cases, {table['n_hard_trap_nodes'].astype(int).sum()} hard-trap nodes -> {WORKSHEET}")


if __name__ == "__main__":
    main()
