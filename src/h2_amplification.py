"""H2: does PageRank amplification flag trap-like intersections better than
chance and better than degree alone?

    A(v) = PR(v; d = 0.99) / PR(v; d = 0.85)        (dead ends get self-loops)

Step 1 builds one row per study-area intersection for all 50 cities
(data/h2/nodes.parquet):
    * PageRank at d = 0.85, 0.95, 0.99, 0.999, plus d = 0.85 and 0.99 with the
      textbook "teleport" dead ends, and the amplifications built from them.
      Power iteration is checked against a direct sparse solve in every city.
    * Labels, none of them built from PageRank (team rule, so the test is fair):
      hard_trap (src/scc.py), escape ratio (src/escape.py) and trap-like at
      1/5/10% (src/features.py), with one cutoff pooled over all 50 cities.
      H2 has no training step, so no city is held out to set the cutoff.
    * The role of each intersection, from the graph structure:
        trap sink           hard trap a car CAN drive into, inside the strongly
                            connected piece the trap ends in (dead end or closed loop)
        trap feeder         hard trap a car can drive into, on the way to a sink
        isolated fragment   hard trap that cannot be entered from the main network
        no way in           not a trap, but cannot be entered from the main network
        normal              everything else
    * The hard-trap case id from src/trap_cases.py, so results match the tagging
      worksheet.

Step 2 scores every (label, detector) pair. Detector directions are fixed in
advance (higher = more suspicious): high A, high PageRank, LOW out-degree,
LOW degree, more in- than out-edges. Cities, not intersections, are the
independent units, so CIs resample whole cities and the A-vs-baseline test is a
paired Wilcoxon test over cities.

Pre-registered test (team plan): labels hard_trap and trap_like_{1,5,10}.
Everything else (roles, damping and dead-end sensitivity, cases) is
exploratory and is reported as such.

    python src/h2_amplification.py           # about 30 seconds
    python src/h2_amplification.py --reuse   # step 2 only, from data/h2/nodes.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from cities import city_tables, load_cities
from city_pagerank import analyse_city
from detection import average_precision, bootstrap_mean_ci, roc_auc, top_share
from escape import escape_ratio
from features import trap_like
from pagerank import pagerank, pagerank_sparse_solve
from scc import can_reach
from trap_cases import find_cases

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / "data" / "h2" / "nodes.parquet"
EVIDENCE = ROOT / "outputs" / "tables" / "hard_trap_evidence.csv"   # from src/trap_evidence.py (optional)
TAB = ROOT / "outputs" / "tables"

D_LOW = 0.85
D_HIGH = (0.95, 0.99, 0.999)
PCTS = (1, 5, 10)
TOP_SHARE = 0.01        # "flag the top 1% of intersections in each city"
PRIMARY = "A 0.99/0.85"
DEGREE_BASELINES = ("low out-degree", "low degree")
NO_INFLOW_A = (1 - 0.99) / (1 - D_LOW)   # A of a node nothing drives into: exactly 1/15

# detector name -> how to compute it from the node table (higher = more suspicious)
SCORES = {
    "A 0.99/0.85": lambda t: t["amp_099"],
    "A 0.95/0.85": lambda t: t["amp_095"],
    "A 0.999/0.85": lambda t: t["amp_0999"],
    "A 0.99/0.85, teleport dead ends": lambda t: t["amp_099_teleport"],
    "PageRank 0.85": lambda t: t["pr_085"],
    "PageRank 0.99": lambda t: t["pr_099"],
    "low out-degree": lambda t: -t["out_degree"],
    "low degree": lambda t: -(t["in_degree"] + t["out_degree"]),
    "in minus out": lambda t: t["in_degree"] - t["out_degree"],
}


# ---------------------------------------------------------------- step 1

def _edge_index(df: pd.DataFrame, edges: pd.DataFrame):
    """Edge endpoints as row numbers of df (the same order analyse_city uses)."""
    idx = pd.Series(np.arange(len(df)), index=df["osmid"].to_numpy())
    e = edges[edges["u"].isin(idx.index) & edges["v"].isin(idx.index)]
    return (idx.loc[e["u"].to_numpy()].to_numpy(), idx.loc[e["v"].to_numpy()].to_numpy(),
            e["length"].to_numpy(float))


def sink_nodes(n: int, src, dst, scc_label) -> np.ndarray:
    """True for nodes whose strongly connected component has no edge leaving it."""
    scc = np.asarray(scc_label)
    crossing = scc[src] != scc[dst]
    return ~np.isin(scc, np.unique(scc[src[crossing]]))


def trap_roles(hard_trap, enterable, sink) -> np.ndarray:
    hard_trap, enterable, sink = (np.asarray(a, dtype=bool) for a in (hard_trap, enterable, sink))
    return np.select(
        [hard_trap & enterable & sink, hard_trap & enterable, hard_trap, ~enterable],
        ["trap sink", "trap feeder", "isolated fragment", "no way in"], default="normal")


def city_nodes(row) -> tuple[pd.DataFrame, dict]:
    """Study-area node table for one city, plus a solver check record."""
    nodes, edges = city_tables(row["stem"])
    lon0, lat0 = float(row["longitude"]), float(row["latitude"])
    radius = float(row["study_radius_m"])
    df = analyse_city(nodes, edges, lon0, lat0, radius)          # d = 0.85 / 0.99, self-loop dead ends
    n = len(df)
    src, dst, length = _edge_index(df, edges)

    ranks, check = {}, {"stem": row["stem"], "nodes": n, "edges": len(src)}
    for d in (D_LOW, *D_HIGH):
        res = pagerank(n, src, dst, d=d, dangling="self", max_iter=200_000)
        exact = pagerank_sparse_solve(n, src, dst, d=d, dangling="self")
        ranks[d] = res.ranks
        check[f"iterations_{d}"] = res.iterations
        check[f"converged_{d}"] = res.converged
        check[f"max_rel_err_{d}"] = float(np.max(np.abs(res.ranks - exact) / exact))
    tele = {}
    for d in (D_LOW, 0.99):
        tele[d] = pagerank(n, src, dst, d=d, dangling="teleport").ranks
        exact = pagerank_sparse_solve(n, src, dst, d=d, dangling="teleport")
        check[f"max_rel_err_teleport_{d}"] = float(np.max(np.abs(tele[d] - exact) / exact))
    # analyse_city's own amplification must be the one we recompute here
    check["amp_matches_runner"] = bool(np.allclose(df["amplification"], ranks[0.99] / ranks[D_LOW], rtol=1e-6))

    giant = np.flatnonzero(df["in_largest_scc"].to_numpy())
    df["enterable"] = can_reach(n, dst, src, giant)     # reachable FROM the largest SCC
    df["sink"] = sink_nodes(n, src, dst, df["scc_label"])
    df["role"] = trap_roles(df["hard_trap"], df["enterable"], df["sink"])
    for d, col in ((0.95, "amp_095"), (0.99, "amp_099"), (0.999, "amp_0999")):
        df[col] = ranks[d] / ranks[D_LOW]
    df["amp_099_teleport"] = tele[0.99] / tele[D_LOW]

    exits = np.flatnonzero(~df["in_study_area"].to_numpy() & df["reaches_largest_scc"].to_numpy())
    eps = escape_ratio(n, src, dst, length, exits)
    df["escape_ratio"] = eps["escape_ratio"].to_numpy()

    df["case_id"] = 0
    df["end_type"] = ""
    df["near_box_edge"] = False   # case ends within 250 m of the download box edge
    for c in find_cases(df, edges, lon0, lat0, float(row["download_radius_m"])):
        df.loc[c["members"], "case_id"] = c["case_id"]
        df.loc[c["members"], "end_type"] = c["end_type"]
        df.loc[c["members"], "near_box_edge"] = c["near_box_edge"]

    out = df[df["in_study_area"]].drop(columns=["in_study_area", "amplification"])
    out.insert(0, "stem", row["stem"])
    out.insert(1, "city", f"{row['city']}, {row['state']}")
    return out.reset_index(drop=True), check


def build_nodes() -> pd.DataFrame:
    parts, checks = [], []
    for _, row in load_cities().iterrows():
        part, check = city_nodes(row)
        parts.append(part)
        checks.append(check)
        print(f"{row['city']:>16}: {len(part):5d} study nodes, {int(part['hard_trap'].sum()):3d} hard traps")
    t = pd.concat(parts, ignore_index=True)
    for pct in PCTS:   # one cutoff pooled over all 50 cities (Member 3's definition)
        t[f"trap_like_{pct}"] = trap_like(t["hard_trap"].to_numpy(), t["escape_ratio"].to_numpy(), pct).to_numpy()
        col = f"trap_like_{pct}_city"   # sensitivity: cutoff set per city
        t[col] = np.nan
        for _, g in t.groupby("stem"):
            t.loc[g.index, col] = trap_like(g["hard_trap"].to_numpy(), g["escape_ratio"].to_numpy(), pct).to_numpy()
    NODES.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(NODES, index=False)
    checks = pd.DataFrame(checks)
    TAB.mkdir(parents=True, exist_ok=True)
    checks.to_csv(TAB / "pagerank_solver_check.csv", index=False)
    worst = checks.filter(like="max_rel_err").to_numpy().max()
    print(f"power iteration vs sparse solve: worst relative error {worst:.2e}; "
          f"all converged: {bool(checks.filter(like='converged').to_numpy().all())}; "
          f"runner amplification reproduced: {bool(checks['amp_matches_runner'].all())}")
    return t


# ---------------------------------------------------------------- step 2

def labels(t: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series, str]]:
    """label name -> (positive mask, rows to evaluate on, kind)."""
    every = pd.Series(True, index=t.index)
    has_eps = t["escape_ratio"].notna()
    not_trap = ~t["hard_trap"]
    role = t["role"]
    sink = role.eq("trap sink")
    out = {"hard trap": (t["hard_trap"], every, "pre-registered")}
    for pct in PCTS:
        out[f"trap-like {pct}%"] = (t[f"trap_like_{pct}"].eq(1), has_eps, "pre-registered")
    for pct in PCTS:
        out[f"trap-like {pct}% (cutoff per city)"] = (t[f"trap_like_{pct}_city"].eq(1), has_eps, "sensitivity")
    edge = t["hard_trap"] & t["near_box_edge"]   # cases that end within 250 m of the download box edge
    out["hard trap (box-edge cases removed)"] = (t["hard_trap"] & ~edge, ~edge, "sensitivity")
    if "suggested_tag" in t:   # OSM-based suggestions; the hand tags agree on every real / map error case
        genuine = t["hard_trap"] & t["suggested_tag"].isin(["real", "map error"])
        artifact = t["hard_trap"] & ~genuine
        out["hard trap (suggested real or map error only)"] = (genuine, ~artifact, "sensitivity")
    roles = {
        "trap sink": sink,
        "dead-end sink": sink & t["out_degree"].eq(0),
        "closed-loop sink": sink & t["out_degree"].gt(0),
        "trap feeder": role.eq("trap feeder"),
        "isolated fragment": role.eq("isolated fragment"),
    }
    for name, pos in roles.items():  # each trap role against the non-trap intersections only
        out[name] = (pos, pos | not_trap, "exploratory")
    soft = t["trap_like_5"].eq(1) & not_trap
    out["soft trap (eps top 5%, not hard)"] = (soft, has_eps & not_trap, "exploratory")
    return out


def score_table(t: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({name: f(t).astype(float) for name, f in SCORES.items()}, index=t.index)


def evaluate(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary per label x detector, per-city AUC long table)."""
    S = score_table(t)
    summary, per_city = [], []
    for lname, (pos, domain, kind) in labels(t).items():
        sub = t[domain]
        y_all = pos[domain].to_numpy()
        for sname in SCORES:
            s_all = S.loc[domain, sname].to_numpy()
            hits = flagged = 0.0
            aucs = []
            for stem, g in sub.groupby("stem", sort=False):
                rows = sub.index.get_indexer(g.index)
                y, s = y_all[rows], s_all[rows]
                auc = roc_auc(y, s)
                aucs.append(auc)
                per_city.append({"label": lname, "detector": sname, "stem": stem,
                                 "positives": int(y.sum()), "nodes": len(y), "auc": auc})
                top = top_share(y, s, TOP_SHARE)
                hits += top["hits"]
                flagged += top["k"]
            mean, lo, hi = bootstrap_mean_ci(aucs)
            prevalence = float(y_all.mean())
            ap = average_precision(y_all, s_all)
            summary.append({
                "label": lname, "kind": kind, "detector": sname,
                "positives": int(y_all.sum()), "nodes": len(y_all), "prevalence": prevalence,
                "cities": int(np.sum(~np.isnan(aucs))),
                "macro_auc": mean, "macro_auc_lo": lo, "macro_auc_hi": hi,
                "pooled_auc": roc_auc(y_all, s_all),
                "average_precision": ap, "ap_lift": ap / prevalence if prevalence else np.nan,
                "precision_top1pct": hits / flagged if flagged else np.nan,
                "recall_top1pct": hits / y_all.sum() if y_all.sum() else np.nan,
            })
    return pd.DataFrame(summary), pd.DataFrame(per_city)


def paired(per_city: pd.DataFrame, primary: str = PRIMARY) -> pd.DataFrame:
    """A vs every other detector, paired by city: mean AUC difference, CI, Wilcoxon."""
    wide = per_city.pivot_table(index=["label", "stem"], columns="detector", values="auc")
    rows = []
    for lname, g in wide.groupby(level="label", sort=False):
        for other in SCORES:
            if other == primary:
                continue
            diff = (g[primary] - g[other]).dropna().to_numpy()
            mean, lo, hi = bootstrap_mean_ci(diff)
            nonzero = diff[np.abs(diff) > 1e-12]
            p = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 5 else np.nan
            rows.append({"label": lname, "primary": primary, "baseline": other, "cities": len(diff),
                         "mean_auc_diff": mean, "diff_lo": lo, "diff_hi": hi,
                         "wins": int((diff > 1e-12).sum()), "ties": int((np.abs(diff) <= 1e-12).sum()),
                         "losses": int((diff < -1e-12).sum()), "wilcoxon_p": p})
    return pd.DataFrame(rows)


def verdict(summary: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The pre-registered H2 decision for each pre-registered label."""
    rows = []
    for lname in summary.loc[summary["kind"].eq("pre-registered"), "label"].unique():
        a = summary[(summary["label"] == lname) & (summary["detector"] == PRIMARY)].iloc[0]
        vs = pairs[(pairs["label"] == lname) & pairs["baseline"].isin(DEGREE_BASELINES)]
        beats_chance = a["macro_auc_lo"] > 0.5
        beats_degree = bool((vs["diff_lo"] > 0).all())
        rows.append({
            "label": lname, "macro_auc_A": a["macro_auc"], "ci": f"[{a['macro_auc_lo']:.3f}, {a['macro_auc_hi']:.3f}]",
            "better_than_chance": bool(beats_chance),
            **{f"auc_diff_vs_{b.replace(' ', '_')}": float(vs.loc[vs['baseline'] == b, 'mean_auc_diff'].iloc[0])
               for b in DEGREE_BASELINES},
            "better_than_degree": beats_degree,
            "h2_supported": bool(beats_chance and beats_degree),
        })
    return pd.DataFrame(rows)


def roles_table(t: pd.DataFrame) -> pd.DataFrame:
    g = t.groupby("role")["amp_099"]
    out = g.agg(nodes="size", A_min="min", A_median="median", A_max="max").reset_index()
    out["cases"] = [t.loc[(t["role"] == r) & (t["case_id"] > 0), ["stem", "case_id"]].drop_duplicates().shape[0]
                    for r in out["role"]]
    no_in = t["in_degree"].eq(0)
    out["no_inflow_nodes"] = [int((no_in & t["role"].eq(r)).sum()) for r in out["role"]]
    out["no_inflow_A_equals_1/15"] = [bool(np.allclose(t.loc[no_in & t["role"].eq(r), "amp_099"], NO_INFLOW_A))
                                      if (no_in & t["role"].eq(r)).any() else np.nan for r in out["role"]]
    order = ["trap sink", "trap feeder", "isolated fragment", "no way in", "normal"]
    return out.set_index("role").loc[[r for r in order if r in set(out["role"])]].reset_index()


def city_table(t: pd.DataFrame, per_city: pd.DataFrame) -> pd.DataFrame:
    rows = []
    auc = per_city.set_index(["label", "detector", "stem"])["auc"]
    for stem, g in t.groupby("stem", sort=False):
        sinks = g[g["role"].eq("trap sink")]
        normal_max = g.loc[~g["hard_trap"], "amp_099"].max()
        rows.append({
            "stem": stem, "city": g["city"].iat[0], "study_nodes": len(g),
            "hard_traps": int(g["hard_trap"].sum()),
            "trap_sinks": len(sinks), "closed_loop_sinks": int(sinks["out_degree"].gt(0).sum()),
            "trap_feeders": int(g["role"].eq("trap feeder").sum()),
            "isolated_fragment_nodes": int(g["role"].eq("isolated fragment").sum()),
            "min_sink_A": sinks["amp_099"].min() if len(sinks) else np.nan,
            "max_non_trap_A": normal_max,
            "sinks_all_above_non_traps": bool(sinks["amp_099"].min() > normal_max) if len(sinks) else np.nan,
            **{f"auc_{lab}_{det}".replace(" ", "_").replace("%", "pct").replace("/", "_"): auc.get((lab, det, stem), np.nan)
               for lab in ("hard trap", "trap-like 5%", "trap sink") for det in (PRIMARY, "low out-degree")},
        })
    return pd.DataFrame(rows)


def case_table(t: pd.DataFrame) -> pd.DataFrame:
    """Per hard-trap case: is any of its intersections in the city's top 1% by A, or by low out-degree?

    Uses mid-rank percentiles, so a tie group straddling the 99th percentile counts as
    flagged only if its average rank is above it (no city's out-degree-0 group is
    large enough for this to differ from the expected-hits rule in top_share).
    """
    t = t.copy()
    for name in (PRIMARY, "low out-degree"):
        s = SCORES[name](t)
        t[name] = s.groupby(t["stem"]).transform(lambda x: pd.Series(rankdata(x) / len(x), index=x.index))
    c = t[t["case_id"] > 0].groupby(["stem", "case_id"]).agg(
        city=("city", "first"), end_type=("end_type", "first"), hard_trap_nodes=("hard_trap", "sum"),
        enterable=("enterable", "any"), has_sink=("role", lambda r: r.eq("trap sink").any()),
        best_pct_A=(PRIMARY, "max"), best_pct_out=("low out-degree", "max")).reset_index()
    c["flagged_by_A_top1pct"] = c["best_pct_A"] >= 1 - TOP_SHARE
    c["flagged_by_out_degree_top1pct"] = c["best_pct_out"] >= 1 - TOP_SHARE
    return c


def near_traps(t: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    """Highest-A intersections that are NOT hard traps: candidates for 'slow to leave' areas."""
    top = t[~t["hard_trap"]].nlargest(k, "amp_099")
    out = top[["city", "osmid", "y", "x", "dist_m", "in_degree", "out_degree", "pr_085", "pr_099",
               "amp_099", "amp_0999", "escape_ratio"]].rename(columns={"y": "lat", "x": "lon"})
    out["osm_url"] = [f"https://www.openstreetmap.org/?mlat={a:.6f}&mlon={b:.6f}#map=17/{a:.6f}/{b:.6f}"
                      for a, b in zip(out["lat"], out["lon"])]
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reuse", action="store_true", help="skip step 1 and read data/h2/nodes.parquet")
    a = p.parse_args(argv)
    t = pd.read_parquet(NODES) if a.reuse else build_nodes()
    if EVIDENCE.exists():
        ev = pd.read_csv(EVIDENCE, encoding="utf-8-sig", keep_default_na=False)[["stem", "case_id", "suggested_tag"]]
        t = t.merge(ev, on=["stem", "case_id"], how="left", validate="m:1")
        t["suggested_tag"] = t["suggested_tag"].fillna("")

    summary, per_city = evaluate(t)
    pairs = paired(per_city)
    v = verdict(summary, pairs)
    TAB.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(TAB / "h2_detection.csv", index=False)
    per_city.round(4).to_csv(TAB / "h2_city_auc.csv", index=False)
    pairs.round({c: 4 for c in pairs.columns if c != "wilcoxon_p"}).to_csv(TAB / "h2_paired.csv", index=False)
    v.round(4).to_csv(TAB / "h2_verdict.csv", index=False)
    roles_table(t).round(4).to_csv(TAB / "h2_roles.csv", index=False)
    city_table(t, per_city).round(4).to_csv(TAB / "h2_cities.csv", index=False)
    cases = case_table(t)
    cases.round(4).to_csv(TAB / "h2_cases.csv", index=False)
    near_traps(t).round(4).to_csv(TAB / "h2_near_traps.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["label", "detector", "positives", "macro_auc", "macro_auc_lo", "macro_auc_hi", "pooled_auc",
            "ap_lift", "recall_top1pct"]
    keep = summary["detector"].isin([PRIMARY, "low out-degree", "low degree", "PageRank 0.85"])
    print(summary.loc[keep, cols].round(3).to_string(index=False))
    print("\nPre-registered H2 verdict:")
    print(v.round(3).to_string(index=False))
    print("\nRoles:")
    print(roles_table(t).round(3).to_string(index=False))
    flagged = cases.groupby(["enterable", "end_type"])[["flagged_by_A_top1pct", "flagged_by_out_degree_top1pct"]].agg(["sum", "size"])
    print("\nHard-trap cases flagged in the city's top 1%:")
    print(flagged.to_string())


if __name__ == "__main__":
    main()
