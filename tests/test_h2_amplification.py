"""H2 checks on a synthetic grid 'city' where every trap role is known in advance.

The theory being checked (dead ends as self-loops, A = PR(0.99) / PR(0.85)):
    * a node nothing drives into keeps only its teleport share: A = 0.01 / 0.15 = 1/15
    * an isolated two-way fragment keeps exactly its teleport share: A = 1
    * a sink a car can drive into soaks up rank as teleportation weakens: A > 1
    * a feeder on the way into a sink passes its rank on: A < 1
"""
import numpy as np
import pandas as pd
import pytest

from city_pagerank import analyse_city
from h2_amplification import (NO_INFLOW_A, PRIMARY, _edge_index, evaluate, paired, sink_nodes,
                              trap_roles, verdict)
from test_city_pagerank import LAT0, LON0, grid_city


def city_with_every_role():
    nodes, edges, loop = grid_city()            # loop 1 -> 2 <-> 1, 2 -> 3 -> 1: a closed-loop sink
    ids = nodes["osmid"].to_numpy()
    a, b = ids[100], ids[300]
    extra_nodes = pd.DataFrame({
        "osmid": [7, 8, 20, 21, 30],
        "x": LON0 + np.array([0.0021, 0.0023, -0.0021, -0.0023, 0.0025]),
        "y": LAT0 + np.array([0.0015, 0.0016, -0.0015, -0.0016, -0.0025]),
    })
    extra_edges = pd.DataFrame({
        "u": [a, 7, 20, 21, 30], "v": [7, 8, 21, 20, b],
        # a -> 7 -> 8: feeder 7, dead-end sink 8; 20 <-> 21 isolated; 30 -> b: no way in
    })
    extra_edges["key"], extra_edges["length"], extra_edges["oneway"] = 0, 100.0, True
    nodes = pd.concat([nodes, extra_nodes], ignore_index=True)
    edges = pd.concat([edges, extra_edges], ignore_index=True)
    return nodes, edges, {"loop": loop, "feeder": 7, "dead_end": 8, "isolated": [20, 21], "no_way_in": 30}


@pytest.fixture(scope="module")
def city():
    nodes, edges, known = city_with_every_role()
    df = analyse_city(nodes, edges, LON0, LAT0, radius_m=600)
    src, dst, _ = _edge_index(df, edges)
    from scc import can_reach
    enter = can_reach(len(df), dst, src, np.flatnonzero(df["in_largest_scc"]))
    sink = sink_nodes(len(df), src, dst, df["scc_label"])
    df["role"] = trap_roles(df["hard_trap"], enter, sink)
    return df.set_index("osmid"), known


def test_roles(city):
    df, k = city
    assert set(df.loc[k["loop"], "role"]) == {"trap sink"}
    assert df.loc[k["dead_end"], "role"] == "trap sink"
    assert df.loc[k["feeder"], "role"] == "trap feeder"
    assert set(df.loc[k["isolated"], "role"]) == {"isolated fragment"}
    assert df.loc[k["no_way_in"], "role"] == "no way in"
    assert (df.drop(k["loop"] + k["isolated"] + [k["feeder"], k["dead_end"], k["no_way_in"]])["role"] == "normal").all()


def test_amplification_theory(city):
    df, k = city
    amp = df["amplification"]
    assert amp.loc[k["no_way_in"]] == pytest.approx(NO_INFLOW_A, rel=1e-9)
    np.testing.assert_allclose(amp.loc[k["isolated"]], 1.0, rtol=1e-9)
    assert amp.loc[k["dead_end"]] > 1 and amp.loc[k["loop"]].min() > 1
    assert amp.loc[k["feeder"]] < 1
    # every sink outranks every non-trap node
    sinks = df["role"].eq("trap sink")
    assert amp[sinks].min() > amp[~df["hard_trap"]].max()


def test_sink_nodes_on_a_chain():
    # 0 -> 1 -> 2, 2 <-> 3: only {2, 3} has no edge leaving it
    src, dst = np.array([0, 1, 2, 3]), np.array([1, 2, 3, 2])
    from scc import strong_components
    labels, _ = strong_components(4, src, dst)
    assert sink_nodes(4, src, dst, labels).tolist() == [False, False, True, True]


def _toy_table(n_cities=6, seed=0):
    """Fake node table: positives get a high 'amp_099' and normal degrees."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cities):
        n = 200
        hard = np.zeros(n, bool)
        hard[:4] = True
        eps = rng.uniform(1, 2, n)
        eps[hard] = np.inf
        rows.append(pd.DataFrame({
            "stem": f"c{c}", "city": f"C{c}", "hard_trap": hard, "escape_ratio": eps,
            "amp_099": np.where(hard, 5.0, rng.uniform(0.5, 1.5, n)),
            "amp_095": 1.0, "amp_0999": 1.0, "amp_099_teleport": 1.0, "pr_085": 1.0, "pr_099": 1.0,
            "in_degree": 2, "out_degree": 2, "near_box_edge": False,
            "role": np.where(hard, "trap sink", "normal"),
        }))
    t = pd.concat(rows, ignore_index=True)
    for p in (1, 5, 10):
        top = t["escape_ratio"] >= t.loc[np.isfinite(t["escape_ratio"]), "escape_ratio"].quantile(1 - p / 100)
        t[f"trap_like_{p}"] = (t["hard_trap"] | top).astype(float)
        t[f"trap_like_{p}_city"] = t[f"trap_like_{p}"]
    return t


def test_evaluate_paired_and_verdict_on_a_perfect_detector():
    t = _toy_table()
    summary, per_city = evaluate(t)
    row = summary[(summary["label"] == "hard trap") & (summary["detector"] == PRIMARY)].iloc[0]
    assert row["macro_auc"] == 1.0 and row["pooled_auc"] == 1.0 and row["cities"] == 6
    assert row["recall_top1pct"] == pytest.approx(2 / 4)   # 2 slots per city of 200, 4 traps each
    deg = summary[(summary["label"] == "hard trap") & (summary["detector"] == "low out-degree")].iloc[0]
    assert deg["macro_auc"] == 0.5                          # every node has out-degree 2
    pairs = paired(per_city)
    p = pairs[(pairs["label"] == "hard trap") & (pairs["baseline"] == "low out-degree")].iloc[0]
    assert p["wins"] == 6 and p["mean_auc_diff"] == pytest.approx(0.5)
    v = verdict(summary, pairs).set_index("label")
    assert bool(v.loc["hard trap", "h2_supported"])
