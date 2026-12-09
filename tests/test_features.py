from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import FEATURES, attach_labels, is_oneway, local_features, trap_like

ROOT = Path(__file__).resolve().parents[1]


def _hand_graph():
    # 0 -> 1 (100, oneway), 1 -> 2 (200, oneway), 1 <-> 3 (300 each way, two-way)
    src = [0, 1, 1, 3]
    dst = [1, 2, 3, 1]
    length = [100, 200, 300, 300]
    oneway = [True, True, False, False]
    return 4, src, dst, length, oneway


def test_hand_checked_graph():
    # 0 -> 1 -> 2, 1 <-> 3
    # incident edges (in or out):
    #   node 0: 0->1                    oneway 1/1, mean 100
    #   node 1: 0->1, 1->2, 1->3, 3->1  oneway 2/4, mean (100+200+300+300)/4 = 225
    #   node 2: 1->2                    oneway 1/1, mean 200
    #   node 3: 1->3, 3->1              oneway 0/2, mean 300
    # 2-hop reach (other nodes, 1 or 2 hops):
    #   out: 0 -> {1, 2, 3}; 1 -> {2, 3}; 2 -> {}; 3 -> {1, 2}
    #   in:  0 <- {};  1 <- {0, 3}; 2 <- {1, 0, 3}; 3 <- {1, 0}
    #   und: every node sees the other 3 (star around 1)
    f = local_features(*_hand_graph())
    assert f["out_nbrs"].tolist() == [1, 2, 0, 1]
    assert f["in_nbrs"].tolist() == [0, 2, 1, 1]
    assert f["dead_end"].tolist() == [False, False, True, False]
    np.testing.assert_allclose(f["oneway_share"], [1.0, 0.5, 1.0, 0.0])
    assert f["out_reach_2hop"].tolist() == [3, 2, 0, 2]
    assert f["in_reach_2hop"].tolist() == [0, 2, 3, 2]
    assert f["und_reach_2hop"].tolist() == [3, 3, 3, 3]
    np.testing.assert_allclose(f["out_reach_share_2hop"], [1.0, 2 / 3, 0.0, 2 / 3])
    np.testing.assert_allclose(f["mean_edge_m"], [100, 225, 200, 300])
    np.testing.assert_allclose(f["min_out_edge_m"], [100, 200, 0, 300])  # 0 at the dead end (no way out)


def test_columns_and_index():
    f = local_features(*_hand_graph())
    assert list(f.columns) == FEATURES
    assert len(f) == 4
    assert f.index.tolist() == [0, 1, 2, 3]


def test_is_oneway_strings_and_bools():
    assert is_oneway(pd.Series(["True", "False", "true", "FALSE"])).tolist() == [True, False, True, False]
    assert is_oneway(pd.Series([True, False, True])).tolist() == [True, False, True]
    assert is_oneway(pd.Series(["True", "False"])).dtype == bool


def test_is_oneway_guards_against_bool_of_string():
    # the trap: any non-empty string is truthy, so a naive cast marks every street one-way
    assert bool("False") is True
    assert pd.Series(["False"]).astype(bool).tolist() == [True]
    assert is_oneway(pd.Series(["False"])).tolist() == [False]


def test_parallel_edges():
    # 0 -> 1 twice: 100 m one-way and 50 m two-way
    f = local_features(2, [0, 0], [1, 1], [100, 50], [True, False])
    assert f["out_nbrs"].tolist() == [1, 0]
    assert f["in_nbrs"].tolist() == [0, 1]
    assert f["out_reach_2hop"].tolist() == [1, 0]
    assert f["in_reach_2hop"].tolist() == [0, 1]
    assert f["und_reach_2hop"].tolist() == [1, 1]
    assert f["min_out_edge_m"][0] == 50  # the shorter one
    # edge statistics also merge parallel edges, keeping the shortest (50 m,
    # two-way): 1 incident edge per node, not one-way, mean 50
    np.testing.assert_allclose(f["oneway_share"], [0.0, 0.0])
    np.testing.assert_allclose(f["mean_edge_m"], [50, 50])


def test_parallel_edges_input_order_irrelevant():
    a = local_features(2, [0, 0], [1, 1], [100, 50], [True, False])
    b = local_features(2, [0, 0], [1, 1], [50, 100], [False, True])
    pd.testing.assert_frame_equal(a, b)


def test_raw_oneway_strings_rejected():
    # 'False' would silently become True; local_features must refuse strings
    with pytest.raises(TypeError, match="is_oneway"):
        local_features(2, [0], [1], [100], np.array(["False"]))
    with pytest.raises(TypeError):
        local_features(2, [0], [1], [100], ["False"])


def test_attach_labels_missing_row_fails():
    feats = pd.DataFrame({"osmid": [10, 11, 12], "out_nbrs": [1, 2, 3]})
    esc = pd.DataFrame({"osmid": [10, 11], "hard_trap": [False, True], "escape_ratio": [1.0, np.inf]})
    with pytest.raises(ValueError, match="1 study-area nodes"):
        attach_labels(feats, esc)


def test_attach_labels_complete():
    feats = pd.DataFrame({"osmid": [10, 11], "out_nbrs": [1, 2]})
    esc = pd.DataFrame({"osmid": [11, 10], "hard_trap": [True, False], "escape_ratio": [np.inf, 1.0]})
    out = attach_labels(feats, esc)
    assert out["hard_trap"].tolist() == [False, True]
    assert "_merge" not in out.columns


def test_self_loops_change_nothing():
    # hand graph plus 2 -> 2 (10, oneway) and 1 -> 1 (5, two-way)
    n, src, dst, length, oneway = _hand_graph()
    base = local_features(n, src, dst, length, oneway)
    looped = local_features(n, src + [2, 1], dst + [2, 1], length + [10, 5], oneway + [True, False])
    pd.testing.assert_frame_equal(looped, base)
    # node 2 is still a dead end: its self-loop is not a way out
    assert looped["dead_end"][2]


def test_no_node_reaches_itself():
    # 0 <-> 1, 1 -> 2 -> 0, 2 -> 2: every node has a 2-hop cycle back to itself
    f = local_features(3, [0, 1, 1, 2, 2], [1, 0, 2, 0, 2], [1, 1, 1, 1, 1], [False] * 5)
    for col in ("out_reach_2hop", "in_reach_2hop", "und_reach_2hop"):
        assert (f[col] <= 2).all()  # at most the n - 1 = 2 other nodes
    assert f["out_reach_2hop"].tolist() == [2, 2, 2]


def test_isolated_node():
    # 0 -> 1 (100), node 2 has no edges
    f = local_features(3, [0], [1], [100], [True])
    row = f.iloc[2]
    assert row["out_nbrs"] == 0 and row["in_nbrs"] == 0
    assert row["dead_end"]
    assert row["out_reach_2hop"] == 0 and row["in_reach_2hop"] == 0 and row["und_reach_2hop"] == 0
    # no incident edges and no neighbours: 0 / 0 gives NaN
    assert np.isnan(row["oneway_share"])
    assert np.isnan(row["mean_edge_m"])
    assert np.isnan(row["out_reach_share_2hop"])
    assert row["min_out_edge_m"] == 0  # no outgoing edge -> 0, like a dead end


def test_two_hop_boundary():
    # 0 -> 1 -> 2 -> 3: node 3 is 3 hops from 0 and must not count
    f = local_features(4, [0, 1, 2], [1, 2, 3], [1, 1, 1], [True] * 3)
    assert f["out_reach_2hop"].tolist() == [2, 2, 1, 0]
    assert f["in_reach_2hop"].tolist() == [0, 1, 2, 2]
    assert f["und_reach_2hop"].tolist() == [2, 3, 3, 2]


def test_two_way_chain_symmetry():
    # 0 <-> 1 <-> 2
    f = local_features(3, [0, 1, 1, 2], [1, 0, 2, 1], [100, 100, 200, 200], [False] * 4)
    assert f["out_reach_2hop"].tolist() == [2, 2, 2]
    assert (f["out_reach_2hop"] == f["in_reach_2hop"]).all()
    assert (f["out_reach_2hop"] == f["und_reach_2hop"]).all()
    np.testing.assert_allclose(f["out_reach_share_2hop"], 1.0)
    np.testing.assert_allclose(f["oneway_share"], 0.0)


def _trap_inputs():
    # 20 finite eps 1.0, 1.1, ..., 2.9, then inf, then NaN
    eps = np.concatenate([1 + np.arange(20) / 10, [np.inf, np.nan]])
    hard = np.zeros(22, dtype=bool)
    hard[0] = True    # hard trap with the lowest finite eps
    hard[20] = True   # the inf node is a hard trap (as in escape.py)
    return hard, eps


def test_trap_like_cutoff_and_nan():
    hard, eps = _trap_inputs()
    # cutoff over the 20 finite values only (linear interpolation):
    #   pct 10: q 0.90 -> pos 0.90 * 19 = 17.10 -> 2.7 + 0.1 * 0.10 = 2.71 -> 2.8, 2.9
    #   pct  5: q 0.95 -> pos 18.05 -> 2.805 -> 2.9
    #   pct  1: q 0.99 -> pos 18.81 -> 2.881 -> 2.9
    for pct, top in ((10, [18, 19]), (5, [19]), (1, [19])):
        lab = trap_like(hard, eps, pct)
        assert np.isnan(lab[21])                       # skipped node stays NaN
        assert lab[0] == 1.0                           # hard trap with low eps
        assert lab[20] == 1.0                          # inf
        assert np.flatnonzero(lab[:20] == 1).tolist() == [0] + top


def test_trap_like_nan_wins_over_hard_trap():
    # NaN eps is NaN even when flagged hard (the code applies NaN last)
    lab = trap_like([True, False, False], [np.nan, np.nan, 1.0], 5)
    assert np.isnan(lab[0]) and np.isnan(lab[1])
    assert lab[2] == 1.0  # the only finite value is its own cutoff


def test_trap_like_cutoff_ignores_inf():
    # finite 1, 2, 3, 4 and four infs, pct = 50
    # finite-only median = 2.5 -> 3 and 4 are trap-like; with the infs counted
    # the median would sit at inf and 3, 4 would not be
    eps = [1, 2, 3, 4, np.inf, np.inf, np.inf, np.inf]
    lab = trap_like(np.zeros(8, dtype=bool), eps, 50)
    assert lab.tolist() == [0, 0, 1, 1, 1, 1, 1, 1]


def test_trap_like_monotone_in_pct():
    rng = np.random.default_rng(0)
    eps = rng.uniform(1, 3, 500)
    eps[:10] = np.inf
    eps[10:30] = np.nan
    hard = np.zeros(500, dtype=bool)
    hard[:10] = True
    counts = [trap_like(hard, eps, pct).sum() for pct in (1, 5, 10)]
    assert counts[0] < counts[1] < counts[2]
    labs = [trap_like(hard, eps, pct) for pct in (1, 5, 10)]
    ok = labs[0].notna()  # NaN <= NaN is False, so compare only the usable rows
    assert (labs[0][ok] <= labs[1][ok]).all() and (labs[1][ok] <= labs[2][ok]).all()  # nested label sets
    for lab in labs:
        assert lab.isna().tolist() == ok.eq(False).tolist()  # same 20 NaN rows at every pct
    assert labs[0].isna().sum() == 20


BANNED = [
    "scc_label", "scc_size", "in_largest_scc", "reaches_largest_scc", "pr_085", "pr_099",
    "amplification", "dist_m", "d_directed_m", "d_undirected_m", "escape_ratio",
]


def test_no_banned_feature():
    assert not set(BANNED) & set(FEATURES)


@pytest.mark.skipif(
    not (ROOT / "data" / "pagerank" / "boston.parquet").exists()
    or not (ROOT / "data" / "escape" / "boston.parquet").exists()
    or not (ROOT / "data" / "parquet").exists(),
    reason="Boston data not available",
)
def test_boston_sanity(monkeypatch):
    from features import run_city

    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda *a, **k: None)  # don't overwrite data/features
    df = run_city("Boston")
    assert len(df) == 2617
    assert int(df["trap_like_5_percity"].notna().sum()) == 2429
    assert int(df["trap_like_5_percity"].sum()) == 136
    assert int(df["trap_like_1_percity"].sum()) == 40
    assert int(df["trap_like_10_percity"].sum()) == 257
    assert int((df["min_out_edge_m"] == 0).sum()) == int(df["dead_end"].sum()) == 4
    assert not df[FEATURES].isna().any().any()
    assert not set(BANNED) & set(FEATURES)


@pytest.mark.skipif(
    len(list((ROOT / "data" / "features").glob("*.parquet"))) < 50,
    reason="run `python src/features.py --all` first",
)
def test_all_cities_complete():
    files = sorted((ROOT / "data" / "features").glob("*.parquet"))
    assert len(files) == 50
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    assert len(df) == 96852                        # every study-area node, once
    assert df["city"].nunique() == 50
    assert not df.duplicated(["city", "osmid"]).any()
    assert not df[FEATURES].isna().any().any()     # no gaps in any feature
    assert int(df["hard_trap"].sum()) == 323
    assert int(df["dead_end"].sum()) == 127
    assert (df.loc[df["dead_end"], "min_out_edge_m"] == 0).all()
    assert (df.loc[~df["dead_end"], "min_out_edge_m"] > 0).all()


def test_percity_labels_are_named_as_such():
    # whole-city cutoffs must not look like the training label (train.py sets its own per fold)
    files = sorted((ROOT / "data" / "features").glob("*.parquet"))
    if not files:
        pytest.skip("run `python src/features.py --all` first")
    cols = pd.read_parquet(files[0]).columns
    assert {"trap_like_1_percity", "trap_like_5_percity", "trap_like_10_percity"} <= set(cols)
    assert not {"trap_like_1", "trap_like_5", "trap_like_10"} & set(cols)
