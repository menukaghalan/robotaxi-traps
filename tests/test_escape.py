from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from escape import SKIP_NEAR_EXIT_M, escape_ratio, length_matrix

ROOT = Path(__file__).resolve().parents[1]


def test_two_way_street_ratio_is_one():
    # 0 <-> 1 <-> 2, exit = 0
    out = escape_ratio(3, [0, 1, 1, 2], [1, 0, 2, 1], [300, 300, 400, 400], exits=[0])
    assert out["d_directed_m"].tolist() == [0, 300, 700]
    assert out["d_undirected_m"].tolist() == [0, 300, 700]
    assert np.isnan(out["escape_ratio"][0])
    assert out["escape_ratio"][1:].tolist() == [1.0, 1.0]


def test_one_way_detour():
    # 0 -> 1 (300, wrong way for 1), 1 -> 2 (400), 2 -> 0 (500), exit = 0
    # node 1 must drive 1 -> 2 -> 0 = 900 m, but 300 m away as the crow drives
    out = escape_ratio(3, [0, 1, 2], [1, 2, 0], [300, 400, 500], exits=[0])
    assert out["d_directed_m"].tolist() == [0, 900, 500]
    assert out["d_undirected_m"].tolist() == [0, 300, 500]
    assert out["escape_ratio"][1] == 3.0
    assert out["escape_ratio"][2] == 1.0


def test_trapped_node_is_inf():
    # 0 -> 1 only, exit = 0: node 1 cannot drive out
    out = escape_ratio(2, [0], [1], [300], exits=[0])
    assert np.isinf(out["d_directed_m"][1])
    assert out["d_undirected_m"][1] == 300
    assert np.isinf(out["escape_ratio"][1])


def test_near_exit_skip_boundary():
    # 1 -> 0 (199.9), 2 -> 0 (200.0), 3 -> 0 (250), exit = 0
    out = escape_ratio(4, [1, 2, 3], [0, 0, 0], [199.9, SKIP_NEAR_EXIT_M, 250], exits=[0])
    eps = out["escape_ratio"]
    assert np.isnan(eps[1])  # 199.9 < 200
    assert eps[2] == 1.0  # exactly 200 is kept (strict <)
    assert eps[3] == 1.0


def test_exit_nodes_have_zero_distance_and_nan():
    # 1 -> 0 (300), 1 -> 2 (300), exits = 0 and 2
    out = escape_ratio(3, [1, 1], [0, 2], [300, 300], exits=[0, 2])
    for x in (0, 2):
        assert out["d_directed_m"][x] == 0
        assert out["d_undirected_m"][x] == 0
        assert np.isnan(out["escape_ratio"][x])


def test_parallel_edges_keep_min():
    # 0 -> 1 twice (500 and 300)
    W = length_matrix(2, [0, 0], [1, 1], [500, 300])
    assert W.nnz == 1
    assert W[0, 1] == 300  # not 800
    # 1 -> 0 twice (500 and 300), exit = 0
    out = escape_ratio(2, [1, 1], [0, 0], [500, 300], exits=[0])
    assert out["d_directed_m"][1] == 300
    assert out["d_undirected_m"][1] == 300


def test_self_loops_dropped():
    # 0 -> 0 (50), 1 -> 0 (300), 1 -> 1 (10)
    src, dst, w = [0, 1, 1], [0, 0, 1], [50, 300, 10]
    W = length_matrix(2, src, dst, w)
    assert W.nnz == 1
    assert np.all(W.diagonal() == 0)
    with_loops = escape_ratio(2, src, dst, w, exits=[0])
    without = escape_ratio(2, [1], [0], [300], exits=[0])
    pd.testing.assert_frame_equal(with_loops, without)


def test_multiple_exits_uses_nearest():
    # 2 -> 1 -> 0 (300 + 300), 2 -> 3 -> 4 (250 + 250), exits = 0 and 4
    out = escape_ratio(5, [1, 2, 2, 3], [0, 1, 3, 4], [300, 300, 250, 250], exits=[0, 4])
    assert out["d_directed_m"].tolist() == [0, 300, 500, 250, 0]
    assert out["d_undirected_m"].tolist() == [0, 300, 500, 250, 0]


def test_directed_never_shorter_than_undirected():
    rng = np.random.default_rng(0)
    n, m = 40, 120
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    w = rng.uniform(200, 1000, m)
    out = escape_ratio(n, src, dst, w, exits=[0, 1, 2])
    assert np.all(out["d_directed_m"] >= out["d_undirected_m"] - 1e-9)
    eps = out["escape_ratio"].to_numpy()
    finite = eps[np.isfinite(eps)]
    assert finite.size > 0
    assert np.all(finite >= 1 - 1e-12)


def test_isolated_node_is_inf_not_nan():
    # 0 <-> 1, node 2 has no streets at all; exit = 0
    # inf / inf would be NaN ("skipped"); it must be inf ("cannot leave")
    out = escape_ratio(3, [0, 1], [1, 0], [300, 300], exits=[0])
    assert np.isinf(out["d_undirected_m"][2])
    assert np.isinf(out["escape_ratio"][2])


def test_trapped_node_near_exit_is_inf_not_skipped():
    # 0 -> 1 (100 m), exit = 0: node 1 is under 200 m away but can't drive out
    out = escape_ratio(2, [0], [1], [100], exits=[0])
    assert out["d_undirected_m"][1] < SKIP_NEAR_EXIT_M
    assert np.isinf(out["escape_ratio"][1])


def test_no_exits_warns():
    with pytest.warns(UserWarning, match="no exit nodes"):
        out = escape_ratio(2, [0, 1], [1, 0], [300, 300], exits=[])
    assert np.isinf(out["escape_ratio"]).all()


@pytest.mark.skipif(
    not (ROOT / "data" / "pagerank" / "boston.parquet").exists() or not (ROOT / "data" / "parquet").exists(),
    reason="Boston data not available",
)
def test_boston_sanity(monkeypatch):
    from escape import run_city

    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda *a, **k: None)  # don't overwrite data/escape
    df = run_city("Boston")
    eps = df["escape_ratio"]
    assert len(df) == 2617
    assert int(np.isinf(eps).sum()) == 15
    assert df.loc[np.isinf(eps), "hard_trap"].all()
    finite = eps[np.isfinite(eps)]
    assert np.all(finite >= 1 - 1e-12)


def test_all_flag_runs_every_city(monkeypatch, capsys):
    import escape
    from cities import load_cities

    calls = []

    def fake_run_city(name, state=None):
        calls.append((name, state))
        return pd.DataFrame({"hard_trap": [True, False, False],
                             "escape_ratio": [np.inf, 1.0, np.nan]})

    monkeypatch.setattr(escape, "run_city", fake_run_city)  # don't touch data/escape
    escape.main(["--all"])
    expected = [(c.city, c.state) for c in load_cities().itertuples()]
    assert calls == expected
    assert len(calls) == 50
    out = capsys.readouterr().out
    assert "50 cities" in out


def test_city_and_all_are_exclusive():
    import escape

    with pytest.raises(SystemExit):
        escape.main(["--city", "Boston", "--all"])
    with pytest.raises(SystemExit):
        escape.main([])
