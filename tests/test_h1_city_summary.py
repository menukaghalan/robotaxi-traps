from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from h1_city_summary import FIXED_CUTOFF, build, oneway_share, share_at_least

ROOT = Path(__file__).resolve().parents[1]
ESCAPE = ROOT / "data" / "escape"


def _eps():
    # 4 finite, 1 inf (hard trap), 2 NaN (skipped, within 200 m of an exit)
    return np.array([1.0, 1.2, 1.5, 2.0, np.inf, np.nan, np.nan])


def test_share_at_least_hand_checked():
    # usable = [1.0, 1.2, 1.5, 2.0, inf] (5 values, the 2 NaN dropped from the denominator)
    # >= 1.5: 1.5, 2.0, inf -> 3 / 5 = 60%
    assert share_at_least(_eps(), 1.5) == 60.0
    # >= 1.0: all 5 -> 100%;  >= 1.1: 1.2, 1.5, 2.0, inf -> 4 / 5 = 80%
    assert share_at_least(_eps(), 1.0) == 100.0
    assert share_at_least(_eps(), 1.1) == 80.0


def test_share_at_least_inf_beats_any_cutoff():
    # cutoff above every finite value: only inf counts -> 1 / 5 = 20%
    assert share_at_least(_eps(), 10.0) == 20.0
    assert share_at_least(_eps(), 1e300) == 20.0
    # inf >= inf is True, so a cutoff of inf gives the hard-trap share
    assert share_at_least(_eps(), np.inf) == 20.0


def test_share_at_least_nan_not_in_denominator():
    # same usable values with and without extra NaNs
    no_nan = np.array([1.0, 1.2, 1.5, 2.0, np.inf])
    many_nan = np.concatenate([no_nan, np.full(100, np.nan)])
    assert share_at_least(no_nan, 1.5) == share_at_least(many_nan, 1.5) == 60.0


def test_share_at_least_cutoff_is_inclusive():
    # a value exactly at the cutoff counts (>=, not >)
    assert share_at_least(np.array([1.5]), 1.5) == 100.0
    assert share_at_least(np.array([np.nextafter(1.5, 0)]), 1.5) == 0.0  # just below
    # 1.4, 1.5, 1.6 at cutoff 1.5 -> 1.5 and 1.6 -> 2 / 3
    np.testing.assert_allclose(share_at_least(np.array([1.4, 1.5, 1.6]), 1.5), 200 / 3)
    assert FIXED_CUTOFF == 1.5


def test_share_at_least_all_nan_is_nan_with_warning():
    # no usable values: the mean of an empty array is 0 / 0, numpy warns and returns NaN
    # (it does not raise; build() would show NaN for such a city's hard_to_leave columns)
    # errstate hides numpy's second warning, "invalid value encountered" from the 0 / 0
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"), np.errstate(invalid="ignore"):
        out = share_at_least(np.array([np.nan, np.nan]), FIXED_CUTOFF)
    assert np.isnan(out)


needs_all_cities = pytest.mark.skipif(
    not ESCAPE.is_dir() or len(list(ESCAPE.glob("*.parquet"))) < 50 or not (ROOT / "data" / "parquet").exists(),
    reason="escape ratios for all 50 cities not available",
)


@pytest.fixture(scope="module")
def table():
    return build()  # never main(): it would overwrite outputs/tables/h1_city_escape.csv


def _city_eps(stem):
    return pd.read_parquet(ESCAPE / f"{stem}.parquet")["escape_ratio"].to_numpy(float)


@needs_all_cities
def test_one_row_per_city_and_node_counts(table):
    assert len(table) == 50
    assert table["stem"].is_unique
    assert int(table["nodes_study"].sum()) == 96852
    # 96852 study-area nodes - 5846 skipped (NaN) = 91006 usable
    assert int(table["usable"].sum()) == 91006
    assert (table["usable"] <= table["nodes_study"]).all()
    for stem, n, usable in zip(table["stem"], table["nodes_study"], table["usable"]):
        skipped = int(np.isnan(_city_eps(stem)).sum())
        assert usable + skipped == n, stem


@needs_all_cities
def test_cutoff_p95_is_one_pooled_value(table):
    assert table["cutoff_p95"].nunique() == 1
    cutoff = table["cutoff_p95"].iloc[0]
    assert cutoff > 1
    # recompute from the files: all 50 cities' finite eps in one pool
    pooled = np.concatenate([e[np.isfinite(e)] for e in map(_city_eps, table["stem"])])
    assert pooled.size == 91006 - 323  # usable minus the inf hard traps = 90683
    assert cutoff == pytest.approx(float(np.quantile(pooled, 0.95)), abs=1e-12)
    # the stored cutoff must reproduce the stored percentages (it used to be rounded and didn't)
    for stem, pct in zip(table["stem"], table["hard_to_leave_pct_p95"]):
        eps = _city_eps(stem)
        usable = eps[~np.isnan(eps)]
        assert round(100.0 * float((usable >= cutoff).mean()), 3) == pct
    # quantile position 0.95 * (90683 - 1) = 86147.9, so the sorted values at
    # 86148 .. 90682 are >= the cutoff: 4535 finite, plus 323 inf = 4858 nodes
    n_hard = (table["hard_to_leave_pct_p95"] / 100 * table["usable"]).round()
    assert int(n_hard.sum()) == 4858
    # each city's own 95th percentile (1.036 .. 1.426) would put every city near
    # 5% + its hard-trap share (at most 1.667%); one shared cutoff spreads them out
    assert table["hard_to_leave_pct_p95"].min() < 4
    assert table["hard_to_leave_pct_p95"].max() > 8


@needs_all_cities
def test_hard_trap_total(table):
    # hard_trap_pct is rounded to 3 decimals: at most 0.0005% of ~3000 usable
    # = 0.015 of a node, so rounding back recovers the exact count
    n_traps = (table["hard_trap_pct"] / 100 * table["usable"]).round()
    assert int(n_traps.sum()) == 323


@needs_all_cities
def test_boston_row(table):
    b = table.loc[table["stem"] == "boston"].iloc[0]
    # Member 1's exploration table: 2446 one-way of 5546 edges = 44.1039% -> 44.10
    assert b["edges_study"] == 5546
    assert b["oneway_edges"] == 2446
    assert abs(b["oneway_pct"] - 44.1) <= 0.01
    assert b["nodes_study"] == 2617
    assert b["usable"] == 2429
    # 15 hard traps / 2429 usable = 0.6175% -> 0.618
    assert b["hard_trap_pct"] == 0.618


@needs_all_cities
def test_ranges_and_ordering(table):
    pct_cols = ["oneway_pct", "hard_trap_pct", "hard_to_leave_pct_1_5", "hard_to_leave_pct_p95"]
    for col in pct_cols:
        assert table[col].between(0, 100).all(), col
    # inf is above any cutoff, so every hard trap is also hard to leave
    assert (table["hard_to_leave_pct_p95"] >= table["hard_trap_pct"]).all()
    assert (table["hard_to_leave_pct_1_5"] >= table["hard_trap_pct"]).all()
    # the pooled cutoff (about 1.195) is below 1.5, so its share can only be larger
    assert table["cutoff_p95"].iloc[0] < FIXED_CUTOFF
    assert (table["hard_to_leave_pct_p95"] >= table["hard_to_leave_pct_1_5"]).all()
    # medians are of finite eps only, and eps >= 1 by construction
    assert (table["median_eps"] >= 1).all() and np.isfinite(table["median_eps"]).all()


@pytest.mark.skipif(
    not (ESCAPE / "boston.parquet").exists() or not (ROOT / "data" / "parquet").exists(),
    reason="Boston data not available",
)
def test_oneway_share_boston():
    study = set(pd.read_parquet(ESCAPE / "boston.parquet")["osmid"])
    assert len(study) == 2617
    assert oneway_share("boston", study) == (5546, 2446)
