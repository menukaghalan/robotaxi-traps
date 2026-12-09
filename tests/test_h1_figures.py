import pandas as pd
import pytest

from h1_figures import correlations, thirds


def _toy(n=9):
    # one-way share 10, 20, ..., 90; measure rises with it, check falls
    return pd.DataFrame({
        "city": [f"c{i}" for i in range(n)],
        "oneway_pct": [10.0 * (i + 1) for i in range(n)],
        "hard_to_leave_pct_p95": [float(i) for i in range(n)],
        "hard_to_leave_pct_1_5": [float(n - i) for i in range(n)],
    })


def test_thirds_equal_counts_and_medians():
    t = thirds(_toy())
    assert list(t["oneway_third"]) == ["low", "medium", "high"]
    assert list(t["n_cities"]) == [3, 3, 3]
    # low third = cities 0, 1, 2 -> one-way 10..30, median measure 1, median check 8
    low = t.iloc[0]
    assert (low.oneway_min, low.oneway_max) == (10.0, 30.0)
    assert low.median_pct_p95 == 1.0 and low.median_pct_1_5 == 8.0
    assert t.iloc[2].median_pct_p95 == 7.0


def test_thirds_cover_every_city_once():
    t = thirds(_toy(50))
    assert t["n_cities"].sum() == 50
    assert (t["oneway_max"].to_numpy()[:-1] < t["oneway_min"].to_numpy()[1:]).all()  # no overlap


def test_correlations_signs():
    c = correlations(_toy()).set_index("role")
    assert c.loc["main", "spearman_rho"] == pytest.approx(1.0)
    assert c.loc["check", "spearman_rho"] == pytest.approx(-1.0)
    assert (c["n_cities"] == 9).all()
