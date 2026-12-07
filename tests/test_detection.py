"""Tests for the H2 detection metrics. scikit-learn is used ONLY as a reference answer."""
import numpy as np
import pytest

from detection import average_precision, bootstrap_mean_ci, roc_auc, roc_points, top_k, top_share


# ---------- hand-checked examples ----------

def test_auc_perfect_reversed_and_chance():
    y = [0, 0, 1, 1]
    assert roc_auc(y, [1, 2, 3, 4]) == 1.0
    assert roc_auc(y, [4, 3, 2, 1]) == 0.0
    assert roc_auc(y, [5, 5, 5, 5]) == 0.5  # all tied: every pair counts one half


def test_auc_ties_count_half():
    # positives score 2 and 1, negatives score 1 and 0
    # pairs (pos, neg): (2,1) win, (2,0) win, (1,1) tie, (1,0) win -> 3.5 / 4
    assert roc_auc([1, 1, 0, 0], [2, 1, 1, 0]) == pytest.approx(3.5 / 4)


def test_auc_nan_without_both_classes():
    assert np.isnan(roc_auc([0, 0, 0], [1, 2, 3]))
    assert np.isnan(roc_auc([1, 1], [1, 2]))


def test_average_precision_by_hand():
    # ranking: pos (3), neg (2), pos (1): precision 1 at recall 1/2, 2/3 at recall 1
    assert average_precision([1, 0, 1], [3, 2, 1]) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_average_precision_ties_enter_together():
    # one positive tied with three negatives at the top: precision 1/4 at recall 1
    assert average_precision([1, 0, 0, 0], [7, 7, 7, 7]) == pytest.approx(0.25)


def test_average_precision_of_constant_score_is_prevalence():
    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.1
    assert average_precision(y, np.zeros(500)) == pytest.approx(y.mean())


def test_top_k_breaks_ties_in_expectation():
    # scores 9 (pos), then four nodes tied at 5 (one pos); flag k = 3
    # -> the 9 plus 2 of the 4 tied nodes: expected hits 1 + 2 * 1/4
    out = top_k([1, 1, 0, 0, 0], [9, 5, 5, 5, 5], 3)
    assert out["hits"] == pytest.approx(1.5)
    assert out["precision"] == pytest.approx(0.5)
    assert out["recall"] == pytest.approx(0.75)


def test_top_share_rounds_up():
    out = top_share(np.r_[np.ones(1), np.zeros(199)], np.arange(200)[::-1], 0.01)
    assert out["k"] == 2 and out["hits"] == 1.0


def test_roc_points_end_at_one_one():
    fpr, tpr = roc_points([0, 1, 0, 1], [1, 2, 2, 3])
    assert (fpr[0], tpr[0]) == (0.0, 0.0)
    assert (fpr[-1], tpr[-1]) == (1.0, 1.0)
    # area under the step curve equals roc_auc (trapezoid handles the tie segment)
    assert np.trapezoid(tpr, fpr) == pytest.approx(roc_auc([0, 1, 0, 1], [1, 2, 2, 3]))


def test_nan_scores_rejected():
    with pytest.raises(ValueError, match="NaN"):
        roc_auc([0, 1], [0.1, np.nan])


def test_bootstrap_ci_contains_mean_and_ignores_nan():
    mean, lo, hi = bootstrap_mean_ci([0.6, 0.7, 0.8, np.nan, 0.9], n_boot=500)
    assert mean == pytest.approx(0.75)
    assert lo <= mean <= hi
    assert bootstrap_mean_ci([1.0, 1.0, 1.0])[1:] == (1.0, 1.0)


# ---------- against scikit-learn on random, heavily tied data ----------

@pytest.mark.parametrize("seed", range(5))
def test_matches_sklearn(seed):
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    y = rng.random(400) < 0.15
    s = rng.integers(0, 6, 400).astype(float) + y * rng.integers(0, 2, 400)  # many ties
    assert roc_auc(y, s) == pytest.approx(metrics.roc_auc_score(y, s))
    assert average_precision(y, s) == pytest.approx(metrics.average_precision_score(y, s))
