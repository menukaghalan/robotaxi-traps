from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.class_weight import compute_class_weight

from detection import roc_auc
from features import FEATURES
from train import (BEST_SINGLE, LOG_FEATURES, MODELS, assign_folds, best_f1_threshold, best_single_feature,
                   class_weights, cross_validate, design, make_label, make_models, training_cutoff)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- small pieces

def test_assign_folds_balanced_by_type():
    types = ["A"] * 13 + ["B"] * 13 + ["C"] * 12 + ["D"] * 12
    cities = pd.DataFrame({"stem": [f"s{i}" for i in range(50)], "city_type": types})
    folds = assign_folds(cities, n_folds=5, seed=1)
    assert sorted(folds.index) == sorted(cities["stem"])        # every city exactly once
    assert folds.value_counts().tolist() == [10] * 5           # 10 cities per fold
    per = pd.crosstab(folds, cities.set_index("stem")["city_type"].reindex(folds.index))
    assert per.isin([2, 3]).all().all()                        # each type spread 2-3 per fold
    assert folds.equals(assign_folds(cities, n_folds=5, seed=1))  # same seed, same folds
    assert not folds.equals(assign_folds(cities, n_folds=5, seed=2))


def test_class_weights_match_balanced():
    y = np.array([0] * 90 + [1] * 10)
    expected = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    cw = class_weights(n0=90, n1=10)
    assert cw[0] == pytest.approx(expected[0]) and cw[1] == pytest.approx(expected[1])


def test_training_cutoff_is_pooled_finite_quantile():
    a = np.array([1.0, 1.1, 1.2, np.inf, np.nan])
    b = np.array([1.3, 1.4, 2.0, np.nan])
    expected = np.quantile([1.0, 1.1, 1.2, 1.3, 1.4, 2.0], 0.95)  # inf and NaN left out
    assert training_cutoff([a, b], pct=5) == pytest.approx(expected)


def test_make_label_hard_trap_or_above_cutoff():
    d = pd.DataFrame({"hard_trap": [True, False, False, False],
                      "escape_ratio": [np.inf, 1.5, 1.2, 1.0]})
    assert make_label(d, cutoff=1.2).tolist() == [1, 1, 1, 0]   # cutoff is inclusive
    assert make_label(d, cutoff=1.6).tolist() == [1, 0, 0, 0]


def test_best_f1_threshold_by_hand():
    # flag s >= t; F1 = 2 TP / (flagged + positives), positives = 3
    # t=5: 2/4  t=4: 4/5  t=3: 4/6  t=2: 6/7 (best)  t=1: 6/8
    thr, f1 = best_f1_threshold(np.array([1, 1, 0, 1, 0]), np.array([5.0, 4, 3, 2, 1]))
    assert thr == 2.0 and f1 == pytest.approx(6 / 7)


def test_best_f1_threshold_keeps_ties_together():
    # s = 2 holds one positive and one negative: they are flagged together or not at all
    thr, f1 = best_f1_threshold(np.array([1, 0, 1]), np.array([2.0, 2.0, 1.0]))
    assert thr == 1.0 and f1 == pytest.approx(0.8)              # 2*2 / (3 + 2)


def test_design_order_and_log_lengths():
    d = pd.DataFrame({f: [1.0, 2.0] for f in FEATURES})
    d["dead_end"] = [True, False]
    d["mean_edge_m"] = [0.0, 99.0]
    X = design(d)
    assert X.shape == (2, len(FEATURES)) and X.dtype == float
    assert X[:, FEATURES.index("dead_end")].tolist() == [1.0, 0.0]
    assert X[:, FEATURES.index("mean_edge_m")].tolist() == pytest.approx([0.0, np.log1p(99.0)])
    assert set(LOG_FEATURES) <= set(FEATURES)


def test_models_use_averaged_weights_by_default():
    # final weights depend on whichever cities were streamed last (fold AUC 0.30-0.85 in
    # the first run); averaged weights don't, so every model averages
    models = make_models({0: 0.5, 1: 5.0}, seed=0)
    assert list(models) == list(MODELS)
    assert all(m.average for m in models.values())
    first_run = make_models({0: 0.5, 1: 5.0}, seed=0, average=False)
    assert not any(getattr(m, "average", False) for m in first_run.values())


def test_best_single_feature_picks_feature_and_sign():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    X = pd.DataFrame({"a": rng.normal(size=500),                     # noise
                      "b": -2.0 * y + rng.normal(0, 0.5, 500),        # strong, LOW when positive
                      "c": 0.3 * y + rng.normal(size=500)})           # weak, high when positive
    feat, sign, auc = best_single_feature(y, X)
    assert (feat, sign) == ("b", -1)
    assert auc == pytest.approx(roc_auc(y, -X["b"].to_numpy()))
    assert auc > 0.9


# ---------------------------------------------------------------- synthetic cities

def _fake_city(stem, seed, n=300):
    """Random local features; trap-likeness planted on low out_nbrs and high oneway_share."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "city": stem, "osmid": np.arange(n),
        "out_nbrs": rng.integers(0, 4, n), "in_nbrs": rng.integers(1, 4, n),
        "oneway_share": rng.uniform(0, 1, n),
        "out_reach_2hop": rng.integers(0, 12, n), "in_reach_2hop": rng.integers(0, 12, n),
        "und_reach_2hop": rng.integers(1, 12, n), "out_reach_share_2hop": rng.uniform(0, 1, n),
        "mean_edge_m": rng.uniform(20, 300, n), "min_out_edge_m": rng.uniform(0, 200, n),
    })
    d["dead_end"] = d["out_nbrs"] == 0
    eps = 1 + np.exp(-1.5 * d["out_nbrs"] + 2 * d["oneway_share"] + rng.normal(0, 0.3, n)) / 5
    d["hard_trap"] = d["dead_end"] & (rng.uniform(size=n) < 0.5)
    d["escape_ratio"] = np.where(d["hard_trap"], np.inf, eps)
    d.loc[rng.choice(n, 10, replace=False), "escape_ratio"] = np.nan   # skipped nodes
    d.loc[d["escape_ratio"].isna(), "hard_trap"] = False
    return d


@pytest.fixture
def fake_dir(tmp_path):
    for i in range(8):
        _fake_city(f"c{i}", seed=i).to_parquet(tmp_path / f"c{i}.parquet", index=False)
    return tmp_path


def _folds():
    return pd.Series([0, 0, 1, 1, 2, 2, 3, 3], index=[f"c{i}" for i in range(8)], name="fold")


def test_every_city_scored_once_out_of_fold(fake_dir):
    scores, info = cross_validate(_folds(), pct=5, feat_dir=fake_dir, epochs=2, seed=0)
    assert sorted(scores["stem"].unique()) == [f"c{i}" for i in range(8)]
    assert not scores.duplicated(["stem", "osmid"]).any()
    assert len(scores) == 8 * 290                              # NaN-eps nodes left out
    assert (scores.groupby("stem")["fold"].nunique() == 1).all()
    assert len(info) == 4
    assert f"score_{BEST_SINGLE}" in scores and info["best_single_feature"].notna().all()


def test_models_find_planted_signal(fake_dir):
    scores, _ = cross_validate(_folds(), pct=5, feat_dir=fake_dir, epochs=3, seed=0)
    y = scores["y"].to_numpy()
    for model in ("linear SVM", "perceptron (scikit-learn)", "perceptron (ours)"):
        assert roc_auc(y, scores[f"score_{model}"].to_numpy()) > 0.8, model


def test_no_leakage_from_test_cities(fake_dir):
    """Changing one held-out city must not move anything else in its fold."""
    before, info_before = cross_validate(_folds(), pct=5, feat_dir=fake_dir, epochs=2, seed=0)
    wild = _fake_city("c0", seed=99)
    wild["escape_ratio"] = wild["escape_ratio"] * 50           # would shift any cutoff it touched
    wild["mean_edge_m"] = wild["mean_edge_m"] * 1000           # would shift any scaler it touched
    wild["hard_trap"] = wild["escape_ratio"].notna()           # would shift any class weights
    wild.to_parquet(fake_dir / "c0.parquet", index=False)
    after, info_after = cross_validate(_folds(), pct=5, feat_dir=fake_dir, epochs=2, seed=0)

    # c1 shares c0's test fold, so its model, cutoff and labels never saw c0
    cols = [c for c in before.columns if c.startswith(("score_", "pred_"))] + ["y"]
    b = before[before["stem"] == "c1"].reset_index(drop=True)
    a = after[after["stem"] == "c1"].reset_index(drop=True)
    pd.testing.assert_frame_equal(b[cols], a[cols])
    f0 = info_before["fold"] == 0
    pd.testing.assert_frame_equal(info_before[f0].reset_index(drop=True), info_after[f0].reset_index(drop=True))
    # ...while folds that TRAIN on c0 do change (so the check above has teeth)
    assert not info_before[~f0]["cutoff"].equals(info_after[~f0]["cutoff"])


# ---------------------------------------------------------------- real run

H3 = ROOT / "outputs" / "tables" / "h3_city_auc.csv"


@pytest.mark.skipif(not H3.exists(), reason="run `python src/train.py` first")
def test_real_run_is_complete_and_not_leaky():
    per_city = pd.read_csv(H3)
    assert (per_city.groupby(["label", "detector"])["stem"].nunique() == 50).all()
    res = pd.read_csv(ROOT / "outputs" / "tables" / "h3_results.csv")
    assert (res["f1"] < 0.95).all()                             # F1 > 0.95 would mean leakage
    folds = pd.read_csv(ROOT / "outputs" / "tables" / "h3_folds.csv")
    assert folds.groupby("fold")["stem"].nunique().tolist() == [10] * 5
