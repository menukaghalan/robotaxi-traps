"""H3 training: streaming linear models, cross-validated by whole city.

    python src/train.py
        -> data/h3/scores_{1,5,10}.parquet   out-of-fold scores, one row per usable node
           outputs/tables/h3_folds.csv        which 10 cities each fold tests on
           outputs/tables/h3_fold_info.csv    per fold and label: cutoff, counts, class
                                              weights, F1 thresholds, SVM weights
    then python src/evaluate.py

    python src/train.py --final-weights   the first run, kept for the report: same,
                                          but every model keeps its LAST weights;
                                          writes data/h3/final_weights/ and
                                          outputs/tables/h3_fold_info_final_weights.csv

Rules (team plan):
- 5 folds of 10 WHOLE cities, balanced by city type, fixed seed. Every city is
  tested exactly once, by models that never saw any of its intersections.
- Label: trap-like = hard trap OR eps >= cutoff, where the cutoff is the pooled
  (100 - pct)th percentile of finite eps over the 40 TRAINING cities only, and
  is then applied unchanged to the test cities. Nodes skipped by eps (NaN, within
  200 m of an exit) are left out.
- Streaming: cities are read one file at a time, never all at once.
    pass 1      each training city once: eps (for the cutoff), label counts (for
                the class weights) and feature means / variances (for scaling)
    passes 2..  EPOCHS passes over the training cities in a fresh random city
                order; each city is one partial_fit chunk
  class_weight="balanced" fails with partial_fit, hence the explicit dict.
- Features: the 10 local features from features.py; log1p on the two street
  lengths (heavily skewed), then standardised with training-city statistics.
- Models: linear SVM = SGDClassifier(loss="hinge") (the MAIN model, chosen
  before seeing results), scikit-learn's perceptron, and our own Perceptron.
  All three AVERAGE their weights over training (averaged SGD / averaged
  perceptron). Why: every streamed chunk is one whole city, so a model's last
  weights depend on the last few cities it saw. In the first run (last
  weights) the SVM's training AUC jumped between 0.34 and 0.86 from one city
  to the next, and its held-out AUC ranged 0.30-0.85 across folds; averaged,
  its training AUC is steady at 0.86. This was diagnosed on training cities
  only. Known scikit-learn 1.7 quirk: its averaged SGD restarts the running
  intercept at 0 on every partial_fit call. It changes training AUC by
  <= 0.001 here, and AUC ignores the intercept anyway; our own perceptron
  averages the textbook way.
- Baselines: low out-degree and low total degree (the two used for H2; no
  training), and the best single local feature: in each fold, the one feature
  and direction with the highest AUC on the 40 training cities (added after
  an independent review: out-degree alone is a low bar).
- F1 needs a yes / no cut: for every detector it is the score that maximises
  F1 on the training cities, then applied unchanged to the test cities.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron as SkPerceptron
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from cities import load_cities
from detection import roc_auc
from features import FEATURES
from perceptron import Perceptron

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "features"
OUT = ROOT / "data" / "h3"
TAB = ROOT / "outputs" / "tables"

SEED = 2026
N_FOLDS = 5
EPOCHS = 5
PCTS = (1, 5, 10)
LOG_FEATURES = ("mean_edge_m", "min_out_edge_m")
MAIN_MODEL = "linear SVM"
MODELS = (MAIN_MODEL, "perceptron (scikit-learn)", "perceptron (ours)")
BASELINES = {  # higher = more suspicious, as in H2
    "low out-degree": lambda d: -d["out_nbrs"].to_numpy(dtype=float),
    "low degree": lambda d: -(d["out_nbrs"] + d["in_nbrs"]).to_numpy(dtype=float),
}
BEST_SINGLE = "best single feature"   # chosen per fold on the training cities
BASELINE_NAMES = tuple(BASELINES) + (BEST_SINGLE,)
DETECTORS = MODELS + BASELINE_NAMES
COLUMNS = ["osmid", *FEATURES, "hard_trap", "escape_ratio"]


# ---------------------------------------------------------------- pieces

def assign_folds(cities: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    """stem -> fold. Shuffle the cities within each type, line the types up one
    after another, and deal them out 0, 1, ..., n_folds - 1, 0, 1, ...: equal
    fold sizes, and every type spread as evenly as its count allows."""
    rng = np.random.default_rng(seed)
    order = []
    for _, g in cities.groupby("city_type", sort=True):
        order.extend(rng.permutation(g["stem"].to_numpy()))
    return pd.Series(np.arange(len(order)) % n_folds, index=order, name="fold")


def read_city(stem: str, feat_dir: Path = FEAT) -> pd.DataFrame:
    """One city's usable intersections (eps not skipped)."""
    d = pd.read_parquet(feat_dir / f"{stem}.parquet", columns=COLUMNS)
    return d[d["escape_ratio"].notna()].reset_index(drop=True)


def design(d: pd.DataFrame) -> np.ndarray:
    """Feature matrix in FEATURES order, street lengths on a log scale."""
    X = d[FEATURES].astype(float).to_numpy(copy=True)
    for f in LOG_FEATURES:
        j = FEATURES.index(f)
        X[:, j] = np.log1p(X[:, j])
    return X


def training_cutoff(eps_per_city, pct: float) -> float:
    """Pooled (100 - pct)th percentile of the finite eps of the training cities."""
    eps = np.concatenate([np.asarray(e, dtype=float) for e in eps_per_city])
    return float(np.quantile(eps[np.isfinite(eps)], 1 - pct / 100))


def make_label(d: pd.DataFrame, cutoff: float) -> np.ndarray:
    if d["escape_ratio"].isna().any():
        raise ValueError("skipped (NaN eps) nodes must be dropped before labelling")
    return (d["hard_trap"].astype(bool) | (d["escape_ratio"] >= cutoff)).astype(int).to_numpy()


def class_weights(n0: int, n1: int) -> dict:
    """Same numbers as class_weight="balanced": n / (2 * count of the class)."""
    n = n0 + n1
    return {0: n / (2 * n0), 1: n / (2 * n1)}


def best_f1_threshold(y, s) -> tuple[float, float]:
    """The cut t (flag s >= t) with the best F1. Nodes with equal scores are
    flagged together, so a cut can't split a tie in our favour."""
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    tp = np.cumsum(np.add.reduceat(y_sorted, starts))
    flagged = np.cumsum(np.diff(np.r_[starts, len(s)]))
    f1 = 2 * tp / (flagged + y.sum())
    k = int(np.argmax(f1))
    return float(s_sorted[starts[k]]), float(f1[k])


def make_models(cw: dict, seed: int, average: bool = True) -> dict:
    if not average:  # the first run: last weights (kept to reproduce it)
        return {
            MAIN_MODEL: SGDClassifier(loss="hinge", alpha=1e-4, class_weight=cw, random_state=seed),
            "perceptron (scikit-learn)": SkPerceptron(class_weight=cw, random_state=seed),
            "perceptron (ours)": Perceptron(class_weight=cw, seed=seed),
        }
    return {
        MAIN_MODEL: SGDClassifier(loss="hinge", alpha=1e-4, class_weight=cw, random_state=seed,
                                  average=True),
        # scikit-learn's Perceptron has no averaging; this is its documented
        # equivalent (perceptron loss, constant step 1, no penalty) plus averaging
        "perceptron (scikit-learn)": SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1.0,
                                                   penalty=None, class_weight=cw, random_state=seed,
                                                   average=True),
        "perceptron (ours)": Perceptron(class_weight=cw, seed=seed, average=True),
    }


def best_single_feature(y, X: pd.DataFrame) -> tuple[str, int, float]:
    """The feature and direction (+1: high = trap-like, -1: low = trap-like)
    with the highest AUC. AUC(-x) = 1 - AUC(x), so one AUC per feature is enough."""
    best = ("", 1, -1.0)
    for f in X.columns:
        auc = roc_auc(y, X[f].to_numpy(dtype=float))
        sign = 1 if auc >= 0.5 else -1
        auc = max(auc, 1 - auc)
        if auc > best[2]:
            best = (f, sign, auc)
    return best


def _scores(models: dict, scaler: StandardScaler, d: pd.DataFrame, best: tuple | None = None) -> dict:
    X = scaler.transform(design(d))
    out = {name: m.decision_function(X) for name, m in models.items()}
    out.update({name: f(d) for name, f in BASELINES.items()})
    if best is not None:
        out[BEST_SINGLE] = best[1] * d[best[0]].to_numpy(dtype=float)
    return out


# ---------------------------------------------------------------- one fold

def run_fold(fold: int, train: list, test: list, pct: float, feat_dir: Path = FEAT,
             epochs: int = EPOCHS, seed: int = SEED, average: bool = True) -> tuple[pd.DataFrame, dict]:
    # pass 1: counting pass over the training cities
    scaler = StandardScaler()
    eps, hard = [], []
    for stem in train:
        d = read_city(stem, feat_dir)
        scaler.partial_fit(design(d))
        eps.append(d["escape_ratio"].to_numpy())
        hard.append(d["hard_trap"].to_numpy())
    cutoff = training_cutoff(eps, pct)
    n1 = int(sum((h.astype(bool) | (e >= cutoff)).sum() for e, h in zip(eps, hard)))
    n0 = int(sum(len(e) for e in eps)) - n1
    cw = class_weights(n0, n1)

    # passes 2..: stream the training cities, one partial_fit chunk per city
    models = make_models(cw, seed + fold, average)
    rng = np.random.default_rng([seed, fold])
    for _ in range(epochs):
        for stem in rng.permutation(train):
            d = read_city(stem, feat_dir)
            X, y = scaler.transform(design(d)), make_label(d, cutoff)
            for m in models.values():
                m.partial_fit(X, y, classes=[0, 1])

    # on the training cities: pick the best single feature, then the F1 cut of every detector
    ys, ss, raw = [], {k: [] for k in DETECTORS if k != BEST_SINGLE}, []
    for stem in train:
        d = read_city(stem, feat_dir)
        ys.append(make_label(d, cutoff))
        raw.append(d[FEATURES])
        for k, s in _scores(models, scaler, d).items():
            ss[k].append(s)
    y_train = np.concatenate(ys)
    raw = pd.concat(raw, ignore_index=True)
    best = best_single_feature(y_train, raw)
    ss[BEST_SINGLE] = [best[1] * raw[best[0]].to_numpy(dtype=float)]
    thr = {k: best_f1_threshold(y_train, np.concatenate(v))[0] for k, v in ss.items()}

    # score the held-out cities
    rows = []
    for stem in test:
        d = read_city(stem, feat_dir)
        part = pd.DataFrame({"fold": fold, "stem": stem, "osmid": d["osmid"].to_numpy(),
                             "y": make_label(d, cutoff), "hard_trap": d["hard_trap"].to_numpy()})
        for k, s in _scores(models, scaler, d, best).items():
            part[f"score_{k}"] = s
            part[f"pred_{k}"] = (s >= thr[k]).astype(int)
        rows.append(part)

    svm = models[MAIN_MODEL]
    info = {"fold": fold, "pct": pct, "train_cities": len(train), "test_cities": len(test),
            "cutoff": cutoff, "train_nodes": n0 + n1, "train_positives": n1,
            "weight_0": cw[0], "weight_1": cw[1],
            "best_single_feature": best[0], "best_single_sign": best[1], "best_single_train_auc": best[2],
            **{f"threshold_{k}": v for k, v in thr.items()},
            **{f"svm_w_{f}": w for f, w in zip(FEATURES, svm.coef_.ravel())},
            "svm_b": float(svm.intercept_[0])}
    return pd.concat(rows, ignore_index=True), info


def cross_validate(folds: pd.Series, pct: float, feat_dir: Path = FEAT, epochs: int = EPOCHS,
                   seed: int = SEED, average: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-fold scores for every usable node of every city, plus per-fold info."""
    parts, infos = [], []
    for fold in sorted(folds.unique()):
        test = folds.index[folds == fold].tolist()
        train = folds.index[folds != fold].tolist()
        part, info = run_fold(int(fold), train, test, pct, feat_dir, epochs, seed, average)
        parts.append(part)
        infos.append(info)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(infos)


# ---------------------------------------------------------------- run

def city_list() -> pd.DataFrame:
    cities = load_cities()[["city", "state", "stem"]]
    types = pd.read_csv(ROOT / "configs" / "city_candidates.csv")[["city", "state", "city_type"]]
    cities = cities.merge(types, on=["city", "state"], how="left", validate="1:1")
    if cities["city_type"].isna().any():
        raise ValueError(f"no city type for: {cities.loc[cities['city_type'].isna(), 'city'].tolist()}")
    return cities


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final-weights", action="store_true", help="reproduce the first run (no averaging)")
    a = p.parse_args(argv)
    out, tag = (OUT / "final_weights", "_final_weights") if a.final_weights else (OUT, "")
    cities = city_list()
    folds = assign_folds(cities)
    TAB.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    cities.assign(fold=cities["stem"].map(folds)).sort_values(["fold", "city_type", "stem"]) \
        .to_csv(TAB / "h3_folds.csv", index=False)
    infos = []
    for pct in PCTS:
        scores, info = cross_validate(folds, pct, average=not a.final_weights)
        scores.to_parquet(out / f"scores_{pct}.parquet", index=False)
        infos.append(info)
        print(f"trap-like {pct}%: {len(scores)} held-out nodes, {int(scores['y'].sum())} positive; "
              f"cutoffs {info['cutoff'].min():.3f}-{info['cutoff'].max():.3f}")
    pd.concat(infos, ignore_index=True).to_csv(TAB / f"h3_fold_info{tag}.csv", index=False)
    print(f"wrote {out}/scores_*.parquet, {TAB / 'h3_folds.csv'}, {TAB / f'h3_fold_info{tag}.csv'}")


if __name__ == "__main__":
    main()
