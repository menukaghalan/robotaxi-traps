"""Detection metrics for H2: how well does a score rank trap-like intersections?

A "score" is any number per intersection where higher means "more suspicious"
(e.g. PageRank amplification, or minus the out-degree). A label is True for
trap-like intersections. Every metric here handles ties fairly, which matters
because degree baselines are heavily tied (thousands of nodes with degree 4).

    roc_auc             probability a random positive outranks a random negative
                        (ties count one half; 0.5 = chance, 1 = perfect)
    average_precision   area under the precision-recall curve, step-wise; chance
                        level = the share of positives (the prevalence)
    top_k               expected hits when we flag the k highest scores, with
                        ties at the cut-off broken at random (in expectation)
    roc_points          ROC curve, one point per distinct score, for figures
    bootstrap_mean_ci   percentile CI of a mean by resampling whole cities
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata


def _check(y, score) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=bool)
    s = np.asarray(score, dtype=float)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("labels and scores must be 1-D arrays of equal length")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    return y, s


def roc_auc(y, score) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (mid-ranks for ties).

    NaN when there are no positives or no negatives.
    """
    y, s = _check(y, score)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)  # average ranks: a tie between a positive and a negative counts 1/2
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _tie_groups(y: np.ndarray, s: np.ndarray):
    """Positives and totals per distinct score, from the highest score down."""
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    pos = np.add.reduceat(y_sorted.astype(float), starts)
    tot = np.diff(np.r_[starts, len(s)]).astype(float)
    return pos, tot


def average_precision(y, score) -> float:
    """AP = sum over thresholds of (recall gain) x (precision at that threshold).

    All nodes tied at a score enter together, so ties cannot be ordered in our
    favour. Same definition as scikit-learn's average_precision_score.
    """
    y, s = _check(y, score)
    n1 = int(y.sum())
    if n1 == 0:
        return float("nan")
    pos, tot = _tie_groups(y, s)
    tp, flagged = np.cumsum(pos), np.cumsum(tot)
    return float(np.sum((pos / n1) * (tp / flagged)))


def top_k(y, score, k: int) -> dict:
    """Expected true positives if we flag the k highest-scoring nodes.

    Nodes tied with the k-th score are drawn at random to fill the remaining
    slots, so the hits from that tie group are counted in expectation.
    """
    y, s = _check(y, score)
    k = int(min(max(k, 0), len(y)))
    pos, tot = _tie_groups(y, s)
    hits, left = 0.0, float(k)
    for p, t in zip(pos, tot):
        if left <= 0:
            break
        take = min(t, left)
        hits += p * take / t
        left -= take
    n1 = int(y.sum())
    return {"k": k, "hits": hits, "precision": hits / k if k else float("nan"),
            "recall": hits / n1 if n1 else float("nan")}


def top_share(y, score, share: float) -> dict:
    """top_k with k = ceil(share x number of nodes), e.g. share = 0.01 for the top 1%."""
    n = len(np.asarray(y))
    return top_k(y, score, math.ceil(share * n))


def roc_points(y, score) -> tuple[np.ndarray, np.ndarray]:
    """(false positive rate, true positive rate), starting at (0, 0)."""
    y, s = _check(y, score)
    pos, tot = _tie_groups(y, s)
    n1, n0 = y.sum(), len(y) - y.sum()
    tpr = np.r_[0.0, np.cumsum(pos) / n1]
    fpr = np.r_[0.0, np.cumsum(tot - pos) / n0]
    return fpr, tpr


def bootstrap_mean_ci(values, n_boot: int = 2000, level: float = 0.95, seed: int = 2026):
    """Mean of per-city values with a percentile CI from resampling cities.

    Cities, not intersections, are the independent units: intersections in one
    city share a street layout, so resampling them would overstate certainty.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(v.mean()), float(lo), float(hi)
