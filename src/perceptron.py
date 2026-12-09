"""Our own perceptron (Rosenblatt), trained online: one example at a time.

Written from scratch with numpy only, so the course's "implement it yourself"
rule is met; train.py runs it beside scikit-learn's SGD models.

Labels are 0 / 1 and are used internally as t = -1 / +1. For each example x
(in a shuffled order when shuffle=True):

    score = w . x + b
    if t * score <= 0:            # wrong side, or exactly on the line
        w += lr * c[t] * t * x
        b += lr * c[t] * t

c is the class weight. partial_fit makes one pass over the rows it is given
and keeps its state between calls, so a stream can be fed in chunks (one city
at a time).

average=True gives the AVERAGED perceptron (Freund & Schapire, 1999): the
weights used for scoring are the mean of (w, b) after every example seen so
far, across all chunks. On data that no line separates, the plain perceptron's
last weights keep jumping, so they depend on whichever examples came last; the
average settles down. In our stream every chunk is one whole city, which makes
the jumping worse, so train.py uses average=True.

tests/test_perceptron.py checks both versions against scikit-learn:
average=False equals Perceptron(shuffle=False), and average=True equals
SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1,
penalty=None, average=True, shuffle=False).
"""
from __future__ import annotations

import numpy as np


class Perceptron:
    def __init__(self, lr: float = 1.0, class_weight: dict | None = None,
                 shuffle: bool = True, seed: int = 0, average: bool = False):
        self.lr = lr
        self.class_weight = class_weight
        self.shuffle = shuffle
        self.average = average
        self.rng = np.random.default_rng(seed)
        self._w: np.ndarray | None = None   # current weights
        self._b = 0.0
        self._sum_w: np.ndarray | None = None  # running sums for the average
        self._sum_b = 0.0
        self._seen = 0

    @property
    def coef_(self) -> np.ndarray | None:
        if self._w is None or not self.average:
            return self._w
        return self._sum_w / self._seen

    @property
    def intercept_(self) -> float:
        return self._sum_b / self._seen if self.average and self._seen else self._b

    def partial_fit(self, X, y, classes=None) -> "Perceptron":
        """One pass over (X, y). `classes` is accepted for scikit-learn's call style."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")
        if self._w is None:
            self._w = np.zeros(X.shape[1])
            self._sum_w = np.zeros(X.shape[1])
        cw = self.class_weight or {0: 1.0, 1: 1.0}
        t = np.where(y == 1, 1.0, -1.0)
        step = self.lr * t * np.where(y == 1, cw[1], cw[0])  # signed, weighted step per example

        w, b, sum_w, sum_b = self._w, self._b, self._sum_w, self._sum_b
        order = self.rng.permutation(len(y)) if self.shuffle else range(len(y))
        for i in order:
            if t[i] * (X[i] @ w + b) <= 0:
                w += step[i] * X[i]
                b += step[i]
            if self.average:
                sum_w += w
                sum_b += b
        self._b, self._sum_b = float(b), float(sum_b)
        self._seen += len(y)
        return self

    def decision_function(self, X) -> np.ndarray:
        if self._w is None:
            raise RuntimeError("call partial_fit first")
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) > 0).astype(int)
