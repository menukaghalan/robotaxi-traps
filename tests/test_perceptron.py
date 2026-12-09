import numpy as np
import pytest
from sklearn.linear_model import Perceptron as SkPerceptron

from perceptron import Perceptron


def _blobs(n=200, seed=0):
    """Two well-separated clouds: class 1 around (+2, +2), class 0 around (-2, -2)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 0.5, (n, 2)) + np.where(y[:, None] == 1, 2.0, -2.0)
    return X, y


def test_learns_separable_data():
    X, y = _blobs()
    p = Perceptron(seed=0)
    for _ in range(5):
        p.partial_fit(X, y)
    assert (p.predict(X) == y).all()


def test_first_mistake_update_by_hand():
    # zero weights: score 0 counts as a mistake (y * score <= 0), so the first example updates
    p = Perceptron(shuffle=False)
    p.partial_fit(np.array([[1.0, 2.0]]), np.array([1]))
    np.testing.assert_allclose(p.coef_, [1.0, 2.0])   # w += lr * (+1) * x
    assert p.intercept_ == 1.0
    p.partial_fit(np.array([[3.0, 0.0]]), np.array([0]))  # score 1*3 + 1 = 4 > 0 but y = -1: mistake
    np.testing.assert_allclose(p.coef_, [-2.0, 2.0])
    assert p.intercept_ == 0.0


def test_no_update_when_correct():
    p = Perceptron(shuffle=False)
    p.partial_fit(np.array([[1.0, 0.0]]), np.array([1]))
    w, b = p.coef_.copy(), p.intercept_
    p.partial_fit(np.array([[5.0, 0.0]]), np.array([1]))  # score 6 > 0, correct
    np.testing.assert_array_equal(p.coef_, w)
    assert p.intercept_ == b


def test_class_weight_scales_the_update():
    p = Perceptron(shuffle=False, class_weight={0: 1.0, 1: 3.0})
    p.partial_fit(np.array([[1.0, 2.0]]), np.array([1]))
    np.testing.assert_allclose(p.coef_, [3.0, 6.0])
    assert p.intercept_ == 3.0


@pytest.mark.parametrize("class_weight", [None, {0: 0.6, 1: 4.0}])
def test_matches_scikit_learn_perceptron(class_weight):
    # same examples, same order, streamed in 4 chunks over 3 passes: identical weights
    X, y = _blobs(400, seed=1)
    X = X + np.random.default_rng(2).normal(0, 2.0, X.shape)  # overlapping clouds: many mistakes
    ours = Perceptron(shuffle=False, class_weight=class_weight)
    ref = SkPerceptron(shuffle=False, class_weight=class_weight)
    for _ in range(3):
        for chunk in np.array_split(np.arange(len(y)), 4):
            ours.partial_fit(X[chunk], y[chunk])
            ref.partial_fit(X[chunk], y[chunk], classes=[0, 1])
    np.testing.assert_allclose(ours.coef_, ref.coef_.ravel(), rtol=1e-12, atol=1e-12)
    assert ours.intercept_ == pytest.approx(ref.intercept_[0], abs=1e-12)
    np.testing.assert_allclose(ours.decision_function(X), ref.decision_function(X), atol=1e-9)


def test_shuffle_is_seeded():
    X, y = _blobs(100)
    X = X + np.random.default_rng(3).normal(0, 2.0, X.shape)
    a, b = Perceptron(seed=7), Perceptron(seed=7)
    a.partial_fit(X, y)
    b.partial_fit(X, y)
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_rejects_bad_labels_and_unfitted_use():
    p = Perceptron()
    with pytest.raises(RuntimeError):
        p.decision_function(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        p.partial_fit(np.zeros((2, 2)), np.array([0, 2]))


# ---------------------------------------------------------------- averaged perceptron

def _noisy(n=300, seed=4):
    X, y = _blobs(n, seed)
    return X + np.random.default_rng(seed + 1).normal(0, 2.0, X.shape), y


def test_average_is_mean_of_weights_after_every_example():
    X, y = _noisy()
    cw = {0: 0.6, 1: 4.0}
    p = Perceptron(shuffle=False, class_weight=cw, average=True)
    for chunk in np.array_split(np.arange(len(y)), 3):      # averaging carries over between chunks
        p.partial_fit(X[chunk], y[chunk])
    # reference: plain perceptron, recording (w, b) after every example
    w, b, ws, bs = np.zeros(2), 0.0, [], []
    for xi, yi in zip(X, y):
        t = 1.0 if yi == 1 else -1.0
        if t * (xi @ w + b) <= 0:
            w = w + cw[yi] * t * xi
            b = b + cw[yi] * t
        ws.append(w.copy())
        bs.append(b)
    np.testing.assert_allclose(p.coef_, np.mean(ws, axis=0), rtol=1e-10)
    assert p.intercept_ == pytest.approx(np.mean(bs), rel=1e-10)


def test_average_matches_scikit_learn_averaged_perceptron_in_one_call():
    # One partial_fit call only: across several calls scikit-learn 1.7's averaged SGD
    # restarts its running intercept at 0 on every call (binary case), so it no longer
    # equals the textbook average that test_average_is_mean_of_weights... checks.
    from sklearn.linear_model import SGDClassifier
    X, y = _noisy()
    cw = {0: 0.6, 1: 4.0}
    ours = Perceptron(shuffle=False, class_weight=cw, average=True).partial_fit(X, y)
    ref = SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1.0, penalty=None,
                        shuffle=False, class_weight=cw, average=True).partial_fit(X, y, classes=[0, 1])
    np.testing.assert_allclose(ours.coef_, ref.coef_.ravel(), rtol=1e-9)
    assert ours.intercept_ == pytest.approx(ref.intercept_[0], rel=1e-9)


def test_average_steadier_than_final_weights():
    # on overlapping classes the last weights jump around; the average barely moves
    X, y = _noisy(2000, seed=8)
    models = {"plain": Perceptron(seed=1), "avg": Perceptron(seed=1, average=True)}
    jumps = {k: [] for k in models}
    for i, chunk in enumerate(np.array_split(np.arange(len(y)), 20)):
        for k, m in models.items():
            before = None if m.coef_ is None else m.coef_.copy()
            m.partial_fit(X[chunk], y[chunk])
            if i >= 5:  # skip the warm-up chunks
                jumps[k].append(np.linalg.norm(m.coef_ - before) / np.linalg.norm(m.coef_))
    assert np.mean(jumps["avg"]) < 0.5 * np.mean(jumps["plain"])
