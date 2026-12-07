"""Our own PageRank with teleportation (MMDS Chapter 5).

NetworkX PageRank is used ONLY inside tests/ to check these answers.

Notation
--------
n        number of nodes, labelled 0..n-1
M        column-stochastic transition matrix: M[j, i] = w(i->j) / out_w(i)
d        damping factor (MMDS calls it beta). 1 - d is the teleport probability.
t        teleport distribution (uniform 1/n unless given)
a        dangling indicator: a[i] = 1 if node i has no out-edges

Update rule (dangling="teleport", the default):

    r_next = d * (M @ r + (a . r) * t) + (1 - d) * t

A dead end (dangling node) has nowhere to send its rank, so in "teleport" mode
its rank is spread by the teleport distribution, exactly like a random jump.
This is the standard textbook fix, and it matches NetworkX.

Other dangling modes:
    "leak"  dead-end rank disappears (MMDS's dead-end problem: total rank < 1)
    "self"  dead ends get a self-loop, which turns each one into a tiny spider trap.
            Real-city runs use this (src/city_pagerank.py): a car at a dead end
            stays there, it does not jump elsewhere in the city.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

DANGLING_MODES = ("teleport", "leak", "self")


@dataclass
class PageRankResult:
    ranks: np.ndarray            # rank per node, index = node id
    iterations: int              # power iterations performed
    converged: bool              # True if the L1 change fell below tol
    residuals: list[float] = field(default_factory=list)  # L1 change per iteration


def _check_edges(n: int, src, dst, weight):
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("src and dst must be 1-D arrays of equal length")
    if n <= 0:
        raise ValueError("n must be positive")
    if len(src) and (src.min() < 0 or dst.min() < 0 or src.max() >= n or dst.max() >= n):
        raise ValueError("edge endpoints must be in 0..n-1")
    w = np.ones(len(src)) if weight is None else np.asarray(weight, dtype=float)
    if w.shape != src.shape:
        raise ValueError("weight must have one value per edge")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    return src, dst, w


def _teleport_vector(n: int, teleport) -> np.ndarray:
    if teleport is None:
        return np.full(n, 1.0 / n)
    t = np.asarray(teleport, dtype=float)
    if t.shape != (n,) or np.any(t < 0) or t.sum() <= 0:
        raise ValueError("teleport must be a non-negative vector of length n with positive sum")
    return t / t.sum()


def transition_matrix(n: int, src, dst, weight=None, dangling: str = "teleport"):
    """Build the column-stochastic matrix M (sparse CSR) and the dangling mask.

    Parallel edges (common in OSMnx MultiDiGraphs) are summed, so a pair of
    nodes joined by two edges gets twice the probability of a single edge.
    """
    if dangling not in DANGLING_MODES:
        raise ValueError(f"dangling must be one of {DANGLING_MODES}")
    src, dst, w = _check_edges(n, src, dst, weight)

    out_w = np.bincount(src, weights=w, minlength=n)
    is_dangling = out_w == 0
    if dangling == "self" and is_dangling.any():
        loops = np.flatnonzero(is_dangling)
        src = np.concatenate([src, loops])
        dst = np.concatenate([dst, loops])
        w = np.concatenate([w, np.ones(len(loops))])
        out_w = np.bincount(src, weights=w, minlength=n)
        is_dangling = out_w == 0

    vals = w / out_w[src]
    M = sp.csr_matrix((vals, (dst, src)), shape=(n, n))  # duplicates are summed
    return M, is_dangling


def pagerank(
    n: int,
    src,
    dst,
    d: float = 0.85,
    weight=None,
    teleport=None,
    dangling: str = "teleport",
    tol: float = 1e-10,
    max_iter: int = 100_000,
    r0=None,
) -> PageRankResult:
    """Power-iteration PageRank on a directed graph given as an edge list.

    d = 1 means no teleportation (pure random walk, MMDS's taxation-free case).
    Convergence: stop when ||r_next - r||_1 < tol. The error shrinks by at least
    a factor d per iteration, so the worst case at tol = 1e-10 is about 140
    iterations for d = 0.85 but about 2,300 for d = 0.99. Large road graphs are
    near that worst case; tiny graphs often converge faster.
    """
    if not 0.0 <= d <= 1.0:
        raise ValueError("d must be in [0, 1]")
    M, is_dangling = transition_matrix(n, src, dst, weight, dangling)
    t = _teleport_vector(n, teleport)
    r = t.copy() if r0 is None else np.asarray(r0, dtype=float).copy()

    residuals: list[float] = []
    for it in range(1, max_iter + 1):
        r_next = d * (M @ r) + (1.0 - d) * t
        if dangling == "teleport":
            r_next += d * r[is_dangling].sum() * t
        # "leak": dangling rank is simply not passed on
        # "self": there are no dangling nodes left
        res = float(np.abs(r_next - r).sum())
        residuals.append(res)
        r = r_next
        if res < tol:
            return PageRankResult(r, it, True, residuals)
    return PageRankResult(r, max_iter, False, residuals)


def pagerank_exact(n: int, src, dst, d: float = 0.85, weight=None, teleport=None,
                   dangling: str = "teleport") -> np.ndarray:
    """Solve the PageRank equations directly with a dense linear solve.

    Only for small graphs (tests and the 12-node example). Requires d < 1.
        teleport/self:  (I - d M - d t a^T) r = (1 - d) t
        leak:           (I - d M) r = (1 - d) t
    """
    if not 0.0 <= d < 1.0:
        raise ValueError("exact solve needs 0 <= d < 1")
    M, is_dangling = transition_matrix(n, src, dst, weight, dangling)
    t = _teleport_vector(n, teleport)
    A = np.eye(n) - d * M.toarray()
    if dangling == "teleport":
        A -= d * np.outer(t, is_dangling.astype(float))
    return np.linalg.solve(A, (1.0 - d) * t)


def pagerank_sparse_solve(n: int, src, dst, d: float = 0.85, weight=None, teleport=None,
                          dangling: str = "teleport") -> np.ndarray:
    """Solve the same PageRank equations as pagerank_exact, but with a sparse
    direct solver, so it also works on real cities (thousands of nodes).

    Used only to check that power iteration converged to the right answer.
    The dead-end term in "teleport" mode is a rank-one update, d * t a^T,
    handled with the Sherman-Morrison formula so the matrix stays sparse:
        B = I - d M,   (B - d t a^T)^-1 b = x + d y (a . x) / (1 - d (a . y))
    where x = B^-1 b and y = B^-1 t.
    """
    from scipy.sparse.linalg import spsolve

    if not 0.0 <= d < 1.0:
        raise ValueError("exact solve needs 0 <= d < 1")
    M, is_dangling = transition_matrix(n, src, dst, weight, dangling)
    t = _teleport_vector(n, teleport)
    B = (sp.identity(n, format="csc") - d * M.tocsc()).tocsc()
    x = spsolve(B, (1.0 - d) * t)
    if dangling == "teleport" and is_dangling.any():
        y = spsolve(B, t)
        a = is_dangling.astype(float)
        x = x + d * y * (a @ x) / (1.0 - d * (a @ y))
    return np.asarray(x, dtype=float)


def amplification(r_high_d: np.ndarray, r_low_d: np.ndarray) -> np.ndarray:
    """PageRank amplification A(v) = PR(v; d=0.99) / PR(v; d=0.85).

    A(v) > 1 means v gains rank as teleportation weakens, which is the
    signature of a node inside (or feeding) a spider trap.
    """
    return np.asarray(r_high_d, dtype=float) / np.asarray(r_low_d, dtype=float)


def trap_mass(ranks: np.ndarray, nodes) -> float:
    """Total rank held by a set of nodes (e.g. a spider trap)."""
    return float(np.asarray(ranks)[np.asarray(nodes, dtype=np.int64)].sum())
