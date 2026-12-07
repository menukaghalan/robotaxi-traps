"""Strongly connected components and hard-trap detection.

Hard trap (project definition): an intersection inside the 3 km study area that
cannot reach the largest strongly connected component (SCC) of the full 4 km
downloaded graph. Run this on the FULL downloaded graph, then filter to the
study area, so the buffer protects against fake traps at the map edge.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def adjacency(n: int, src, dst) -> sp.csr_matrix:
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    return sp.csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))


def strong_components(n: int, src, dst) -> tuple[np.ndarray, np.ndarray]:
    """Return (scc_label per node, size of each node's SCC)."""
    _, labels = connected_components(adjacency(n, src, dst), directed=True, connection="strong")
    sizes = np.bincount(labels)
    return labels, sizes[labels]


def can_reach(n: int, src, dst, targets) -> np.ndarray:
    """Boolean mask: True for nodes that have a directed path to any target node.

    Multi-source BFS backwards from the targets over reversed edges.
    """
    rev = adjacency(n, dst, src)  # reversed graph: an edge u->v becomes v->u
    seen = np.zeros(n, dtype=bool)
    targets = np.asarray(targets, dtype=np.int64)
    seen[targets] = True
    queue = deque(targets.tolist())
    indptr, indices = rev.indptr, rev.indices
    while queue:
        u = queue.popleft()
        for v in indices[indptr[u]:indptr[u + 1]]:
            if not seen[v]:
                seen[v] = True
                queue.append(v)
    return seen


def hard_traps(n: int, src, dst, in_study_area=None) -> dict[str, np.ndarray]:
    """Label every node.

    Returns arrays (one value per node):
        scc_label, scc_size, in_largest_scc, reaches_largest_scc, hard_trap
    hard_trap = in study area AND cannot reach the largest SCC.
    """
    labels, sizes = strong_components(n, src, dst)
    largest = np.bincount(labels).argmax()
    in_largest = labels == largest
    reaches = can_reach(n, src, dst, np.flatnonzero(in_largest))
    study = np.ones(n, dtype=bool) if in_study_area is None else np.asarray(in_study_area, dtype=bool)
    return {
        "scc_label": labels,
        "scc_size": sizes,
        "in_largest_scc": in_largest,
        "reaches_largest_scc": reaches,
        "hard_trap": study & ~reaches,
    }
