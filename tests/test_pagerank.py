"""Tests for our PageRank. NetworkX is used here ONLY as a reference answer."""
import networkx as nx
import numpy as np
import pytest

import toy_graph as toy
from pagerank import (amplification, pagerank, pagerank_exact, pagerank_sparse_solve, trap_mass,
                      transition_matrix)


def nx_pagerank(n, src, dst, d):
    G = nx.MultiDiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(src.tolist(), dst.tolist()))
    pr = nx.pagerank(G, alpha=d, tol=1e-14, max_iter=100_000)
    return np.array([pr[i] for i in range(n)])


def random_graph(seed, n=60, m=200, n_dangling=5):
    """Random directed multigraph with parallel edges, self-loops and dead ends."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    dead = rng.choice(n, n_dangling, replace=False)
    keep = ~np.isin(src, dead)
    return n, src[keep], dst[keep]


SRC, DST = toy.edges()


# ---------- the matrix ----------

def test_transition_matrix_is_column_stochastic_except_dangling():
    M, dangling = transition_matrix(toy.N, SRC, DST)
    col_sums = np.asarray(M.sum(axis=0)).ravel()
    assert dangling.tolist() == [i in toy.DEAD_END for i in range(toy.N)]
    np.testing.assert_allclose(col_sums[~dangling], 1.0)
    np.testing.assert_allclose(col_sums[dangling], 0.0)


def test_parallel_edges_are_summed():
    # 0 -> 1 twice, 0 -> 2 once: walker goes to 1 with prob 2/3
    M, _ = transition_matrix(3, [0, 0, 0], [1, 1, 2])
    assert M[1, 0] == pytest.approx(2 / 3)
    assert M[2, 0] == pytest.approx(1 / 3)


# ---------- correctness against two independent answers ----------

@pytest.mark.parametrize("d", [0.5, 0.85, 0.95, 0.99])
def test_toy_matches_exact_solve(d):
    r = pagerank(toy.N, SRC, DST, d=d, tol=1e-14)
    assert r.converged
    np.testing.assert_allclose(r.ranks, pagerank_exact(toy.N, SRC, DST, d=d), atol=1e-12)


@pytest.mark.parametrize("d", [0.5, 0.85, 0.99])
def test_toy_matches_networkx(d):
    r = pagerank(toy.N, SRC, DST, d=d, tol=1e-14)
    np.testing.assert_allclose(r.ranks, nx_pagerank(toy.N, SRC, DST, d), atol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_random_multigraphs_match_networkx(seed):
    n, src, dst = random_graph(seed)
    r = pagerank(n, src, dst, d=0.85, tol=1e-14)
    np.testing.assert_allclose(r.ranks, nx_pagerank(n, src, dst, 0.85), atol=1e-10)


@pytest.mark.parametrize("mode", ["teleport", "leak", "self"])
def test_every_dangling_mode_matches_exact_solve(mode):
    r = pagerank(toy.N, SRC, DST, d=0.85, dangling=mode, tol=1e-14)
    np.testing.assert_allclose(r.ranks, pagerank_exact(toy.N, SRC, DST, 0.85, dangling=mode), atol=1e-12)


@pytest.mark.parametrize("mode", ["teleport", "leak", "self"])
@pytest.mark.parametrize("seed", range(3))
def test_sparse_solve_matches_dense_solve(mode, seed):
    # the sparse solver checks power iteration on real cities, so check it first
    n, src, dst = random_graph(seed)
    for d in (0.5, 0.85, 0.99):
        np.testing.assert_allclose(pagerank_sparse_solve(n, src, dst, d, dangling=mode),
                                   pagerank_exact(n, src, dst, d, dangling=mode), atol=1e-12)


def test_personalised_teleport_matches_networkx():
    t = np.arange(1, toy.N + 1, dtype=float)
    r = pagerank(toy.N, SRC, DST, d=0.85, teleport=t, tol=1e-14)
    G = nx.DiGraph(list(zip(SRC.tolist(), DST.tolist())))
    ref = nx.pagerank(G, alpha=0.85, personalization={i: t[i] for i in range(toy.N)},
                      tol=1e-14, max_iter=100_000)
    np.testing.assert_allclose(r.ranks, [ref[i] for i in range(toy.N)], atol=1e-10)


# ---------- the Chapter 5 behaviours we want to show ----------

def test_ranks_sum_to_one_with_teleport_dangling():
    for d in (0.5, 0.85, 0.99, 1.0):
        assert pagerank(toy.N, SRC, DST, d=d).ranks.sum() == pytest.approx(1.0)


def test_leak_mode_loses_rank_through_dead_end():
    # MMDS dead-end problem: rank that enters a dead end disappears
    assert pagerank(toy.N, SRC, DST, d=0.85, dangling="leak").ranks.sum() < 1.0


def test_without_teleport_spider_trap_absorbs_everything():
    r = pagerank(toy.N, SRC, DST, d=1.0, tol=1e-12)
    assert r.converged
    assert trap_mass(r.ranks, toy.TRAP) == pytest.approx(1.0, abs=1e-9)


def test_trap_mass_grows_as_teleport_weakens():
    ds = [0.5, 0.7, 0.85, 0.95, 0.99]
    masses = [trap_mass(pagerank(toy.N, SRC, DST, d=d).ranks, toy.TRAP) for d in ds]
    assert all(a < b for a, b in zip(masses, masses[1:]))
    assert masses[2] > len(toy.TRAP) / toy.N  # more than its "fair share" even at d=0.85


def test_amplification_flags_only_trap_nodes():
    a = amplification(pagerank(toy.N, SRC, DST, d=0.99).ranks,
                      pagerank(toy.N, SRC, DST, d=0.85).ranks)
    assert np.all(a[toy.TRAP] > 1.0)
    assert np.all(a[toy.CORE + toy.DEAD_END] < 1.0)
    assert a[toy.TRAP].min() > a[toy.CORE].max()


def test_self_loop_mode_turns_dead_end_into_a_trap():
    a = amplification(pagerank(toy.N, SRC, DST, d=0.99, dangling="self").ranks,
                      pagerank(toy.N, SRC, DST, d=0.85, dangling="self").ranks)
    assert a[toy.DEAD_END[0]] > 1.0


def test_undirected_graph_without_teleport_gives_degree_share():
    # On a connected, non-bipartite two-way graph the random walk settles at
    # deg(v) / 2m: why PageRank tends to track degree on two-way street grids.
    und = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (4, 5)]
    src = np.array([u for u, v in und] + [v for u, v in und])
    dst = np.array([v for u, v in und] + [u for u, v in und])
    r = pagerank(6, src, dst, d=1.0, tol=1e-14)
    deg = np.bincount(src, minlength=6)
    np.testing.assert_allclose(r.ranks, deg / deg.sum(), atol=1e-10)


def test_convergence_slows_as_d_approaches_one():
    it85 = pagerank(toy.N, SRC, DST, d=0.85).iterations
    it99 = pagerank(toy.N, SRC, DST, d=0.99).iterations
    assert it99 > 2 * it85


def test_residuals_decrease_to_tolerance():
    r = pagerank(toy.N, SRC, DST, d=0.85, tol=1e-10)
    assert r.residuals[-1] < 1e-10
    assert r.residuals[-1] < r.residuals[0]


def test_max_iter_reports_not_converged():
    r = pagerank(toy.N, SRC, DST, d=0.99, max_iter=5)
    assert not r.converged and r.iterations == 5


# ---------- input checks ----------

@pytest.mark.parametrize("kwargs", [dict(d=1.5), dict(d=-0.1), dict(dangling="bogus"),
                                    dict(weight=[-1.0] * len(SRC)), dict(teleport=[0.0] * toy.N)])
def test_bad_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        pagerank(toy.N, SRC, DST, **kwargs)


def test_out_of_range_edges_raise():
    with pytest.raises(ValueError):
        pagerank(3, [0, 1], [1, 3])
