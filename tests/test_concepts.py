"""Structural concepts on real graphs (analysis.concepts) against brute-force enumeration."""

import numpy as np

from amlinterp.analysis.concepts import PairGraph, edge_concepts, node_concepts


def _graph(n=40, m=220, seed=0):
    rng = np.random.default_rng(seed)
    src, dst = rng.integers(0, n, m), rng.integers(0, n, m)
    src[:5] = dst[:5]                       # a few self-loops
    src = np.concatenate([src, src[10:30]])  # and parallel edges
    dst = np.concatenate([dst, dst[10:30]])
    return src, dst, n


def _brute(src, dst, n):
    adj = np.zeros((n, n), dtype=bool)
    adj[src, dst] = True
    np.fill_diagonal(adj, False)
    a2 = adj.astype(int) @ adj.astype(int)
    edge_c3 = lambda x, y: x != y and bool(a2[y, x])          # some w: y -> w -> x
    return adj, edge_c3


def test_closes_3cycle_matches_brute_force_with_small_budget():
    src, dst, n = _graph()
    pg = PairGraph(src, dst, n)
    adj, edge_c3 = _brute(src, dst, n)
    x, y = np.repeat(np.arange(n), n), np.tile(np.arange(n), n)
    got = pg.closes_3cycle(x, y, budget=7)
    assert np.array_equal(got, np.array([edge_c3(a, b) for a, b in zip(x, y)]))
    assert np.array_equal(pg.has(x, y), adj[x, y])


def test_node_and_edge_concepts_match_brute_force():
    src, dst, n = _graph(seed=1)
    adj, edge_c3 = _brute(src, dst, n)
    nodes = np.array([0, 3, 7, 11, 20, 39])
    c, d, _ = node_concepts(src, dst, n, nodes)
    deg_in, deg_out = np.bincount(dst, minlength=n), np.bincount(src, minlength=n)
    multi = np.zeros((n, n), dtype=bool)
    multi[src, dst] = True                                   # fan counts include self as a counterparty
    for i, v in enumerate(nodes):
        on_c3 = any(adj[v, u] and edge_c3(v, u) for u in range(n))
        want = [deg_in[v] > 3, deg_out[v] > 3, multi[:, v].sum() > 3, multi[v].sum() > 3,
                bool((adj[v] & adj[:, v]).any()), on_c3]
        assert c[i].tolist() == want
    assert np.allclose(d[:, 0], np.log1p(deg_in[nodes]))

    edges = np.arange(len(src))
    c, d, _ = edge_concepts(src, dst, n, edges)
    for e in edges:
        u, v = src[e], dst[e]
        want = [deg_out[u] > 3, multi[u].sum() > 3, deg_in[v] > 3, multi[:, v].sum() > 3,
                bool(u != v and adj[v, u]), edge_c3(u, v)]
        assert c[e].tolist() == want
    assert d.shape == (len(src), 8)
