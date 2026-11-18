"""
Correctness checks. Run with:   python -m pytest tests -q     (or: python tests/test_walker.py)

1. The alias method reproduces arbitrary distributions.
2. The fast (Numba) unnormalised weights equal the readable Python version.
3. Sampling from the precomputed edge alias tables matches the exact node2vec
   transition probabilities alpha(t,x) * w(v,x) / Z.
4. Walks only ever move along real edges.
"""
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.alias import build_alias_table_numpy  # noqa: E402
from src.graph import Graph  # noqa: E402
from src.walker import Node2VecWalker, _draw_many, unnormalized_weights  # noqa: E402


def toy_graph():
    """Figure 2 of the paper: the walk just went t -> v.
    x1 is a neighbour of both t and v (distance 1), x2, x3 are only next to v (distance 2)."""
    G = nx.Graph()
    G.add_edges_from([("t", "v"), ("t", "x1"), ("v", "x1"), ("v", "x2"), ("v", "x3"), ("x2", "x4")])
    return Graph.from_networkx(G, weighted=False)


def test_alias_matches_distribution():
    rng = np.random.default_rng(0)
    for K in [1, 2, 5, 50]:
        p = rng.random(K)
        p /= p.sum()
        prob, alias = build_alias_table_numpy(p)
        samples = _draw_many(prob, alias, 0, K, 200_000)
        freq = np.bincount(samples, minlength=K) / len(samples)
        assert np.abs(freq - p).max() < 0.01, (K, freq, p)


def test_fast_weights_equal_reference():
    G = Graph.from_networkx(nx.karate_club_graph(), weighted=True)
    walker = Node2VecWalker(G, p=0.5, q=3.0)
    out = np.empty(G.degrees.max())
    for t in range(G.num_nodes):
        for v in G.neighbors(t):
            _, ref = walker.get_unnormalized_weights(t, v)
            unnormalized_weights(G.indptr, G.indices, G.weights, t, v, walker.p, walker.q, out)
            assert np.allclose(out[:len(ref)], ref)


def test_edge_tables_match_exact_probabilities():
    G = toy_graph()
    t, v = G.node_names.index("t"), G.node_names.index("v")
    for p, q in [(1, 1), (0.25, 4), (4, 0.25), (2, 0.5)]:
        walker = Node2VecWalker(G, p=p, q=q)
        walker.second_order = True          # force 2nd-order tables even for p = q = 1
        walker.preprocess()
        nbrs, exact = walker.transition_probs(t, v)
        samples = walker.sample_next_from_tables(t, v, 200_000)
        freq = np.array([(samples == x).mean() for x in nbrs])
        assert np.abs(freq - exact).max() < 0.01, (p, q, freq, exact)


def test_walks_follow_edges():
    G = Graph.from_networkx(nx.karate_club_graph(), weighted=False)
    walks = Node2VecWalker(G, p=0.5, q=2).simulate_walks(num_walks=5, walk_length=30)
    assert walks.shape == (5 * G.num_nodes, 30)
    A = G.adj.toarray()
    for w in walks:
        assert all(A[a, b] > 0 for a, b in zip(w[:-1], w[1:]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
