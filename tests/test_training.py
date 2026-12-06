"""
Checks for Phase 3 (Skip-gram) and the evaluation helpers.
Run with:   python -m pytest tests -q

1. make_pairs produces exactly the (centre, context) pairs within the window, in both directions.
2. Skip-gram separates the two communities of a "two cliques joined by one edge" graph.
3. The loss goes down during training.
4. The cross-validation score for (p, q) selection only touches the given 10% subset.
5. The link-prediction pair split is disjoint and never mixes train and test pairs.
"""
import os
import sys

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.evaluation import cross_validation_score, labelled_subset, split_labelled_pairs  # noqa: E402
from src.graph import Graph  # noqa: E402
from src.pipeline import node2vec_embeddings  # noqa: E402
from src.skipgram import make_pairs  # noqa: E402


def two_cliques():
    G = nx.barbell_graph(12, 0)                # two K12 joined by a single edge
    return Graph.from_networkx(G, weighted=False), np.array([0] * 12 + [1] * 12)


def separation(emb, side):
    """Mean cosine similarity within communities minus across communities."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    S = e @ e.T
    same = side[:, None] == side[None, :]
    np.fill_diagonal(same, False)
    return S[same].mean() - S[side[:, None] != side[None, :]].mean()


def test_make_pairs():
    walk = torch.tensor([[12, 7, 3, 9, 3]])
    centers, contexts = make_pairs(walk, window=2)
    pairs = sorted(zip(centers.tolist(), contexts.tolist()))
    # every ordered pair of positions at distance 1 or 2
    expected = []
    w = walk[0].tolist()
    for i in range(5):
        for j in range(5):
            if 1 <= abs(i - j) <= 2:
                expected.append((w[i], w[j]))
    assert pairs == sorted(expected)
    assert sorted(c for c, x in zip(centers.tolist(), contexts.tolist()) if c == 9) == [9, 9, 9]   # 7, 3, 3


def test_make_pairs_skips_padding():
    walk = torch.tensor([[4, 5, -1, -1]])          # a walk that got stuck after 2 steps
    centers, contexts = make_pairs(walk, window=3)
    assert (centers >= 0).all() and (contexts >= 0).all()
    assert sorted(zip(centers.tolist(), contexts.tolist())) == [(4, 5), (5, 4)]


def test_skipgram_separates_communities():
    G, side = two_cliques()
    emb, _, _ = node2vec_embeddings(G, p=1, q=0.5, dim=16, num_walks=20, walk_length=20, window=3,
                                    epochs=5, walks_per_batch=4, verbose=False)
    assert separation(emb, side) > 0.3


def test_loss_decreases():
    G, _ = two_cliques()
    _, _, losses = node2vec_embeddings(G, dim=16, num_walks=20, walk_length=20, window=3, epochs=5,
                                       walks_per_batch=4, verbose=False)
    assert np.mean(losses[-10:]) < np.mean(losses[:10])


def test_cross_validation_uses_only_subset():
    rng = np.random.default_rng(0)
    labels = (rng.random((500, 3)) < 0.3).astype(np.int8)
    labels[labels.sum(1) == 0, 0] = 1
    emb = rng.normal(size=(500, 8))
    subset = labelled_subset(500, 0.1, seed=0)
    assert len(subset) == 50
    emb_poisoned = emb.copy()
    rest = np.setdiff1d(np.arange(500), subset)
    emb_poisoned[rest] = 1e6                       # nodes outside the subset must not matter
    assert cross_validation_score(emb, labels, subset) == cross_validation_score(emb_poisoned, labels, subset)


def test_split_labelled_pairs():
    fit, val, train, test = split_labelled_pairs(1000, seed=0)
    assert len(np.intersect1d(train, test)) == 0
    assert len(np.intersect1d(fit, val)) == 0
    assert set(fit) | set(val) == set(train)
    assert len(train) + len(test) == 1000
