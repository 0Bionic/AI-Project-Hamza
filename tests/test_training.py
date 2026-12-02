"""
Checks for Phase 3 (Skip-gram trainers), the LINE baseline and the evaluation helpers.
Run with:   python -m pytest tests -q

1. word2vec subsampling keeps rare nodes and keeps a frequent node with the textbook probability.
2. Subsampling a walk on the GPU keeps the order of the surviving nodes and pads with -1.
3. The dynamic window never produces a pair further apart than k, and produces fewer pairs.
4. Every trainer (PyTorch SGD, SparseAdam, Numba word2vec) and LINE separate the two
   communities of a "two cliques joined by one edge" graph.
5. The cross-validation score for (p, q) selection only touches the given 10% subset.
6. The link-prediction pair split is disjoint and never mixes train and test pairs.
7. The hand-written SGD update of the PyTorch trainer equals autograd's gradient.
"""
import os
import sys

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.evaluation import cross_validation_score, labelled_subset, split_labelled_pairs  # noqa: E402
from src.graph import Graph  # noqa: E402
from src.line import line_embeddings  # noqa: E402
from src.pipeline import node2vec_embeddings  # noqa: E402
from src.skipgram import keep_probabilities, make_pairs, subsample_walks  # noqa: E402
from src.word2vec import keep_probabilities as keep_np  # noqa: E402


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


def test_keep_probabilities():
    counts = np.array([1, 10, 1000, 100000])
    p = keep_np(counts, 1e-3)
    f = counts[-1] / counts.sum()
    assert p[0] == 1.0 and p[1] == 1.0
    assert np.isclose(p[-1], (np.sqrt(f / 1e-3) + 1) * 1e-3 / f)
    assert np.allclose(keep_probabilities(torch.tensor(counts), 1e-3).numpy(), p, atol=1e-6)
    assert np.all(keep_np(counts, 0) == 1.0)


def test_subsample_walks_keeps_order():
    walks = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, -1, -1]])
    keep = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    out = subsample_walks(walks, keep)
    assert out.tolist() == [[0, 2, 4, -1, -1], [5, 7, -1, -1, -1]]


def test_dynamic_window_pairs():
    walks = torch.arange(40).view(2, 20)
    c_fix, x_fix = make_pairs(walks, 5)
    c_dyn, x_dyn = make_pairs(walks, 5, dynamic_window=True, generator=torch.Generator().manual_seed(0))
    assert (c_fix - x_fix).abs().max() == 5
    assert (c_dyn - x_dyn).abs().max() <= 5 and (c_dyn - x_dyn).abs().min() >= 1
    assert len(c_dyn) < len(c_fix)


def test_trainers_separate_communities():
    G, side = two_cliques()
    extra = {"sgd": {}, "adam": {"walks_per_batch": 4}, "word2vec": {}}
    for trainer in ["sgd", "adam", "word2vec"]:
        emb, _, _ = node2vec_embeddings(G, p=1, q=0.5, dim=16, num_walks=20, walk_length=20, window=3,
                                        epochs=5, trainer=trainer, verbose=False, **extra[trainer])
        assert separation(emb, side) > 0.3, trainer
    emb, _ = line_embeddings(G, dim=16, samples_per_node=5000, verbose=False)
    assert separation(emb, side) > 0.3, "LINE"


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)


def test_manual_sgd_step_equals_autograd():
    """sgd_step's hand-written gradient = autograd's gradient of the summed SGNS loss."""
    from src.skipgram import SkipGramNS, sgd_step
    torch.manual_seed(0)
    model = SkipGramNS(30, 8)
    torch.nn.init.normal_(model.in_emb.weight, std=0.3)
    torch.nn.init.normal_(model.out_emb.weight, std=0.3)
    centers = torch.randint(0, 30, (50,))
    contexts = torch.randint(0, 30, (50,))
    negatives = torch.randint(0, 30, (50, 5))       # repeated rows on purpose
    w_in, w_out = model.in_emb.weight.detach().clone(), model.out_emb.weight.detach().clone()
    loss = model(centers, contexts, negatives, reduction="sum")
    loss.backward()
    lr = 0.1
    manual_loss = sgd_step(w_in, w_out, centers, contexts, negatives, lr, row_cap=None)
    assert np.isclose(manual_loss, loss.item(), rtol=1e-5)
    expected_in = model.in_emb.weight.detach() - lr * model.in_emb.weight.grad.to_dense()
    expected_out = model.out_emb.weight.detach() - lr * model.out_emb.weight.grad.to_dense()
    assert torch.allclose(w_in, expected_in, atol=1e-5)
    assert torch.allclose(w_out, expected_out, atol=1e-5)
