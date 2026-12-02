"""
Evaluation code: multi-label node classification and link prediction.

NODE CLASSIFICATION (Section 4.3)
  * features = node embeddings, labels = 0/1 matrix (a node can have several labels)
  * train a one-vs-rest L2-regularised logistic regression on a random `ratio`
    of the nodes, test on the rest, repeat with different random splits.
  * Prediction rule (standard DeepWalk/node2vec protocol): for a test node with
    k true labels, predict its k highest-scoring labels.
  * Metrics:
      Micro-F1: pool all (node, label) decisions together, then compute F1
                -> dominated by the frequent labels.
      Macro-F1: compute F1 separately for every label, then average
                -> every label counts equally, rare labels matter.

LINK PREDICTION (Section 4.4 / 4.7)
  * remove 50% of the edges at random, but never an edge of a random spanning
    tree, so the residual graph stays connected
  * positives = removed edges, negatives = the same number of random non-edges
  * learn embeddings on the residual graph ONLY
  * edge feature = binary operator applied to f(u), f(v) (Table 1)
  * logistic regression on half of the labelled pairs, AUC on the other half
  * heuristic baselines (Table 3) are scored directly, no training needed
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier

from .graph import Graph


# ===========================================================================
# Node classification
# ===========================================================================
def predict_top_k(scores, k_per_row):
    """For each row keep the k highest scores as predicted labels (k differs per row)."""
    pred = np.zeros_like(scores, dtype=np.int8)
    ranked = np.argsort(-scores, axis=1)
    for i, k in enumerate(k_per_row):
        pred[i, ranked[i, :k]] = 1
    return pred


def evaluate_node_classification(embeddings, labels, train_ratios=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
                                 repeats=10, seed=0):
    """Returns {ratio: {"micro": [...], "macro": [...]}} with one score per repeat."""
    results = {}
    n = len(labels)
    for ratio in train_ratios:
        micro, macro = [], []
        for r in range(repeats):
            rng = np.random.default_rng(seed + r)
            perm = rng.permutation(n)
            n_train = int(round(ratio * n))
            train, test = perm[:n_train], perm[n_train:]

            clf = OneVsRestClassifier(LogisticRegression(solver="liblinear"), n_jobs=-1)
            clf.fit(embeddings[train], labels[train])
            scores = clf.predict_proba(embeddings[test])
            pred = predict_top_k(scores, labels[test].sum(axis=1))

            micro.append(f1_score(labels[test], pred, average="micro", zero_division=0))
            macro.append(f1_score(labels[test], pred, average="macro", zero_division=0))
        results[ratio] = {"micro": micro, "macro": macro}
    return results


def _fit_predict_f1(X_tr, Y_tr, X_te, Y_te):
    clf = OneVsRestClassifier(LogisticRegression(solver="liblinear"), n_jobs=-1)
    clf.fit(X_tr, Y_tr)
    pred = predict_top_k(clf.predict_proba(X_te), Y_te.sum(axis=1))
    return (f1_score(Y_te, pred, average="micro", zero_division=0),
            f1_score(Y_te, pred, average="macro", zero_division=0))


def labelled_subset(num_nodes, fraction=0.1, seed=0):
    """The fixed random 10% of nodes whose labels may be used for model selection."""
    return np.random.default_rng(seed).permutation(num_nodes)[: int(round(fraction * num_nodes))]


def cross_validation_score(embeddings, labels, subset, folds=10, seed=0):
    """Paper Section 4.2: "we learn the best in-out and return hyperparameters using 10-fold
    cross-validation on 10% labeled data". Returns mean (Micro-F1, Macro-F1) over the folds,
    computed ONLY on the nodes in `subset`, so selection never looks at the other 90%."""
    perm = np.random.default_rng(seed).permutation(subset)
    parts = np.array_split(perm, folds)
    micro, macro = [], []
    for f in range(folds):
        te = parts[f]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        mi, ma = _fit_predict_f1(embeddings[tr], labels[tr], embeddings[te], labels[te])
        micro.append(mi)
        macro.append(ma)
    return float(np.mean(micro)), float(np.mean(macro))


# ===========================================================================
# Link prediction
# ===========================================================================
def split_edges(graph, remove_fraction=0.5, seed=0):
    """Returns (residual_graph, pos_pairs, neg_pairs).

    Edges of a random spanning tree are protected, so removing any subset of
    the other edges keeps every connected component connected."""
    rng = np.random.default_rng(seed)
    upper = sp.triu(graph.adj, k=1).tocoo()
    edges = np.stack([upper.row, upper.col], axis=1)

    # random spanning tree = minimum spanning tree with random edge weights
    rand_w = sp.coo_matrix((rng.random(len(edges)) + 1e-3, (edges[:, 0], edges[:, 1])), shape=graph.adj.shape)
    tree = minimum_spanning_tree(rand_w).tocoo()
    tree_set = set(zip(np.minimum(tree.row, tree.col).tolist(), np.maximum(tree.row, tree.col).tolist()))
    in_tree = np.array([(u, v) in tree_set for u, v in edges.tolist()])

    candidates = np.flatnonzero(~in_tree)
    n_remove = int(remove_fraction * len(edges))
    if n_remove > len(candidates):
        raise ValueError("cannot remove that many edges and stay connected")
    removed = rng.choice(candidates, size=n_remove, replace=False)
    keep = np.ones(len(edges), dtype=bool)
    keep[removed] = False

    residual = Graph.from_edge_array(edges[keep], graph.num_nodes)
    pos_pairs = edges[removed]

    # negatives: random node pairs that are NOT edges in the original graph
    existing = set(map(tuple, edges.tolist()))
    neg = set()
    while len(neg) < n_remove:
        u, v = rng.integers(0, graph.num_nodes, size=2)
        u, v = min(u, v), max(u, v)
        if u != v and (u, v) not in existing:
            neg.add((u, v))
    neg_pairs = np.array(sorted(neg))
    rng.shuffle(neg_pairs)
    return residual, pos_pairs, neg_pairs


# Binary operators from Table 1 of the paper: f(u), f(v) -> edge feature
EDGE_OPERATORS = {
    "Average": lambda a, b: (a + b) / 2.0,
    "Hadamard": lambda a, b: a * b,
    "Weighted-L1": lambda a, b: np.abs(a - b),
    "Weighted-L2": lambda a, b: (a - b) ** 2,
}


def link_prediction_auc(embeddings, pos_pairs, neg_pairs, seed=0, repeats=5):
    """AUC for every operator: logistic regression trained on 50% of the labelled
    pairs, evaluated on the other 50%. Averaged over `repeats` random splits."""
    pairs = np.concatenate([pos_pairs, neg_pairs])
    y = np.concatenate([np.ones(len(pos_pairs)), np.zeros(len(neg_pairs))])
    out = {}
    for name, op in EDGE_OPERATORS.items():
        X = op(embeddings[pairs[:, 0]], embeddings[pairs[:, 1]])
        aucs = []
        for r in range(repeats):
            perm = np.random.default_rng(seed + r).permutation(len(y))
            tr, te = perm[: len(y) // 2], perm[len(y) // 2:]
            clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        out[name] = float(np.mean(aucs))
    return out


def split_labelled_pairs(n_pairs, seed=0, train_fraction=0.5, val_fraction=0.25):
    """Indices for the link-prediction classifier: (fit, val, train = fit + val, test).
    The logistic regression is trained on `train` and the AUC reported on `test`.
    Hyper-parameters (p, q) are chosen on `val` with a classifier fitted on `fit`,
    so the test pairs are never used for model selection."""
    perm = np.random.default_rng(seed).permutation(n_pairs)
    n_train = int(train_fraction * n_pairs)
    train, test = perm[:n_train], perm[n_train:]
    n_val = int(val_fraction * n_train)
    return train[n_val:], train[:n_val], train, test


def link_auc_per_operator(embeddings, pairs, y, train_idx, eval_idx):
    """{operator: AUC on eval_idx} for a logistic regression fitted on train_idx."""
    out = {}
    for name, op in EDGE_OPERATORS.items():
        X = op(embeddings[pairs[:, 0]], embeddings[pairs[:, 1]])
        clf = LogisticRegression(max_iter=2000).fit(X[train_idx], y[train_idx])
        out[name] = float(roc_auc_score(y[eval_idx], clf.predict_proba(X[eval_idx])[:, 1]))
    return out


def heuristic_scores(residual, pairs):
    """Table 3 heuristics, computed on the residual graph for each (u, v) pair."""
    A = residual.adj.copy()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    u, v = pairs[:, 0], pairs[:, 1]
    Au, Av = A[u], A[v]
    common = np.asarray(Au.multiply(Av).sum(axis=1)).ravel()
    union = deg[u] + deg[v] - common
    inv_log_deg = np.zeros_like(deg)
    inv_log_deg[deg > 1] = 1.0 / np.log(deg[deg > 1])
    adamic_adar = np.asarray(Au.multiply(Av) @ inv_log_deg).ravel()
    return {
        "Common Neighbors": common,
        "Jaccard's Coefficient": np.divide(common, union, out=np.zeros_like(common), where=union > 0),
        "Adamic-Adar": adamic_adar,
        "Pref. Attachment": deg[u] * deg[v],
    }


def heuristic_auc(residual, pos_pairs, neg_pairs):
    pairs = np.concatenate([pos_pairs, neg_pairs])
    y = np.concatenate([np.ones(len(pos_pairs)), np.zeros(len(neg_pairs))])
    return {name: float(roc_auc_score(y, s)) for name, s in heuristic_scores(residual, pairs).items()}
