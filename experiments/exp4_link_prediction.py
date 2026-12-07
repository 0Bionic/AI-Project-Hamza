"""
Experiment 4 - Link prediction on Facebook (Table 4 of the paper).

  1. Remove 50% of the edges (edges of a random spanning tree are protected, so the
     residual graph keeps its connected components).
  2. Positives = removed edges, negatives = the same number of random non-edges.
  3. Heuristic scores (Common Neighbours, Jaccard, Adamic-Adar, Pref. Attachment)
     are computed on the residual graph.
  4. Spectral / DeepWalk / node2vec embeddings are learned on the residual graph,
     turned into edge features with the 4 operators (Table 1), and fed to logistic regression.
  5. Labelled pairs: 50% train the classifier, 50% are the test set (AUC reported).
     node2vec's (p, q) is chosen PER OPERATOR from the grid {0.25, 0.5, 1, 2, 4}^2 on a
     validation part of the TRAINING pairs (the paper omits the best p, q "for each entry"),
     so test pairs are never used for model selection.

Usage:  python experiments/exp4_link_prediction.py [--plot-only]
"""
import sys

import common  # noqa: F401
import numpy as np
from common import AQUA, BLUE, INK2, ORANGE, YELLOW, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from src.evaluation import (EDGE_OPERATORS, heuristic_auc, link_auc_per_operator, split_edges,
                            split_labelled_pairs)
from src.graph import load_dataset
from src.pipeline import node2vec_embeddings
from src.spectral import spectral_embedding

GRID = [0.25, 0.5, 1, 2, 4]
OPS = list(EDGE_OPERATORS)
PAPER = {  # Table 4 of the paper (AUC)
    "heuristics": {"Common Neighbors": 0.8100, "Jaccard's Coefficient": 0.8880, "Adamic-Adar": 0.8289,
                   "Pref. Attachment": 0.7137},
    "Spectral": {"Average": 0.5960, "Hadamard": 0.6192, "Weighted-L1": 0.7200, "Weighted-L2": 0.7107},
    "DeepWalk": {"Average": 0.7238, "Hadamard": 0.9680, "Weighted-L1": 0.9574, "Weighted-L2": 0.9584},
    "LINE": {"Average": 0.7029, "Hadamard": 0.9490, "Weighted-L1": 0.9483, "Weighted-L2": 0.9460},
    "node2vec": {"Average": 0.7266, "Hadamard": 0.9680, "Weighted-L1": 0.9602, "Weighted-L2": 0.9606},
}
# Note on the Spectral rows: the text extraction of Table 4 does not make the operator of every
# Spectral cell unambiguous; we list them in operator order as extracted.


def fmt(d):
    return {k: round(v, 4) for k, v in d.items()}


def run():
    graph, _ = load_dataset("facebook")
    print(f"\n=== facebook: {graph} ===")
    residual, pos, neg = split_edges(graph, remove_fraction=0.5, seed=0)
    print(f"residual graph: {residual}, positives {len(pos)}, negatives {len(neg)}")
    pairs = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    fit, val, train, test = split_labelled_pairs(len(y), seed=0)

    results = {"dataset": "facebook", "nodes": graph.num_nodes, "edges": graph.num_edges}
    # heuristics need no training: score the test pairs only
    results["heuristics"] = heuristic_auc(residual, pairs[test][y[test] == 1], pairs[test][y[test] == 0])
    print("heuristics:", fmt(results["heuristics"]))

    results["Spectral"] = link_auc_per_operator(spectral_embedding(residual, dim=128), pairs, y, train, test)
    print("Spectral:  ", fmt(results["Spectral"]))

    grid_val, grid_test = {}, {}
    for p in GRID:
        for q in GRID:
            emb, _, _ = node2vec_embeddings(residual, p=p, q=q, seed=0, verbose=False)
            grid_val[f"{p},{q}"] = link_auc_per_operator(emb, pairs, y, fit, val)
            grid_test[f"{p},{q}"] = link_auc_per_operator(emb, pairs, y, train, test)
            print(f"p={p} q={q}: val", fmt(grid_val[f'{p},{q}']), flush=True)
    results["DeepWalk"] = grid_test["1,1"]
    best = {op: max(grid_val, key=lambda k: grid_val[k][op]) for op in OPS}
    results["node2vec"] = {op: grid_test[best[op]][op] for op in OPS}
    results["node2vec_best_pq"] = best
    results["DeepWalk_note"] = "DeepWalk = the p=q=1 cell of the same grid (same seed)"
    print("DeepWalk:  ", fmt(results["DeepWalk"]))
    print("node2vec:  ", fmt(results["node2vec"]), "chosen p,q per operator:", best)
    results["node2vec_grid_val"] = grid_val
    results["node2vec_grid_test"] = grid_test
    results["paper"] = PAPER
    save_json(results, "exp4_link_prediction_facebook.json")
    return results


def plot(results):
    """AUC per operator, ours vs paper."""
    methods = [("Spectral", AQUA), ("DeepWalk", BLUE), ("node2vec", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, source, title in [(axes[0], results, "Our implementation"), (axes[1], PAPER, "Paper (Table 4)")]:
        x = np.arange(len(OPS))
        for k, (method, color) in enumerate(methods):
            if method not in source:
                continue
            ax.bar(x + (k - 1) * 0.26, [source[method][o] for o in OPS], width=0.25, color=color,
                   label=method if ax is axes[0] else None)
        best_h = max(source["heuristics"].values())
        ax.axhline(best_h, color=YELLOW, linestyle="--", linewidth=1.5,
                   label="best heuristic" if ax is axes[0] else None)
        ax.text(len(OPS) - 0.55, best_h + 0.015, f"best heuristic {best_h:.3f}", ha="right", fontsize=8, color=INK2)
        ax.set_xticks(x, OPS)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("AUC")
    fig.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("facebook: link prediction (node2vec p,q chosen per operator on validation pairs)", y=1.03)
    save_fig(fig, "exp4_link_prediction_facebook.png")


if __name__ == "__main__":
    plot(load_json("exp4_link_prediction_facebook.json") if "--plot-only" in sys.argv else run())
