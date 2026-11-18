"""
Experiment 4 - Link prediction on Facebook (Table 4 of the paper).

  1. Remove 50% of the edges (residual graph stays connected).
  2. Positives = removed edges, negatives = the same number of random non-edges.
  3. Heuristic scores (Common Neighbours, Jaccard, Adamic-Adar, Pref. Attachment)
     are computed on the residual graph.
  4. Spectral / DeepWalk / node2vec embeddings are learned on the residual graph,
     turned into edge features with the 4 operators, and fed to logistic regression.
     node2vec: small grid p, q in {0.25, 1, 4}; we report every cell and the best one.
"""
import sys

import common  # noqa: F401
import numpy as np
from common import AQUA, BLUE, INK2, ORANGE, YELLOW, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from src.evaluation import heuristic_auc, link_prediction_auc, split_edges
from src.graph import DATA_FILES, load_edgelist
from src.pipeline import node2vec_embeddings
from src.spectral import spectral_embedding

PAPER = {
    "heuristics": {"Common Neighbors": 0.8100, "Jaccard's Coefficient": 0.8880, "Adamic-Adar": 0.8289,
                   "Pref. Attachment": 0.7137},
    "Spectral": {"Average": 0.5960, "Hadamard": 0.6192, "Weighted-L1": 0.7200, "Weighted-L2": 0.7107},
    "DeepWalk": {"Average": 0.7238, "Hadamard": 0.9680, "Weighted-L1": 0.9574, "Weighted-L2": 0.9584},
    "node2vec": {"Average": 0.7266, "Hadamard": 0.9680, "Weighted-L1": 0.9602, "Weighted-L2": 0.9606},
}


def run():
    graph = load_edgelist(DATA_FILES["facebook"])
    print(graph)
    residual, pos, neg = split_edges(graph, remove_fraction=0.5, seed=0)
    print(f"residual graph: {residual}, positives {len(pos)}, negatives {len(neg)}")

    results = {"heuristics": heuristic_auc(residual, pos, neg)}
    print("heuristics:", {k: round(v, 4) for k, v in results["heuristics"].items()})

    results["Spectral"] = link_prediction_auc(spectral_embedding(residual, dim=128), pos, neg)
    print("Spectral:", {k: round(v, 4) for k, v in results["Spectral"].items()})

    grid = {}
    for p in [0.25, 1, 4]:
        for q in [0.25, 1, 4]:
            emb, _, _ = node2vec_embeddings(residual, p=p, q=q, seed=0, verbose=False)
            grid[f"{p},{q}"] = link_prediction_auc(emb, pos, neg)
            print(f"p={p} q={q}:", {k: round(v, 4) for k, v in grid[f'{p},{q}'].items()}, flush=True)
    results["DeepWalk"] = grid["1,1"]
    best_pq = max(grid, key=lambda k: grid[k]["Hadamard"])
    results["node2vec"] = grid[best_pq]
    results["node2vec_best_pq"] = best_pq
    results["node2vec_grid"] = grid
    results["paper"] = PAPER
    save_json(results, "exp4_link_prediction_facebook.json")
    return results


def plot(results):
    """AUC per operator, ours vs paper."""
    ops = ["Average", "Hadamard", "Weighted-L1", "Weighted-L2"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, source, title in [(axes[0], results, "Our implementation"), (axes[1], PAPER, "Paper (Table 4)")]:
        x = np.arange(len(ops))
        for k, (method, color) in enumerate([("Spectral", AQUA), ("DeepWalk", BLUE), ("node2vec", ORANGE)]):
            ax.bar(x + (k - 1) * 0.27, [source[method][o] for o in ops], width=0.25, color=color,
                   label=method if ax is axes[0] else None)
        best_h = max(source["heuristics"].values())
        ax.axhline(best_h, color=YELLOW, linestyle="--", linewidth=1.5,
                   label="best heuristic" if ax is axes[0] else None)
        ax.text(len(ops) - 0.55, best_h + 0.015, f"best heuristic {best_h:.3f}", ha="right", fontsize=8, color=INK2)
        ax.set_xticks(x, ops)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("AUC")
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"Facebook link prediction (node2vec: best p,q = {results['node2vec_best_pq']} by Hadamard AUC)", y=1.03)
    save_fig(fig, "exp4_link_prediction_facebook.png")


if __name__ == "__main__":
    plot(load_json("exp4_link_prediction_facebook.json") if "--plot-only" in sys.argv else run())
