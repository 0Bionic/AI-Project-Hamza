"""
Experiment 10 - p-q visualisation tool (proposal: "extend [the Les Misérables case study]
with PCA/t-SNE plots across the p-q grid").

For every (p, q) of a grid it learns node2vec embeddings, projects them to 2-D with PCA or
t-SNE and draws one small panel per cell, so the effect of the walk bias on the geometry of
the embedding space can be seen at a glance.

Colouring
  * lesmis      : k-means clusters (k = 6) of the embedding of the reference cell p = 1, q = 0.5
                  (the paper's homophily setting), so every panel uses the SAME node colours and
                  you can follow where each community goes; marker size = degree (role).
  * blogcatalog / ppi / wikipedia : nodes whose label set contains exactly one of the 6 most
                  frequent labels, coloured by that label (others are not drawn).
Each panel title also reports the silhouette score of those colours in the 2-D projection
(higher = the colour groups are better separated).

Usage (defaults reproduce the figures in results/figures):
  python experiments/exp10_pq_visualization.py
  python experiments/exp10_pq_visualization.py --dataset lesmis --method tsne --grid 0.25 0.5 1 2 4
  python experiments/exp10_pq_visualization.py --dataset blogcatalog --method tsne --grid 0.25 1 4
"""
import argparse

import common  # noqa: F401
import numpy as np
from common import CATEGORICAL, INK2, save_fig, save_json

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from src.graph import load_dataset
from src.pipeline import node2vec_embeddings


def project(emb, method, seed=0):
    if method == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(emb)
    perplexity = min(30, max(5, (len(emb) - 1) // 4))
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(emb)


def colours_for(name, graph, labels, train):
    """Returns (node index array to draw, colour id per drawn node, marker sizes)."""
    if name == "lesmis":
        ref, _, _ = node2vec_embeddings(graph, p=1, q=0.5, seed=0, **train)
        c = KMeans(n_clusters=6, n_init=20, random_state=0).fit_predict(ref)
        c = np.argsort(np.argsort(-np.bincount(c)))[c]
        return np.arange(graph.num_nodes), c, 12 + 6 * graph.degrees
    top = np.argsort(-labels.sum(axis=0))[:6]
    sub = labels[:, top]
    keep = np.flatnonzero(sub.sum(axis=1) == 1)
    return keep, sub[keep].argmax(axis=1), np.full(len(keep), 4)


def run(name, method, grid, seed=0):
    graph, labels = load_dataset(name)
    train = dict(dim=16, epochs=20, verbose=False) if name == "lesmis" else dict(verbose=False)
    nodes, colour, size = colours_for(name, graph, labels, train)
    n = len(grid)
    fig, axes = plt.subplots(n, n, figsize=(2.6 * n, 2.6 * n), squeeze=False)
    scores = {}
    for i, p in enumerate(grid):
        for j, q in enumerate(grid):
            emb, _, _ = node2vec_embeddings(graph, p=p, q=q, seed=seed, **train)
            xy = project(emb[nodes], method, seed)
            sil = float(silhouette_score(xy, colour)) if len(np.unique(colour)) > 1 else float("nan")
            scores[f"{p},{q}"] = sil
            ax = axes[n - 1 - i, j]                         # p grows upwards, like the heatmaps
            ax.scatter(xy[:, 0], xy[:, 1], s=size, c=[CATEGORICAL[k] for k in colour],
                       edgecolors="white", linewidths=0.3)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"p={p}, q={q}  sil {sil:.2f}", fontsize=8, color=INK2)
            print(f"{name} {method} p={p} q={q}: silhouette {sil:.3f}", flush=True)
    what = "k-means communities of p=1,q=0.5 (size = degree)" if name == "lesmis" else "6 most frequent labels"
    fig.suptitle(f"{name}: {method.upper()} of node2vec embeddings across the p-q grid "
                 f"(rows: p, columns: q; colour = {what})", y=1.0)
    fig.tight_layout()
    save_fig(fig, f"exp10_pq_{method}_{name}.png")
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="p-q visualisation tool")
    ap.add_argument("--dataset", default=None, choices=["lesmis", "blogcatalog", "ppi", "wikipedia"])
    ap.add_argument("--method", default=None, choices=["pca", "tsne"])
    ap.add_argument("--grid", type=float, nargs="+", default=None)
    args = ap.parse_args()
    if args.dataset:
        jobs = [(args.dataset, args.method or "tsne",
                 args.grid or ([0.25, 0.5, 1, 2, 4] if args.dataset == "lesmis" else [0.25, 1, 4]))]
    else:   # the default set of figures
        jobs = [("lesmis", "pca", [0.25, 0.5, 1, 2, 4]), ("lesmis", "tsne", [0.25, 0.5, 1, 2, 4]),
                ("blogcatalog", "tsne", [0.25, 1, 4])]
    out = {f"{d}_{m}": run(d, m, g) for d, m, g in jobs}
    if not args.dataset:
        save_json(out, "exp10_pq_visualization.json")
