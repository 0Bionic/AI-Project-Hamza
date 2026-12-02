"""
Experiment 9 - Perturbation analysis (Section 4.5, Figure 5b of the paper).

BlogCatalog, node classification at 50% labelled data, Macro-F1 (and Micro-F1).
  * Missing edges: remove a random fraction of the edges, "with the constraint that
    the number of connected components in the network remains fixed" (we protect the
    edges of a random spanning forest).
  * Noisy edges: add a fraction (relative to |E|) of edges between random pairs of
    nodes that are not already connected.
Fractions 0, 0.1, ..., 0.6. node2vec uses the (p, q) chosen for BlogCatalog in Exp. 3
(the paper's 0.25, 0.25 if Exp. 3 has not been run). DeepWalk is shown for reference.
Each point: 2 seeds (perturbation + embedding) x 2 random splits.

Usage:  python experiments/exp9_perturbation.py [--plot-only]
"""
import os
import sys

import common  # noqa: F401
import numpy as np
import scipy.sparse as sp
from common import BLUE, ORANGE, RESULTS, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from src.evaluation import evaluate_node_classification, split_edges
from src.graph import Graph, load_dataset
from src.pipeline import node2vec_embeddings

FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
SEEDS = (0, 1)


def add_noisy_edges(graph, fraction, seed):
    """Add round(fraction * |E|) random edges between nodes that are not yet connected."""
    rng = np.random.default_rng(seed)
    n_add = int(round(fraction * graph.num_edges))
    if n_add == 0:
        return graph
    upper = sp.triu(graph.adj, k=1).tocoo()
    existing = set(zip(upper.row.tolist(), upper.col.tolist()))
    new = set()
    while len(new) < n_add:
        u, v = rng.integers(0, graph.num_nodes, size=2)
        u, v = int(min(u, v)), int(max(u, v))
        if u != v and (u, v) not in existing:
            new.add((u, v))
    edges = np.concatenate([np.stack([upper.row, upper.col], 1), np.array(sorted(new))])
    return Graph.from_edge_array(edges, graph.num_nodes)


def remove_edges(graph, fraction, seed):
    if fraction == 0:
        return graph
    residual, _, _ = split_edges(graph, remove_fraction=fraction, seed=seed)
    return residual


def blogcatalog_pq():
    path = os.path.join(RESULTS, "exp3_pq_grid_blogcatalog.json")
    return tuple(load_json("exp3_pq_grid_blogcatalog.json")["selected_pq"]) if os.path.exists(path) else (0.25, 0.25)


def run():
    graph, labels = load_dataset("blogcatalog")
    p, q = blogcatalog_pq()
    print(graph, f"node2vec p={p} q={q}")
    out = {"pq": [p, q], "fractions": FRACTIONS}
    for kind, perturb in [("missing", remove_edges), ("noisy", add_noisy_edges)]:
        for method, (a, b) in [("node2vec", (p, q)), ("DeepWalk", (1, 1))]:
            rows = []
            for f in FRACTIONS:
                mi, ma = [], []
                for seed in SEEDS:
                    g = perturb(graph, f, seed)
                    emb, _, _ = node2vec_embeddings(g, p=a, q=b, seed=seed, verbose=False)
                    r = evaluate_node_classification(emb, labels, (0.5,), repeats=2, seed=100 * seed)[0.5]
                    mi += r["micro"]
                    ma += r["macro"]
                rows.append({"fraction": f, "micro": float(np.mean(mi)), "macro": float(np.mean(ma)),
                             "macro_std": float(np.std(ma)), "edges": g.num_edges})
                print(f"{kind} {method} f={f}: Micro-F1 {rows[-1]['micro']:.4f}  Macro-F1 {rows[-1]['macro']:.4f}"
                      f"  ({g.num_edges} edges)", flush=True)
            out[f"{kind}_{method}"] = rows
    save_json(out, "exp9_perturbation.json")
    return out


def plot(out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, kind in zip(axes, ["missing", "noisy"]):
        for method, color, marker in [("node2vec", ORANGE, "^"), ("DeepWalk", BLUE, "o")]:
            rows = out[f"{kind}_{method}"]
            x = [r["fraction"] for r in rows]
            ax.plot(x, [r["macro"] for r in rows], color=color, marker=marker, label=f"{method} Macro-F1")
            ax.plot(x, [r["micro"] for r in rows], color=color, marker=marker, linestyle=":",
                    label=f"{method} Micro-F1")
        ax.set_xlabel(f"fraction of {kind} edges")
        ax.set_title(f"{kind} edges", fontsize=10)
    axes[0].set_ylabel("F1 score at 50% labelled")
    axes[0].legend(fontsize=8)
    p, q = out["pq"]
    fig.suptitle(f"BlogCatalog robustness to missing / noisy edges (node2vec p={p}, q={q})", y=1.02)
    save_fig(fig, "exp9_perturbation.png")


if __name__ == "__main__":
    plot(load_json("exp9_perturbation.json") if "--plot-only" in sys.argv else run())
