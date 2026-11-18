"""
Experiment 2 - Baseline results: multi-label node classification (Table 2 / Figure 4 of the paper).

Methods (all d = 128):
  * Spectral clustering   : top-128 eigenvectors of the normalized Laplacian
  * DeepWalk              : node2vec with p = q = 1 (uniform walks)
  * node2vec              : (p, q) reported by the paper for this dataset
Walks: r = 10 per node, length l = 80, window k = 10, 5 negatives, 1 epoch.
Each learned method is trained with 3 random seeds; every embedding is
evaluated on 3 random train/test splits per labelled fraction.

Usage:  python experiments/exp2_classification.py [blogcatalog|ppi ...] [--plot-only]
"""
import sys
import time

import common  # noqa: F401
import numpy as np
from common import AQUA, BLUE, ORANGE, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from src.evaluation import evaluate_node_classification
from src.graph import DATA_FILES, load_mat_dataset
from src.pipeline import node2vec_embeddings
from src.spectral import spectral_embedding

PAPER = {  # Table 2, Macro-F1 at 50% labelled, and the paper's chosen (p, q)
    "blogcatalog": {"Spectral": 0.0405, "DeepWalk": 0.2110, "LINE": 0.0784, "node2vec": 0.2581, "pq": (0.25, 0.25)},
    "ppi": {"Spectral": 0.0681, "DeepWalk": 0.1768, "LINE": 0.1447, "node2vec": 0.1791, "pq": (4, 1)},
}
RATIOS = (0.1, 0.3, 0.5, 0.7, 0.9)
SEEDS = (0, 1, 2)
SPLITS = 3


def run(name):
    graph, labels = load_mat_dataset(DATA_FILES[name])
    print(f"\n=== {name}: {graph}, {labels.shape[1]} labels ===")
    p, q = PAPER[name]["pq"]

    runs = {"Spectral": [], "DeepWalk": [], "node2vec": []}
    timings = {}

    t0 = time.perf_counter()
    emb = spectral_embedding(graph, dim=128)
    timings["Spectral"] = time.perf_counter() - t0
    runs["Spectral"].append(evaluate_node_classification(emb, labels, RATIOS, repeats=SPLITS * len(SEEDS)))

    for seed in SEEDS:
        for method, (pp, qq) in [("DeepWalk", (1, 1)), ("node2vec", (p, q))]:
            emb, tm, _ = node2vec_embeddings(graph, p=pp, q=qq, seed=seed)
            timings.setdefault(method, []).append(tm)
            runs[method].append(evaluate_node_classification(emb, labels, RATIOS, repeats=SPLITS, seed=100 * seed))

    # ---- aggregate: mean and std over (seeds x splits) ----------------------
    summary = {}
    for method, rlist in runs.items():
        summary[method] = {}
        for ratio in RATIOS:
            micro = np.concatenate([r[ratio]["micro"] for r in rlist])
            macro = np.concatenate([r[ratio]["macro"] for r in rlist])
            summary[method][str(ratio)] = {"micro_mean": micro.mean(), "micro_std": micro.std(),
                                           "macro_mean": macro.mean(), "macro_std": macro.std()}
        s = summary[method]["0.5"]
        print(f"{method:10s} @50%: Micro-F1 {s['micro_mean']:.4f}±{s['micro_std']:.4f}  "
              f"Macro-F1 {s['macro_mean']:.4f}±{s['macro_std']:.4f}   (paper Macro-F1 {PAPER[name][method]:.4f})")
    result = {"dataset": name, "pq": [p, q], "summary": summary, "paper": PAPER[name], "timings": timings}
    save_json(result, f"exp2_classification_{name}.json")
    return result


def plot(result):
    """Figure in the style of Figure 4 of the paper."""
    name, summary, (p, q) = result["dataset"], result["summary"], result["pq"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for method, color, marker in [("Spectral", AQUA, "s"), ("DeepWalk", BLUE, "o"), ("node2vec", ORANGE, "^")]:
        for ax, metric in zip(axes, ["micro", "macro"]):
            m = np.array([summary[method][str(r)][f"{metric}_mean"] for r in RATIOS])
            sd = np.array([summary[method][str(r)][f"{metric}_std"] for r in RATIOS])
            label = method if method != "node2vec" else f"node2vec (p={p}, q={q})"
            ax.plot(RATIOS, m, color=color, marker=marker, label=label if ax is axes[0] else None)
            ax.fill_between(RATIOS, m - sd, m + sd, color=color, alpha=0.15, linewidth=0)
    axes[0].set_ylabel("Micro-F1")
    axes[1].set_ylabel("Macro-F1")
    for ax in axes:
        ax.set_xlabel("fraction of labelled nodes")
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"{name}: node classification (mean ± std over 3 seeds × 3 splits)")
    save_fig(fig, f"exp2_classification_{name}.png")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for name in args or ["ppi", "blogcatalog"]:
        result = load_json(f"exp2_classification_{name}.json") if "--plot-only" in sys.argv else run(name)
        plot(result)
