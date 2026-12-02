"""
Experiment 8 - Parameter sensitivity (Section 4.4, Figure 5a of the paper).

BlogCatalog, 50-50 labelled/unlabelled split, Micro- and Macro-F1.
"Except for the parameter being tested, all other parameters assume default values.
The default values for p and q are set to unity."  Defaults: d = 128, r = 10, l = 80, k = 10.

Varied (one at a time):
  p, q in {0.25, 0.5, 1, 2, 4}  (plotted against log2)
  d    in {8, 16, 32, 64, 128, 256}  (plotted against log2)
  r    in {6, 8, ..., 20}           walks per node
  l    in {30, 40, ..., 110}        walk length
  k    in {8, 10, ..., 20}          context size
Each point: 2 embedding seeds x 2 random splits.

Usage:  python experiments/exp8_sensitivity.py [--plot-only]
"""
import sys

import common  # noqa: F401
import numpy as np
from common import BLUE, ORANGE, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from src.evaluation import evaluate_node_classification
from src.graph import load_dataset
from src.pipeline import node2vec_embeddings

DEFAULT = dict(p=1.0, q=1.0, dim=128, num_walks=10, walk_length=80, window=10)
SWEEPS = {
    "p": [0.25, 0.5, 1, 2, 4],
    "q": [0.25, 0.5, 1, 2, 4],
    "dim": [8, 16, 32, 64, 128, 256],
    "num_walks": [6, 8, 10, 12, 14, 16, 18, 20],
    "walk_length": [30, 40, 50, 60, 70, 80, 90, 100, 110],
    "window": [8, 10, 12, 14, 16, 18, 20],
}
SEEDS = (0, 1)
LABELS = {"p": "log2 p", "q": "log2 q", "dim": "log2 d", "num_walks": "walks per node r",
          "walk_length": "walk length l", "window": "context size k"}


def run():
    graph, labels = load_dataset("blogcatalog")
    print(graph)
    cache, out = {}, {}
    for param, values in SWEEPS.items():
        out[param] = []
        for v in values:
            cfg = dict(DEFAULT, **{param: v})
            key = tuple(sorted(cfg.items()))
            if key not in cache:
                mi, ma = [], []
                for seed in SEEDS:
                    emb, _, _ = node2vec_embeddings(graph, seed=seed, verbose=False, **cfg)
                    r = evaluate_node_classification(emb, labels, (0.5,), repeats=2, seed=100 * seed)[0.5]
                    mi += r["micro"]
                    ma += r["macro"]
                cache[key] = {"micro": float(np.mean(mi)), "macro": float(np.mean(ma)),
                              "micro_std": float(np.std(mi)), "macro_std": float(np.std(ma))}
            out[param].append({"value": v, **cache[key]})
            print(f"{param}={v}: Micro-F1 {cache[key]['micro']:.4f}  Macro-F1 {cache[key]['macro']:.4f}", flush=True)
    save_json({"dataset": "blogcatalog", "defaults": DEFAULT, "sweeps": out}, "exp8_sensitivity.json")
    return out


def plot(out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    panels = [("p", "q"), ("dim",), ("num_walks",), ("walk_length",), ("window",)]
    for ax, params in zip(axes.flat, panels):
        for param, color, marker in zip(params, [BLUE, ORANGE], ["o", "s"]):
            vals = np.array([d["value"] for d in out[param]], dtype=float)
            x = np.log2(vals) if param in ("p", "q", "dim") else vals
            for metric, ls in [("macro", "-"), ("micro", ":")]:
                ax.plot(x, [d[metric] for d in out[param]], color=color, marker=marker, linestyle=ls,
                        label=f"{param if len(params) > 1 else ''} {'Macro' if metric == 'macro' else 'Micro'}-F1".strip())
        ax.set_xlabel(" / ".join(LABELS[p] for p in params))
        ax.legend(fontsize=7)
    axes.flat[-1].axis("off")
    axes[0, 0].set_ylabel("F1 score")
    axes[1, 0].set_ylabel("F1 score")
    fig.suptitle("BlogCatalog parameter sensitivity at 50% labelled (defaults d=128, r=10, l=80, k=10, p=q=1)")
    fig.tight_layout()
    save_fig(fig, "exp8_sensitivity.png")


if __name__ == "__main__":
    plot(load_json("exp8_sensitivity.json")["sweeps"] if "--plot-only" in sys.argv else run())
