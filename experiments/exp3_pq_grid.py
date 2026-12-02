"""
Experiment 3 - Grid search over p, q in {0.25, 0.5, 1, 2, 4} (25 settings), and the
paper's model selection (Section 4.2).

For every (p, q) we learn embeddings (1 seed) and compute
  * the paper's SELECTION score: 10-fold cross-validation Macro-F1 using only a fixed
    random 10% of labelled nodes  -> the selected (p, q) is used by Exp. 2;
  * Micro/Macro-F1 at 50% labelled data (3 random splits) for the heatmaps.
The heatmap shows which kind of neighbourhood (BFS-like = high q, DFS-like = low q)
suits each dataset. The cell p = q = 1 is DeepWalk.

Usage:  python experiments/exp3_pq_grid.py [ppi|blogcatalog|wikipedia ...] [--plot-only]
"""
import sys

import common  # noqa: F401
import numpy as np
from common import INK, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from src.evaluation import cross_validation_score, evaluate_node_classification, labelled_subset
from src.graph import CLASSIFICATION_DATASETS, load_dataset
from src.pipeline import node2vec_embeddings

GRID = [0.25, 0.5, 1, 2, 4]
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])


def run(name):
    graph, labels = load_dataset(name)
    print(f"\n=== {name}: {graph} ===")
    subset = labelled_subset(graph.num_nodes, 0.1, seed=12345)     # the 10% used for selection
    macro = np.zeros((len(GRID), len(GRID)))
    micro = np.zeros_like(macro)
    cv_macro = np.zeros_like(macro)
    rows = []
    for i, p in enumerate(GRID):
        for j, q in enumerate(GRID):
            emb, tm, _ = node2vec_embeddings(graph, p=p, q=q, seed=0, verbose=False)
            r = evaluate_node_classification(emb, labels, train_ratios=(0.5,), repeats=3)[0.5]
            macro[i, j], micro[i, j] = np.mean(r["macro"]), np.mean(r["micro"])
            cv_mi, cv_macro[i, j] = cross_validation_score(emb, labels, subset, folds=10)
            rows.append({"p": p, "q": q, "macro": macro[i, j], "micro": micro[i, j],
                         "cv10_macro": cv_macro[i, j], "cv10_micro": cv_mi, **tm})
            print(f"p={p:<5} q={q:<5} Micro-F1 {micro[i, j]:.4f}  Macro-F1 {macro[i, j]:.4f}  "
                  f"CV(10% labelled) Macro-F1 {cv_macro[i, j]:.4f}  "
                  f"(prep {tm['preprocess_s']:.1f}s walks {tm['walks_s']:.1f}s train {tm['train_s']:.1f}s)", flush=True)
    bi, bj = np.unravel_index(cv_macro.argmax(), cv_macro.shape)
    selected = [GRID[bi], GRID[bj]]
    print(f"selected by 10-fold CV on 10% labelled data: p={selected[0]}, q={selected[1]}")
    save_json({"dataset": name, "grid": GRID, "rows": rows, "selected_pq": selected,
               "macro": macro.tolist(), "micro": micro.tolist(), "cv10_macro": cv_macro.tolist()},
              f"exp3_pq_grid_{name}.json")
    plot(name, micro, macro, selected)


def plot(name, micro, macro, selected=None):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"wspace": 0.35})
    for ax, mat, title in [(axes[0], micro, "Micro-F1"), (axes[1], macro, "Macro-F1")]:
        im = ax.imshow(mat, cmap=BLUES, origin="lower")
        ax.set_xticks(range(len(GRID)), GRID)
        ax.set_yticks(range(len(GRID)), GRID)
        ax.set_xlabel("q  (in-out parameter)")
        ax.set_ylabel("p  (return parameter)")
        ax.grid(False)
        best = np.unravel_index(mat.argmax(), mat.shape)
        for i in range(len(GRID)):
            for j in range(len(GRID)):
                light = mat[i, j] > mat.min() + 0.6 * (mat.max() - mat.min())
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if light else INK, fontweight="bold" if (i, j) == best else "normal")
        ax.add_patch(plt.Rectangle((GRID.index(1) - 0.5, GRID.index(1) - 0.5), 1, 1, fill=False,
                                   edgecolor=INK, linewidth=1.5, linestyle="--"))
        if selected is not None:
            si, sj = GRID.index(selected[0]), GRID.index(selected[1])
            ax.add_patch(plt.Rectangle((sj - 0.45, si - 0.45), 0.9, 0.9, fill=False,
                                       edgecolor="#eb6834", linewidth=2))
        ax.set_title(f"{title} at 50% labelled", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    fig.suptitle(f"{name}: node2vec p-q grid (dashed = DeepWalk, orange = chosen by 10-fold CV on 10% labels)",
                 y=1.02)
    save_fig(fig, f"exp3_pq_grid_{name}.png")


if __name__ == "__main__":
    for name in [a for a in sys.argv[1:] if not a.startswith("--")] or list(CLASSIFICATION_DATASETS):
        if "--plot-only" in sys.argv:
            res = load_json(f"exp3_pq_grid_{name}.json")
            plot(name, np.array(res["micro"]), np.array(res["macro"]), res.get("selected_pq"))
        else:
            run(name)
