"""
Experiment 2 - Multi-label node classification (Table 2 / Figure 4 of the paper).

Datasets: BlogCatalog, PPI, Wikipedia.  Methods (all d = 128):
  * Spectral clustering   : top-128 eigenvectors of the normalized Laplacian
  * DeepWalk              : node2vec with p = q = 1 (uniform walks)
  * LINE                  : 1st order (64 dims) + 2nd order (64 dims), same sample budget
  * node2vec              : (p, q) chosen by OUR 10-fold cross-validation on 10% labelled data
                            (Exp. 3), as in the paper
  * node2vec (paper p,q)  : the (p, q) printed in Table 2, for reference
Walks: r = 10 per node, length l = 80, window k = 10, 5 negatives, 1 epoch.
Protocol: 10 random seeds (paper: "10 random seed initializations"); for every seed a fresh
embedding and a fresh random train/test split at each labelled fraction 10%, 20%, ..., 90%.

Usage:  python experiments/exp2_classification.py [blogcatalog|ppi|wikipedia ...] [--plot-only] [--seeds N]
"""
import os
import sys
import time

import common  # noqa: F401
import numpy as np
from common import AQUA, BLUE, MAGENTA, ORANGE, RESULTS, VIOLET, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from src.evaluation import evaluate_node_classification
from src.graph import CLASSIFICATION_DATASETS, load_dataset
from src.line import line_embeddings
from src.pipeline import node2vec_embeddings
from src.spectral import spectral_embedding

PAPER = {  # Table 2: Macro-F1 at 50% labelled, and the paper's chosen (p, q)
    "blogcatalog": {"Spectral": 0.0405, "DeepWalk": 0.2110, "LINE": 0.0784, "node2vec": 0.2581, "pq": (0.25, 0.25)},
    "ppi": {"Spectral": 0.0681, "DeepWalk": 0.1768, "LINE": 0.1447, "node2vec": 0.1791, "pq": (4, 1)},
    "wikipedia": {"Spectral": 0.0395, "DeepWalk": 0.1274, "LINE": 0.1164, "node2vec": 0.1552, "pq": (4, 0.5)},
}
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
METHODS = ["Spectral", "DeepWalk", "LINE", "node2vec", "node2vec (paper p,q)"]


def selected_pq(name):
    path = os.path.join(RESULTS, f"exp3_pq_grid_{name}.json")
    if os.path.exists(path):
        return tuple(load_json(f"exp3_pq_grid_{name}.json")["selected_pq"])
    print(f"  (no Exp. 3 result for {name}: using the paper's p, q)")
    return PAPER[name]["pq"]


def run(name, n_seeds=10):
    graph, labels = load_dataset(name)
    print(f"\n=== {name}: {graph}, {labels.shape[1]} labels ===")
    p, q = selected_pq(name)
    pp, pq_ = PAPER[name]["pq"]
    print(f"node2vec p={p}, q={q} (selected by CV); paper p={pp}, q={pq_}")

    runs = {m: [] for m in METHODS}
    timings = {}
    t0 = time.perf_counter()
    spec = spectral_embedding(graph, dim=128)
    timings["Spectral"] = time.perf_counter() - t0

    for seed in range(n_seeds):
        runs["Spectral"].append(evaluate_node_classification(spec, labels, RATIOS, repeats=1, seed=1000 * seed))
        emb, secs = line_embeddings(graph, dim=128, seed=seed, verbose=False)
        timings.setdefault("LINE", []).append({"train_s": secs})
        runs["LINE"].append(evaluate_node_classification(emb, labels, RATIOS, repeats=1, seed=1000 * seed))
        settings = [("DeepWalk", (1, 1)), ("node2vec", (p, q))]
        if (pp, pq_) != (p, q):
            settings.append(("node2vec (paper p,q)", (pp, pq_)))
        for method, (a, b) in settings:
            emb, tm, _ = node2vec_embeddings(graph, p=a, q=b, seed=seed, verbose=False)
            timings.setdefault(method, []).append(tm)
            runs[method].append(evaluate_node_classification(emb, labels, RATIOS, repeats=1, seed=1000 * seed))
        if (pp, pq_) == (p, q):
            runs["node2vec (paper p,q)"] = runs["node2vec"]
        s = {m: np.mean(runs[m][-1][0.5]["macro"]) for m in METHODS if runs[m]}
        print(f"  seed {seed}: Macro-F1@50% " + "  ".join(f"{m} {v:.4f}" for m, v in s.items()), flush=True)

    # ---- aggregate: mean and std over the 10 seeds ---------------------------
    summary = {}
    for method, rlist in runs.items():
        summary[method] = {}
        for ratio in RATIOS:
            micro = np.concatenate([r[ratio]["micro"] for r in rlist])
            macro = np.concatenate([r[ratio]["macro"] for r in rlist])
            summary[method][str(ratio)] = {"micro_mean": micro.mean(), "micro_std": micro.std(),
                                           "macro_mean": macro.mean(), "macro_std": macro.std()}
        s = summary[method]["0.5"]
        ref = PAPER[name].get(method.split(" (")[0])
        print(f"{method:22s} @50%: Micro-F1 {s['micro_mean']:.4f}±{s['micro_std']:.4f}  "
              f"Macro-F1 {s['macro_mean']:.4f}±{s['macro_std']:.4f}   (paper Macro-F1 {ref:.4f})")
    result = {"dataset": name, "pq": [p, q], "paper_pq": [pp, pq_], "seeds": n_seeds,
              "graph": {"nodes": graph.num_nodes, "edges": graph.num_edges, "labels": int(labels.shape[1])},
              "summary": summary, "paper": PAPER[name], "timings": timings}
    save_json(result, f"exp2_classification_{name}.json")
    return result


def plot(result):
    """Figure in the style of Figure 4 of the paper."""
    name, summary, (p, q) = result["dataset"], result["summary"], result["pq"]
    ratios = [float(r) for r in summary["DeepWalk"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    styles = [("Spectral", AQUA, "s"), ("DeepWalk", BLUE, "o"), ("LINE", VIOLET, "D"),
              ("node2vec", ORANGE, "^"), ("node2vec (paper p,q)", MAGENTA, "v")]
    for method, color, marker in styles:
        if method not in summary or (method == "node2vec (paper p,q)" and list(result.get("paper_pq", [])) == [p, q]):
            continue
        for ax, metric in zip(axes, ["micro", "macro"]):
            m = np.array([summary[method][str(r)][f"{metric}_mean"] for r in ratios])
            sd = np.array([summary[method][str(r)][f"{metric}_std"] for r in ratios])
            label = method if method != "node2vec" else f"node2vec (p={p}, q={q})"
            ax.plot(ratios, m, color=color, marker=marker, label=label if ax is axes[0] else None,
                    linestyle="--" if "paper" in method else "-")
            ax.fill_between(ratios, m - sd, m + sd, color=color, alpha=0.15, linewidth=0)
    axes[0].set_ylabel("Micro-F1")
    axes[1].set_ylabel("Macro-F1")
    for ax in axes:
        ax.set_xlabel("fraction of labelled nodes")
    fig.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"{name}: node classification (mean ± std over {result.get('seeds', 3)} seeds)")
    save_fig(fig, f"exp2_classification_{name}.png")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]
    n_seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 10
    for name in args or list(CLASSIFICATION_DATASETS):
        result = load_json(f"exp2_classification_{name}.json") if "--plot-only" in sys.argv else run(name, n_seeds)
        plot(result)
