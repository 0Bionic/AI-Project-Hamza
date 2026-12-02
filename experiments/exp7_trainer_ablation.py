"""
Experiment 7 - Why was our interim node2vec gain on BlogCatalog smaller than the paper's?
Ablation of the Skip-gram training procedure (the walks are identical in every row).

Interim report: SparseAdam (lr 0.01, big batches, fixed window, no subsampling) gave
DeepWalk ~ paper but node2vec well below the paper's 0.2581. The paper trains with word2vec.
We switch on word2vec's ingredients one at a time:

  adam                      interim trainer
  adam + subsample + dynwin the two word2vec corpus tricks, still SparseAdam
  sgd (PyTorch)             our final trainer: plain SGD, lr 0.025 -> 0.0001, subsampling 1e-3,
                            dynamic window, repeated-row cap (src/skipgram.py)
  word2vec (Numba)          one-pair-at-a-time Hogwild SGD exactly like word2vec.c
  word2vec, no subsampling
  word2vec, fixed window

Part A, BlogCatalog: DeepWalk (p = q = 1) and node2vec (p = q = 0.25, the paper's setting),
3 seeds x 2 random 50% splits, Macro- and Micro-F1, all six trainers.
Part B, subsampling on every dataset: the paper does not state the subsampling threshold
(the authors' code inherits gensim's default, 1e-3). Wikipedia is a word co-occurrence graph
with enormous hubs, where subsampling removes most of their context. We compare the PyTorch
SGD trainer with and without subsampling on BlogCatalog, PPI and Wikipedia, using the
paper's (p, q) for each dataset.

Usage:  python experiments/exp7_trainer_ablation.py [--plot-only]
"""
import sys

import common  # noqa: F401
import numpy as np
from common import BLUE, ORANGE, load_json, save_fig, save_json

import matplotlib.pyplot as plt
from src.evaluation import evaluate_node_classification
from src.graph import load_dataset
from src.pipeline import train_embeddings
from src.walker import Node2VecWalker

CONFIGS = [
    ("adam (interim)", dict(trainer="adam")),
    ("adam + subsample + dyn. window", dict(trainer="adam", sample=1e-3, dynamic_window=True)),
    ("sgd, PyTorch (final)", dict(trainer="sgd")),
    ("sgd, PyTorch, no subsampling", dict(trainer="sgd", sample=0)),
    ("word2vec SGD, Numba", dict(trainer="word2vec")),
    ("word2vec, no subsampling", dict(trainer="word2vec", sample=0)),
    ("word2vec, fixed window", dict(trainer="word2vec", dynamic_window=False)),
]
SETTINGS = [("DeepWalk", 1.0, 1.0), ("node2vec", 0.25, 0.25)]
SEEDS = (0, 1, 2)


def run():
    graph, labels = load_dataset("blogcatalog")
    res = {c: {s: {"micro": [], "macro": [], "train_s": []} for s, _, _ in SETTINGS} for c, _ in CONFIGS}
    for setting, p, q in SETTINGS:
        walker = Node2VecWalker(graph, p, q).preprocess()
        for seed in SEEDS:
            walks = walker.simulate_walks(10, 80, seed=seed)
            for cname, kw in CONFIGS:
                kw = dict(kw)
                trainer = kw.pop("trainer")
                emb, info = train_embeddings(walks, graph.num_nodes, trainer=trainer, seed=seed, verbose=False, **kw)
                r = evaluate_node_classification(emb, labels, (0.5,), repeats=2, seed=100 * seed)[0.5]
                res[cname][setting]["micro"] += r["micro"]
                res[cname][setting]["macro"] += r["macro"]
                res[cname][setting]["train_s"].append(info["train_s"])
                print(f"{setting} seed {seed} {cname:32s} Macro-F1 {np.mean(r['macro']):.4f}  "
                      f"Micro-F1 {np.mean(r['micro']):.4f}  ({info['train_s']:.0f}s)", flush=True)
        del walker
    summary = {}
    for cname, _ in CONFIGS:
        summary[cname] = {}
        for setting, _, _ in SETTINGS:
            d = res[cname][setting]
            summary[cname][setting] = {"macro_mean": float(np.mean(d["macro"])), "macro_std": float(np.std(d["macro"])),
                                       "micro_mean": float(np.mean(d["micro"])), "micro_std": float(np.std(d["micro"])),
                                       "train_s": float(np.mean(d["train_s"]))}
        dw, nv = summary[cname]["DeepWalk"]["macro_mean"], summary[cname]["node2vec"]["macro_mean"]
        summary[cname]["gain_pct"] = 100 * (nv - dw) / dw
        print(f"{cname:32s} DeepWalk {dw:.4f}  node2vec {nv:.4f}  gain {summary[cname]['gain_pct']:+.1f}%")
    part_b = run_subsampling()
    save_json({"summary": summary, "paper": {"DeepWalk": 0.2110, "node2vec": 0.2581, "gain_pct": 22.3},
               "subsampling": part_b}, "exp7_trainer_ablation.json")
    return summary


PAPER_PQ = {"blogcatalog": (0.25, 0.25), "ppi": (4.0, 1.0), "wikipedia": (4.0, 0.5)}
PAPER_T2 = {"blogcatalog": (0.2110, 0.2581), "ppi": (0.1768, 0.1791), "wikipedia": (0.1274, 0.1552)}


def run_subsampling():
    out = {}
    for name, (p, q) in PAPER_PQ.items():
        graph, labels = load_dataset(name)
        out[name] = {"paper": {"DeepWalk": PAPER_T2[name][0], "node2vec": PAPER_T2[name][1]}, "pq": [p, q]}
        for setting, a, b in [("DeepWalk", 1.0, 1.0), ("node2vec", p, q)]:
            walker = Node2VecWalker(graph, a, b).preprocess()
            for sample in (1e-3, 0.0):
                ma = []
                for seed in SEEDS:
                    walks = walker.simulate_walks(10, 80, seed=seed)
                    emb, _ = train_embeddings(walks, graph.num_nodes, trainer="sgd", seed=seed, verbose=False,
                                              sample=sample)
                    ma += evaluate_node_classification(emb, labels, (0.5,), repeats=2, seed=100 * seed)[0.5]["macro"]
                out[name][f"{setting}, sample={sample:g}"] = [float(np.mean(ma)), float(np.std(ma))]
                print(f"{name} {setting} sample={sample:g}: Macro-F1 {np.mean(ma):.4f}", flush=True)
            del walker
    return out


def plot(summary):
    names = [c for c, _ in CONFIGS]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, (setting, color) in enumerate([("DeepWalk", BLUE), ("node2vec", ORANGE)]):
        m = [summary[c][setting]["macro_mean"] for c in names]
        s = [summary[c][setting]["macro_std"] for c in names]
        ax.barh(y + (k - 0.5) * 0.38, m, xerr=s, height=0.36, color=color, label=setting)
    ax.axvline(0.2110, color=BLUE, linestyle="--", linewidth=1, label="paper DeepWalk")
    ax.axvline(0.2581, color=ORANGE, linestyle="--", linewidth=1, label="paper node2vec")
    ax.set_yticks(y, [f"{c}  ({summary[c]['gain_pct']:+.1f}%)" for c in names])
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 at 50% labelled (BlogCatalog)")
    ax.set_xlim(0.12, 0.28)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Skip-gram trainer ablation (node2vec gain over DeepWalk in brackets)", fontsize=10)
    save_fig(fig, "exp7_trainer_ablation.png")


def plot_subsampling(out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (name, d) in zip(axes, out.items()):
        x = np.arange(2)
        for k, (sample, color) in enumerate([("0.001", BLUE), ("0", ORANGE)]):
            vals = [d[f"{s}, sample={sample}"] for s in ("DeepWalk", "node2vec")]
            ax.bar(x + (k - 0.5) * 0.36, [v[0] for v in vals], yerr=[v[1] for v in vals], width=0.34, color=color,
                   label=f"subsampling {sample}" if name == "blogcatalog" else None)
        ax.scatter(x, [d["paper"]["DeepWalk"], d["paper"]["node2vec"]], color="black", marker="_", s=400, zorder=3,
                   label="paper" if name == "blogcatalog" else None)
        ax.set_xticks(x, ["DeepWalk", f"node2vec {d['pq'][0]:g},{d['pq'][1]:g}"])
        ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("Macro-F1 at 50% labelled")
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Effect of word2vec's frequent-node subsampling (PyTorch SGD trainer, 3 seeds)", y=1.03)
    save_fig(fig, "exp7_subsampling.png")


if __name__ == "__main__":
    plot(load_json("exp7_trainer_ablation.json")["summary"] if "--plot-only" in sys.argv else run())
    plot_subsampling(load_json("exp7_trainer_ablation.json")["subsampling"])
