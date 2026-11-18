"""
Experiment 5b - Why does q = 2 not give clean "structural role" clusters on Les Misérables?

Hypothesis: with window k = 10 and walks of length 80 on a 77-node graph,
every node's context covers a large part of its community no matter how the
walk is biased, so the Skip-gram objective still mostly learns communities.
A BFS-like bias (high q) can only show up if the context is LOCAL.
Test: vary the window k in {1, 2, 5, 10} for q = 0.5 and q = 2 (p = 1),
and measure modularity (homophily) and degree eta^2 (structural role) of
k-means clusters (6 clusters, 5 seeds).
"""
import common  # noqa: F401
import numpy as np
from common import BLUE, ORANGE, save_fig, save_json

import matplotlib.pyplot as plt
from exp5_helpers import cluster, eta_squared, graph, log_deg, modularity
from src.pipeline import node2vec_embeddings

WINDOWS = [1, 2, 5, 10]
out = {"windows": WINDOWS}
for q in [0.5, 2.0]:
    mods, etas = [], []
    for k in WINDOWS:
        m, d = [], []
        for seed in range(5):
            emb, _, _ = node2vec_embeddings(graph, p=1, q=q, dim=16, num_walks=10, walk_length=80, window=k,
                                            epochs=20, walks_per_batch=16, seed=seed, verbose=False)
            labels = cluster(emb, 6, seed)
            m.append(modularity(labels))
            d.append(eta_squared(log_deg, labels))
        mods.append([float(np.mean(m)), float(np.std(m))])
        etas.append([float(np.mean(d)), float(np.std(d))])
        print(f"q={q} window={k:<3} modularity {np.mean(m):.3f}±{np.std(m):.3f}  degree-eta2 {np.mean(d):.3f}±{np.std(d):.3f}",
              flush=True)
    out[f"q={q}"] = {"modularity": mods, "degree_eta2": etas}
save_json(out, "exp5b_lesmis_window.json")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, key, title in [(axes[0], "modularity", "Modularity (homophily)"),
                       (axes[1], "degree_eta2", "Degree η² (structural role)")]:
    for q, color, marker in [(0.5, BLUE, "o"), (2.0, ORANGE, "^")]:
        v = np.array(out[f"q={q}"][key])
        ax.errorbar(WINDOWS, v[:, 0], yerr=v[:, 1], color=color, marker=marker, capsize=3, label=f"q = {q}")
    ax.set_xticks(WINDOWS)
    ax.set_xlabel("Skip-gram window size k")
    ax.set_title(title, fontsize=10)
axes[0].legend()
fig.suptitle("Les Misérables: effect of the context window (p = 1, 6 clusters, 5 seeds)", y=1.05)
save_fig(fig, "exp5b_lesmis_window.png")
