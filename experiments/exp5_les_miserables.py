"""
Experiment 5 - Les Misérables case study (Section 4.1, Figure 3 of the paper) + a quantitative extension.

Paper setup: d = 16, embeddings clustered with k-means, nodes coloured by cluster.
  * p = 1, q = 0.5  -> DFS-like -> the paper's colours follow COMMUNITIES (homophily)
  * p = 1, q = 2    -> BFS-like -> the paper's colours follow ROLES (structural equivalence)
The paper's Figure 3 shows 6 clusters for q = 0.5 and 3 for q = 2. Modularity depends on the number of
clusters, so we always compare the two settings with the SAME number of clusters.

The paper only shows pictures. We also MEASURE the two notions for each clustering:
  * modularity        - high when clusters are dense communities       (homophily)
  * degree eta^2      - fraction of the variance of log-degree that the cluster
                        label explains; high when a cluster groups nodes with
                        similar degree / role                            (structural)
and sweep q over {0.25, ..., 4} with 3 and with 6 clusters (5 seeds each).
The graph is tiny (77 nodes, 770 walks) so we train for 20 epochs with small batches.
"""
import common  # noqa: F401
import networkx as nx
import numpy as np
from common import BLUE, CATEGORICAL, INK, INK2, ORANGE, save_fig, save_json

import matplotlib.pyplot as plt
from exp5_helpers import G, cluster, eta_squared, graph, log_deg, modularity, names
from scipy.optimize import linear_sum_assignment
from src.pipeline import node2vec_embeddings

TRAIN = dict(dim=16, num_walks=10, walk_length=80, window=10, epochs=20, verbose=False)
betweenness = nx.betweenness_centrality(G)
print(graph)


# ---- Part A: the two networks of the paper's Figure 3, both with 6 clusters ---
pos = nx.spring_layout(G, seed=3, k=0.35)
show = {"Valjean", "Javert", "Marius", "Cosette", "Thenardier", "Fantine", "Myriel", "Gavroche", "Enjolras", "Fauchelevent"}
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
part_a = {}
k = 6
first = None
for ax, (q, title) in zip(axes, [(0.5, "p=1, q=0.5 (DFS-like), 6 clusters"), (2.0, "p=1, q=2 (BFS-like), 6 clusters")]):
    emb, _, _ = node2vec_embeddings(graph, p=1, q=q, seed=0, **TRAIN)
    labels = cluster(emb, k)
    if first is None:
        first = labels
    else:                                                    # give matching clusters the same colour in both panels
        overlap = np.array([[np.sum((labels == a) & (first == b)) for b in range(k)] for a in range(k)])
        labels = linear_sum_assignment(-overlap)[1][labels]
    part_a[f"q={q}"] = {"k": k, "modularity": modularity(labels), "degree_eta2": eta_squared(log_deg, labels),
                        "clusters": {names[i]: int(labels[i]) for i in range(len(names))}}
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c3c2b7", width=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[40 + 12 * d for d in graph.degrees],
                           node_color=[CATEGORICAL[c] for c in labels], edgecolors="white", linewidths=1.0)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in show}, ax=ax, font_size=8, font_color=INK)
    ax.set_title(f"{title}\nmodularity {part_a[f'q={q}']['modularity']:.2f}, "
                 f"degree η² {part_a[f'q={q}']['degree_eta2']:.2f}", color=INK2)
    ax.axis("off")
    print(f"q={q}: k={k} modularity {part_a[f'q={q}']['modularity']:.3f}  degree-eta2 {part_a[f'q={q}']['degree_eta2']:.3f}")
save_fig(fig, "exp5_lesmis_network.png")

# ---- Part B: sweep q, measure both notions (3 and 6 clusters, 5 seeds) ------
Q = [0.25, 0.5, 1, 2, 4]
bet = np.array([betweenness[n] for n in names])
KEYS = ("modularity", "degree_eta2", "betweenness_eta2")
sweeps = {k: {"q": Q, **{key: [] for key in KEYS}} for k in (3, 6)}
for q in Q:
    embs = [node2vec_embeddings(graph, p=1, q=q, seed=seed, **TRAIN)[0] for seed in range(5)]
    for k, sweep in sweeps.items():
        clusterings = [cluster(emb, k, seed) for seed, emb in enumerate(embs)]
        for key, score in zip(KEYS, (modularity, lambda c: eta_squared(log_deg, c), lambda c: eta_squared(bet, c))):
            vals = [score(c) for c in clusterings]
            sweep[key].append([float(np.mean(vals)), float(np.std(vals))])
        print(f"q={q:<5} k={k}  " + "   ".join(f"{key} {sweep[key][-1][0]:.3f}±{sweep[key][-1][1]:.3f}" for key in KEYS),
              flush=True)
save_json({"part_a": part_a, "sweep": sweeps[6], "sweep_k3": sweeps[3], "train": TRAIN}, "exp5_lesmis.json")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, key, title in [(axes[0], "modularity", "Modularity (do clusters follow communities?)"),
                       (axes[1], "degree_eta2", "Degree η² (do clusters follow node degree?)")]:
    for k, color in [(6, BLUE), (3, ORANGE)]:
        m, sd = np.array(sweeps[k][key]).T
        ax.errorbar(Q, m, yerr=sd, color=color, marker="o", capsize=3, label=f"{k} clusters" if ax is axes[0] else None)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Q, [str(q) for q in Q])
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("q (p = 1)")
    ax.set_title(title, fontsize=10)
fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
fig.suptitle("Les Misérables: the number of clusters matters, q hardly does (mean ± std over 5 seeds)", y=1.05)
save_fig(fig, "exp5_lesmis_q_sweep.png")
