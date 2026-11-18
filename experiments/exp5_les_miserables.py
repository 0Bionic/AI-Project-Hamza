"""
Experiment 5 - Les Misérables case study (Section 4.1, Figure 3 of the paper) + a quantitative extension.

Paper setup: d = 16, embeddings clustered with k-means, nodes coloured by cluster.
  * p = 1, q = 0.5  -> DFS-like -> colours should follow COMMUNITIES (homophily)
  * p = 1, q = 2    -> BFS-like -> colours should follow ROLES (structural equivalence)

The paper only shows pictures. We also MEASURE the two notions for each clustering:
  * modularity        - high when clusters are dense communities       (homophily)
  * degree eta^2      - fraction of the variance of log-degree that the cluster
                        label explains; high when a cluster groups nodes with
                        similar degree / role                            (structural)
and sweep q over {0.25, ..., 4} (5 seeds each).
The graph is tiny (77 nodes, 770 walks) so we train for 20 epochs with small batches.
"""
import common  # noqa: F401
import networkx as nx
import numpy as np
from common import BLUE, CATEGORICAL, INK, INK2, ORANGE, save_fig, save_json

import matplotlib.pyplot as plt
from exp5_helpers import G, cluster, eta_squared, graph, log_deg, modularity, names
from src.pipeline import node2vec_embeddings

TRAIN = dict(dim=16, num_walks=10, walk_length=80, window=10, epochs=20, walks_per_batch=16, verbose=False)
betweenness = nx.betweenness_centrality(G)
print(graph)


# ---- Part A: the two figures of the paper ----------------------------------
pos = nx.spring_layout(G, seed=3, k=0.35)
show = {"Valjean", "Javert", "Marius", "Cosette", "Thenardier", "Fantine", "Myriel", "Gavroche", "Enjolras", "Fauchelevent"}
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
part_a = {}
for ax, (q, k, title) in zip(axes, [(0.5, 6, "p=1, q=0.5 (DFS-like): homophily"),
                                     (2.0, 3, "p=1, q=2 (BFS-like): structural equivalence")]):
    emb, _, _ = node2vec_embeddings(graph, p=1, q=q, seed=0, **TRAIN)
    labels = cluster(emb, k)
    sizes = np.bincount(labels)
    labels = np.argsort(np.argsort(-sizes))[labels]          # cluster 0 = largest -> stable colours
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

# ---- Part B: sweep q, measure both notions (k = 6 everywhere, 5 seeds) ------
Q = [0.25, 0.5, 1, 2, 4]
sweep = {"q": Q, "modularity": [], "degree_eta2": [], "betweenness_eta2": []}
bet = np.array([betweenness[n] for n in names])
for q in Q:
    m, d, b = [], [], []
    for seed in range(5):
        emb, _, _ = node2vec_embeddings(graph, p=1, q=q, seed=seed, **TRAIN)
        labels = cluster(emb, 6, seed)
        m.append(modularity(labels))
        d.append(eta_squared(log_deg, labels))
        b.append(eta_squared(bet, labels))
    for key, vals in [("modularity", m), ("degree_eta2", d), ("betweenness_eta2", b)]:
        sweep[key].append([float(np.mean(vals)), float(np.std(vals))])
    print(f"q={q:<5} modularity {np.mean(m):.3f}±{np.std(m):.3f}   degree-eta2 {np.mean(d):.3f}±{np.std(d):.3f}"
          f"   betweenness-eta2 {np.mean(b):.3f}±{np.std(b):.3f}", flush=True)
save_json({"part_a": part_a, "sweep": sweep, "train": TRAIN}, "exp5_lesmis.json")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, key, color, title in [(axes[0], "modularity", BLUE, "Modularity of k-means clusters (homophily)"),
                              (axes[1], "degree_eta2", ORANGE, "Degree η² of clusters (structural role)")]:
    m = np.array([v[0] for v in sweep[key]])
    s = np.array([v[1] for v in sweep[key]])
    ax.errorbar(Q, m, yerr=s, color=color, marker="o", capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Q, [str(q) for q in Q])
    ax.set_xlabel("q (p = 1)")
    ax.set_title(title, fontsize=10)
fig.suptitle("Les Misérables: how q changes what the clusters capture (k = 6, mean ± std over 5 seeds)", y=1.05)
save_fig(fig, "exp5_lesmis_q_sweep.png")
