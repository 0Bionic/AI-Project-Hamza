"""
Experiment 1 - Does our walker really implement the node2vec rule?

Toy graph from Figure 2 of the paper: the walk has just moved t -> v.
  x = t      : distance 0  -> weight 1/p
  x = x1     : distance 1  -> weight 1      (x1 is also a neighbour of t)
  x = x2, x3 : distance 2  -> weight 1/q
We sample 200,000 next steps from the precomputed alias table of edge (t -> v)
and compare the empirical frequencies with the exact formula.
"""
import common  # noqa: F401  (sets up paths + plot style)
import networkx as nx
import numpy as np
from common import BLUE, INK2, ORANGE, save_fig, save_json

import matplotlib.pyplot as plt
from src.graph import Graph
from src.walker import Node2VecWalker

G = nx.Graph()
G.add_edges_from([("t", "v"), ("t", "x1"), ("v", "x1"), ("v", "x2"), ("v", "x3"), ("x2", "x4")])
graph = Graph.from_networkx(G, weighted=False)
t, v = graph.node_names.index("t"), graph.node_names.index("v")

settings = [(1, 1, "p=1, q=1 (DeepWalk)"), (4, 0.25, "p=4, q=0.25 (DFS-like)"),
            (0.25, 4, "p=0.25, q=4 (BFS-like)"), (1, 2, "p=1, q=2")]
results = []
fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
for ax, (p, q, title) in zip(axes, settings):
    walker = Node2VecWalker(graph, p=p, q=q)
    walker.second_order = True
    walker.preprocess()
    nbrs, exact = walker.transition_probs(t, v)
    samples = walker.sample_next_from_tables(t, v, 200_000, seed=1)
    empirical = np.array([(samples == x).mean() for x in nbrs])
    names = [graph.node_names[x] for x in nbrs]
    results.append({"p": p, "q": q, "neighbors": names, "exact": exact.tolist(),
                    "empirical": empirical.tolist(), "max_abs_error": float(np.abs(exact - empirical).max())})
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, exact, width=0.38, color=BLUE, label="exact  α·w / Z")
    ax.bar(xs + 0.2, empirical, width=0.38, color=ORANGE, label="sampled (alias table)")
    ax.set_xticks(xs, names)
    ax.set_title(title, color=INK2)
    print(f"{title:28s} exact={np.round(exact, 3)} sampled={np.round(empirical, 3)}")
axes[0].set_ylabel("P(next node | t → v)")
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Next-step distribution after the walk moved t → v (200k samples)", y=1.03)
save_fig(fig, "exp1_walk_sanity.png")
save_json(results, "exp1_walk_sanity.json")
