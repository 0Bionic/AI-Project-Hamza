"""
Experiment 6 - Alias sampling vs naive sampling, and scalability on Erdos-Renyi graphs.

Three ways to generate the same node2vec walks:
  * alias (ours)     : precompute one alias table per directed edge, then O(1) per step
  * naive (Numba)    : no precomputation; at every step recompute alpha*w for all
                       neighbours and scan the cumulative sum -> O(deg) per step
  * naive (Python)   : same as above in plain Python (like a first, textbook implementation)

Part A: real datasets, p = 0.25, q = 4 (any p, q != 1 forces 2nd-order tables).
Part B: Erdos-Renyi graphs with average degree 10, n = 10^3 ... 10^6
        (the paper's Figure 6 scalability setting), r = 10, l = 80.
"""
import time

import common  # noqa: F401
import networkx as nx
import numpy as np
from common import BLUE, ORANGE, YELLOW, save_fig, save_json

import matplotlib.pyplot as plt
from src.graph import DATA_FILES, Graph, load_edgelist, load_mat_dataset
from src.walker import Node2VecWalker

P, Q, R, L = 0.25, 4.0, 10, 80

# warm-up: compile all Numba functions once so compile time is not measured
_w = Node2VecWalker(Graph.from_networkx(nx.karate_club_graph(), weighted=False), P, Q).preprocess()
_w.simulate_walks(1, 10)
_w.simulate_walks_naive(1, 10)

# ---- Part A ----------------------------------------------------------------
datasets = {
    "PPI": load_mat_dataset(DATA_FILES["ppi"])[0],
    "Facebook": load_edgelist(DATA_FILES["facebook"]),
    "BlogCatalog": load_mat_dataset(DATA_FILES["blogcatalog"])[0],
}
part_a = {}
for name, graph in datasets.items():
    w = Node2VecWalker(graph, P, Q).preprocess()
    walks = w.simulate_walks(R, L)
    steps = walks.size
    w.simulate_walks_naive(R, L)
    # plain Python is far too slow for all walks: time 300 walks and extrapolate
    starts = np.random.default_rng(0).choice(graph.num_nodes, 300, replace=False)
    t0 = time.perf_counter()
    py_walks = w.simulate_walks_python(starts, walk_length=L)
    py_steps_per_s = sum(len(x) - 1 for x in py_walks) / (time.perf_counter() - t0)

    part_a[name] = {
        "nodes": graph.num_nodes, "edges": graph.num_edges,
        "sum_deg_sq_M": float((graph.degrees.astype(np.float64) ** 2).sum() / 1e6),
        "alias_preprocess_s": w.timings["preprocess_s"],
        "alias_table_MB": w.table_memory_bytes() / 1e6,
        "alias_walks_s": w.timings["walks_s"],
        "naive_walks_s": w.timings["naive_walks_s"],
        "alias_steps_per_s": steps / w.timings["walks_s"],
        "naive_steps_per_s": steps / w.timings["naive_walks_s"],
        "python_steps_per_s": py_steps_per_s,
        "python_projected_s": steps / py_steps_per_s,
    }
    a = part_a[name]
    print(f"{name:12s} tables {a['alias_table_MB']:7.0f} MB, prep {a['alias_preprocess_s']:5.2f}s | walks: "
          f"alias {a['alias_walks_s']:6.2f}s  naive {a['naive_walks_s']:6.2f}s  python ~{a['python_projected_s']:7.0f}s "
          f"(projected) | steps/s alias {a['alias_steps_per_s']:.2e} naive {a['naive_steps_per_s']:.2e} "
          f"python {a['python_steps_per_s']:.2e}", flush=True)
    del w

# ---- Part B ----------------------------------------------------------------
def erdos_renyi(n, avg_degree, seed=0):
    rng = np.random.default_rng(seed)
    m = n * avg_degree // 2
    edges = rng.integers(0, n, size=(m, 2))
    edges = edges[edges[:, 0] != edges[:, 1]]
    return Graph.from_edge_array(edges, n)


part_b = {"n": [], "preprocess_s": [], "alias_walks_s": [], "naive_walks_s": [], "table_MB": []}
for n in [1_000, 10_000, 100_000, 1_000_000]:
    graph = erdos_renyi(n, 10)
    w = Node2VecWalker(graph, P, Q).preprocess()
    w.simulate_walks(R, L)
    w.simulate_walks_naive(R, L)
    for key, val in [("n", n), ("preprocess_s", w.timings["preprocess_s"]), ("alias_walks_s", w.timings["walks_s"]),
                     ("naive_walks_s", w.timings["naive_walks_s"]), ("table_MB", w.table_memory_bytes() / 1e6)]:
        part_b[key].append(val)
    print(f"ER n={n:>9,}: prep {w.timings['preprocess_s']:.2f}s  alias walks {w.timings['walks_s']:.2f}s  "
          f"naive walks {w.timings['naive_walks_s']:.2f}s  tables {w.table_memory_bytes() / 1e6:.0f} MB", flush=True)
    del w, graph

save_json({"p": P, "q": Q, "r": R, "l": L, "datasets": part_a, "erdos_renyi": part_b}, "exp6_sampling_speed.json")

fig, ax = plt.subplots(figsize=(6, 3.8))
n = np.array(part_b["n"])
ax.plot(n, part_b["preprocess_s"], color=YELLOW, marker="s", label="alias: preprocessing")
ax.plot(n, part_b["alias_walks_s"], color=BLUE, marker="o", label="alias: walks")
ax.plot(n, part_b["naive_walks_s"], color=ORANGE, marker="^", label="naive: walks")
ax.plot(n, n * part_b["alias_walks_s"][-1] / n[-1], color="#898781", linestyle=":", linewidth=1, label="linear reference")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("number of nodes (Erdős–Rényi, average degree 10)")
ax.set_ylabel("seconds")
ax.set_title(f"Scalability: r={R} walks of length {L} per node, p={P}, q={Q}")
ax.legend()
save_fig(fig, "exp6_scalability.png")
