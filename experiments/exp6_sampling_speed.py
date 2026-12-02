"""
Experiment 6 - Alias sampling vs naive sampling, and scalability on Erdos-Renyi graphs.

Three ways to generate the same node2vec walks:
  * alias (ours)     : precompute one alias table per directed edge, then O(1) per step
  * naive (Numba)    : no precomputation; at every step recompute alpha*w for all
                       neighbours and scan the cumulative sum -> O(deg) per step
  * naive (Python)   : same as above in plain Python (like a first, textbook implementation)

Part A: real datasets, p = 0.25, q = 4 (any p, q != 1 forces 2nd-order tables).
Part B: Erdos-Renyi graphs with average degree 10, n = 10^2 ... 10^6
        (the paper's Figure 6 scalability setting), r = 10, l = 80, d = 128, k = 10.
        As in the paper we time the whole representation learning: sampling
        (preprocessing + walks) and optimisation (Skip-gram). Optimisation is timed
        with the Numba word2vec trainer (12 CPU threads) for every size, and with the
        PyTorch SGD trainer (GPU) up to 10^5 nodes (its small batches make 10^6 take hours).
"""
import time

import common  # noqa: F401
import networkx as nx
import numpy as np
from common import AQUA, BLUE, INK, ORANGE, VIOLET, YELLOW, save_fig, save_json

import matplotlib.pyplot as plt
from src.graph import DATA_FILES, Graph, load_edgelist, load_mat_dataset
from src.pipeline import train_embeddings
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


part_b = {"n": [], "preprocess_s": [], "alias_walks_s": [], "naive_walks_s": [], "table_MB": [],
          "train_word2vec_s": [], "train_sgd_s": []}
train_embeddings(np.zeros((4, 10), dtype=np.int32), 4, trainer="word2vec", verbose=False)   # compile once
for n in [100, 1_000, 10_000, 100_000, 1_000_000]:
    graph = erdos_renyi(n, 10)
    w = Node2VecWalker(graph, P, Q).preprocess()
    walks = w.simulate_walks(R, L)
    w.simulate_walks_naive(R, L)
    _, info = train_embeddings(walks, n, trainer="word2vec", verbose=False)
    sgd_s = train_embeddings(walks, n, trainer="sgd", verbose=False)[1]["train_s"] if n <= 100_000 else None
    for key, val in [("n", n), ("preprocess_s", w.timings["preprocess_s"]), ("alias_walks_s", w.timings["walks_s"]),
                     ("naive_walks_s", w.timings["naive_walks_s"]), ("table_MB", w.table_memory_bytes() / 1e6),
                     ("train_word2vec_s", info["train_s"]), ("train_sgd_s", sgd_s)]:
        part_b[key].append(val)
    print(f"ER n={n:>9,}: prep {w.timings['preprocess_s']:.2f}s  alias walks {w.timings['walks_s']:.2f}s  "
          f"naive walks {w.timings['naive_walks_s']:.2f}s  tables {w.table_memory_bytes() / 1e6:.0f} MB  "
          f"train word2vec {info['train_s']:.1f}s  train sgd {sgd_s if sgd_s is None else round(sgd_s, 1)}s", flush=True)
    del w, graph, walks

save_json({"p": P, "q": Q, "r": R, "l": L, "datasets": part_a, "erdos_renyi": part_b}, "exp6_sampling_speed.json")

fig, ax = plt.subplots(figsize=(7, 4.4))
n = np.array(part_b["n"])
ax.plot(n, part_b["preprocess_s"], color=YELLOW, marker="s", label="alias: preprocessing")
ax.plot(n, part_b["alias_walks_s"], color=BLUE, marker="o", label="alias: walks")
ax.plot(n, part_b["naive_walks_s"], color=ORANGE, marker="^", label="naive: walks")
ax.plot(n, part_b["train_word2vec_s"], color=AQUA, marker="D", label="Skip-gram (word2vec SGD, CPU)")
nn = [x for x, t in zip(n, part_b["train_sgd_s"]) if t is not None]
ax.plot(nn, [t for t in part_b["train_sgd_s"] if t is not None], color=VIOLET, marker="v",
        label="Skip-gram (PyTorch SGD, GPU)")
total = np.array(part_b["preprocess_s"]) + np.array(part_b["alias_walks_s"]) + np.array(part_b["train_word2vec_s"])
ax.plot(n, total, color=INK, marker="o", linewidth=2.5, label="total: sampling + optimisation")
ax.plot(n, n * part_b["alias_walks_s"][-1] / n[-1], color="#898781", linestyle=":", linewidth=1, label="linear reference")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("number of nodes (Erdős–Rényi, average degree 10)")
ax.set_ylabel("seconds")
ax.set_title(f"Scalability: r={R} walks of length {L} per node, p={P}, q={Q}, d=128")
ax.legend(fontsize=7)
save_fig(fig, "exp6_scalability.png")
