"""
LINE baseline (Tang et al., WWW 2015), as configured in the node2vec paper (Section 4.2):

  "LINE ... learns d-dimensional feature representations in two separate phases.
   In the first phase, it learns d/2 dimensions by BFS-style simulations over
   immediate neighbors of nodes. In the second phase, it learns the next d/2
   dimensions by sampling nodes strictly at a 2-hop distance from the source nodes."

So we train
  * LINE(1st): one vector u_i per node, an edge (i, j) should have large u_i . u_j
        loss = -log sigmoid(u_i . u_j) - sum_K log sigmoid(-u_i . u_n)
  * LINE(2nd): a vertex vector u_i and a context vector c_j per node
        loss = -log sigmoid(u_i . c_j) - sum_K log sigmoid(-u_i . c_n)
each with d/2 = 64 dimensions, L2-normalise each half (as in the LINE paper) and
concatenate them into the final 128-dimensional feature.

Training follows the reference implementation line.cpp exactly:
  * every step samples ONE edge with probability proportional to its weight
    (alias table over the directed edges, O(1) per sample),
  * K = 5 negatives from P_n(v) ~ deg(v)^0.75,
  * plain SGD, learning rate rho = rho0 * (1 - t / T), rho0 = 0.025 (floor rho0 * 1e-4),
  * Hogwild: all threads update the shared matrices without locks.

Number of samples. node2vec compares all methods under the same sampling budget
K = r * l * |V| (Section 4.2), so by default each order is trained on
r * l * |V| = 800 |V| edge samples. (The LINE paper itself uses billions of samples;
`samples_per_node` can be raised to study that.)
"""
import time

import numba
import numpy as np
from numba import njit, prange

from .alias import build_alias_table_numpy

_MUL = np.uint64(25214903917)
_ADD = np.uint64(11)


@njit(cache=True, inline="always")
def _lcg(r):
    return r * _MUL + _ADD


@njit(cache=True, inline="always")
def _uniform(r):
    return ((r >> np.uint64(16)) & np.uint64(0xFFFFFFFF)) / 4294967296.0


@njit(parallel=True, fastmath=True, cache=True)
def _train_line(src, dst, edge_prob, edge_alias, neg_prob, neg_alias, emb, ctx, order,
                total_samples, negative, rho0, n_threads, seed):
    dim = emb.shape[1]
    E = len(src)
    N = len(neg_prob)
    per_thread = (total_samples + n_threads - 1) // n_threads
    for t in prange(n_threads):
        rnd = np.uint64(seed) * np.uint64(1000003) + np.uint64(t) * np.uint64(7919) + np.uint64(1)
        err = np.zeros(dim, dtype=np.float32)
        for s in range(per_thread):
            rho = rho0 * (1.0 - s / (per_thread + 1.0))
            if rho < rho0 * 1e-4:
                rho = rho0 * 1e-4
            # ---- sample an edge (alias method over edge weights) ----------
            rnd = _lcg(rnd)
            k = int(_uniform(rnd) * E)
            rnd = _lcg(rnd)
            if _uniform(rnd) >= edge_prob[k]:
                k = edge_alias[k]
            u = src[k]
            v = dst[k]
            for j in range(dim):
                err[j] = 0.0
            for d in range(negative + 1):
                if d == 0:
                    target = v
                    label = 1.0
                else:
                    rnd = _lcg(rnd)
                    target = int(_uniform(rnd) * N)
                    rnd = _lcg(rnd)
                    if _uniform(rnd) >= neg_prob[target]:
                        target = neg_alias[target]
                    label = 0.0
                f = 0.0
                if order == 1:
                    for j in range(dim):
                        f += emb[u, j] * emb[target, j]
                else:
                    for j in range(dim):
                        f += emb[u, j] * ctx[target, j]
                if f > 6.0:
                    g = (label - 1.0) * rho
                elif f < -6.0:
                    g = label * rho
                else:
                    g = (label - 1.0 / (1.0 + np.exp(-f))) * rho
                if order == 1:
                    for j in range(dim):
                        err[j] += g * emb[target, j]
                        emb[target, j] += g * emb[u, j]
                else:
                    for j in range(dim):
                        err[j] += g * ctx[target, j]
                        ctx[target, j] += g * emb[u, j]
            for j in range(dim):
                emb[u, j] += err[j]


def _train_order(graph, order, dim, total_samples, negative, rho0, seed, threads):
    adj = graph.adj.tocoo()                       # both directions of every undirected edge
    src = adj.row.astype(np.int32)
    dst = adj.col.astype(np.int32)
    edge_prob, edge_alias = build_alias_table_numpy(adj.data)
    deg = np.asarray(graph.adj.sum(axis=1)).ravel()   # weighted out-degree
    neg_prob, neg_alias = build_alias_table_numpy(np.power(deg, 0.75) + 1e-12)

    rng = np.random.default_rng(seed + 7 * order)
    emb = ((rng.random((graph.num_nodes, dim), dtype=np.float32) - 0.5) / dim).astype(np.float32)
    ctx = np.zeros((graph.num_nodes, dim), dtype=np.float32)
    _train_line(src, dst, edge_prob, edge_alias, neg_prob, neg_alias, emb, ctx, order,
                int(total_samples), int(negative), float(rho0), int(threads), int(seed))
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)


def line_embeddings(graph, dim=128, samples_per_node=800, negative=5, rho0=0.025, seed=0,
                    threads=None, verbose=True):
    """LINE(1st) + LINE(2nd), d/2 dimensions each, concatenated. Returns ((n, dim) array, seconds)."""
    threads = threads or numba.config.NUMBA_NUM_THREADS
    total = samples_per_node * graph.num_nodes
    t0 = time.perf_counter()
    first = _train_order(graph, 1, dim // 2, total, negative, rho0, seed, threads)
    second = _train_order(graph, 2, dim - dim // 2, total, negative, rho0, seed, threads)
    secs = time.perf_counter() - t0
    if verbose:
        print(f"  LINE: 2 x {total / 1e6:.1f}M edge samples in {secs:.1f}s")
    return np.hstack([first, second]), secs
