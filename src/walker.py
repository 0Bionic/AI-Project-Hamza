"""
node2vec 2nd-order biased random walks (Phase 1 + Phase 2 of Algorithm 1 in the paper).

THE RULE (Section 3.2.2 of the paper)
  The walk just moved t -> v. It now picks the next node x among v's
  neighbours with probability proportional to   alpha_pq(t, x) * w(v, x)  where

        alpha = 1/p   if d(t, x) == 0   (x == t, step back)
        alpha = 1     if d(t, x) == 1   (x is also a neighbour of t: stay close)
        alpha = 1/q   if d(t, x) == 2   (x is NOT a neighbour of t: move away)

  p small  -> walk likes to backtrack (stays local).
  q > 1    -> walk prefers nodes near t -> BFS-like -> structural equivalence.
  q < 1    -> walk prefers moving outward -> DFS-like -> homophily.
  p = q = 1 -> uniform random walk = DeepWalk.

WHY ALIAS TABLES PER EDGE
  The next-step distribution depends on the pair (t, v), i.e. on the directed
  edge we just used. So we precompute one alias table for every directed edge
  (t -> v), with deg(v) entries. After that, every step of every walk costs
  O(1): one random int + one random float.
  Memory cost: sum over edges (t->v) of deg(v) = sum_v deg(v)^2 entries
  (369 million for BlogCatalog, ~3 GB with float32 + int32 storage).

  The very first step of a walk has no previous node, so it uses a normal
  1st-order table per node (probability proportional to w(v, x)).

HOW THE EDGE ID IS TRACKED (the trick that makes lookups O(1))
  In CSR, position j in `indices` is the directed edge (row -> indices[j]).
  When the walk at node v samples "neighbour number k", the edge it walks along
  has id e = indptr[v] + k. That same id e is exactly the index of the alias
  table needed for the NEXT step. No dictionary, no search.
"""
import time

import numpy as np
from numba import njit, prange

from .alias import alias_draw, build_alias_table


# ---------------------------------------------------------------------------
# The core formula: alpha(t, x) * w(v, x) for every neighbour x of v
# ---------------------------------------------------------------------------
@njit(cache=True)
def unnormalized_weights(indptr, indices, weights, t, v, p, q, out):
    """Fast version of Node2VecWalker.get_unnormalized_weights (writes into `out`).

    t = previous node, v = current node. For every neighbour x of v we need to know
    "is x also a neighbour of t?". Neighbour lists are stored sorted, so we look x up
    in t's list with a binary search (np.searchsorted).
    """
    t_neighbors = indices[indptr[t]:indptr[t + 1]]       # sorted neighbour list of t
    k = 0
    for pos in range(indptr[v], indptr[v + 1]):          # every neighbour x of v
        x = indices[pos]
        w = weights[pos]
        i = np.searchsorted(t_neighbors, x)              # where x would sit in t's list
        x_is_neighbor_of_t = i < len(t_neighbors) and t_neighbors[i] == x
        if x == t:
            out[k] = w / p                               # d(t, x) = 0: go back
        elif x_is_neighbor_of_t:
            out[k] = w                                   # d(t, x) = 1: stay close to t
        else:
            out[k] = w / q                               # d(t, x) = 2: move away from t
        k += 1


# ---------------------------------------------------------------------------
# Phase 1: preprocessing (build all alias tables)
# ---------------------------------------------------------------------------
@njit(cache=True)
def build_node_tables(indptr, weights, prob, alias):
    """1st-order tables: one per node, P(x | v) proportional to w(v, x)."""
    n = len(indptr) - 1
    for v in range(n):
        a, b = indptr[v], indptr[v + 1]
        if b > a:
            w = weights[a:b]
            build_alias_table(w / w.sum(), prob[a:b], alias[a:b])


@njit(parallel=True, cache=True)
def build_edge_tables(indptr, indices, weights, p, q, offsets, prob, alias):
    """2nd-order tables: one per directed edge e = (t -> v), stored in
    prob/alias[offsets[e] : offsets[e+1]] (deg(v) entries).
    prange = the outer loop runs on all CPU cores in parallel (edges are independent)."""
    n = len(indptr) - 1
    for t in prange(n):
        for e in range(indptr[t], indptr[t + 1]):
            v = indices[e]
            deg_v = indptr[v + 1] - indptr[v]
            unnorm = np.empty(deg_v)
            unnormalized_weights(indptr, indices, weights, t, v, p, q, unnorm)
            build_alias_table(unnorm / unnorm.sum(),
                              prob[offsets[e]:offsets[e + 1]],
                              alias[offsets[e]:offsets[e + 1]])


# ---------------------------------------------------------------------------
# Phase 2: the walks themselves
# ---------------------------------------------------------------------------
@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)       # Numba has its own random generator; seed it here.


@njit(cache=True)
def simulate_walks_alias(indptr, indices, node_prob, node_alias,
                         edge_offsets, edge_prob, edge_alias,
                         start_nodes, walk_length, second_order):
    """One walk per entry of start_nodes. Returns an int32 array (num_walks, walk_length).
    A walk that gets stuck (isolated start node) is padded with -1."""
    walks = np.full((len(start_nodes), walk_length), -1, dtype=np.int32)
    for w in range(len(start_nodes)):
        cur = start_nodes[w]
        walks[w, 0] = cur
        deg = indptr[cur + 1] - indptr[cur]
        if deg == 0 or walk_length < 2:
            continue
        # first step: no previous node -> 1st-order table of `cur`
        k = alias_draw(node_prob, node_alias, indptr[cur], deg)
        e = indptr[cur] + k                 # id of the directed edge cur -> next
        cur = indices[e]
        walks[w, 1] = cur
        for step in range(2, walk_length):
            deg = indptr[cur + 1] - indptr[cur]
            if second_order:
                k = alias_draw(edge_prob, edge_alias, edge_offsets[e], deg)   # table of edge (prev -> cur)
            else:
                k = alias_draw(node_prob, node_alias, indptr[cur], deg)        # DeepWalk: 1st order
            e = indptr[cur] + k
            cur = indices[e]
            walks[w, step] = cur
    return walks


@njit(cache=True)
def simulate_walks_naive(indptr, indices, weights, p, q, start_nodes, walk_length):
    """Same walks WITHOUT precomputation: at every step recompute the
    unnormalised weights (O(deg(v)+deg(t))) and sample by scanning the
    cumulative sum (O(deg(v))). Used only for the alias-vs-naive study."""
    walks = np.full((len(start_nodes), walk_length), -1, dtype=np.int32)
    max_deg = np.max(indptr[1:] - indptr[:-1])
    buf = np.empty(max_deg)
    for w in range(len(start_nodes)):
        prev = -1
        cur = start_nodes[w]
        walks[w, 0] = cur
        for step in range(1, walk_length):
            a, b = indptr[cur], indptr[cur + 1]
            deg = b - a
            if deg == 0:
                break
            if prev == -1:
                for k in range(deg):
                    buf[k] = weights[a + k]
            else:
                unnormalized_weights(indptr, indices, weights, prev, cur, p, q, buf)
            total = 0.0
            for k in range(deg):
                total += buf[k]
            r = np.random.random() * total
            k = 0
            acc = buf[0]
            while acc < r and k < deg - 1:
                k += 1
                acc += buf[k]
            prev = cur
            cur = indices[a + k]
            walks[w, step] = cur
    return walks


# ---------------------------------------------------------------------------
# A friendly class that ties everything together
# ---------------------------------------------------------------------------
class Node2VecWalker:
    """
    walker = Node2VecWalker(graph, p=0.25, q=0.25)
    walker.preprocess()                                      # Phase 1
    walks = walker.simulate_walks(num_walks=10, walk_length=80)   # Phase 2
    """

    def __init__(self, graph, p=1.0, q=1.0):
        self.graph = graph
        self.p = float(p)
        self.q = float(q)
        # p = q = 1 makes every alpha equal to 1, so the 2nd-order tables would
        # be identical to the 1st-order ones. We skip building them (saves GBs).
        self.second_order = not (self.p == 1.0 and self.q == 1.0)
        self.timings = {}

    # ---- readable reference version of the transition rule -----------------
    def get_unnormalized_weights(self, t, v):
        """alpha(t, x) * w(v, x) for all neighbours x of v (plain Python, slow).
        t: previous node, v: current node. Used in tests and for explanation."""
        neighbors = self.graph.neighbors(v)
        weights = self.graph.neighbor_weights(v)
        t_neighbors = set(self.graph.neighbors(t).tolist())
        unnormalized = []
        for x, w in zip(neighbors, weights):
            if x == t:
                unnormalized.append(w / self.p)        # distance 0: going back
            elif x in t_neighbors:
                unnormalized.append(w)                 # distance 1: stay near t
            else:
                unnormalized.append(w / self.q)        # distance 2: explore outward
        return neighbors, np.array(unnormalized)

    def transition_probs(self, t, v):
        """Exact normalised next-step distribution after walking t -> v."""
        neighbors, unnorm = self.get_unnormalized_weights(t, v)
        return neighbors, unnorm / unnorm.sum()

    # ---- Phase 1 ------------------------------------------------------------
    def preprocess(self):
        g = self.graph
        t0 = time.perf_counter()
        self.node_prob = np.empty(len(g.indices), dtype=np.float64)
        self.node_alias = np.empty(len(g.indices), dtype=np.int32)
        build_node_tables(g.indptr, g.weights, self.node_prob, self.node_alias)

        if self.second_order:
            # table for edge e = (t -> v) has deg(v) entries
            sizes = g.degrees[g.indices].astype(np.int64)
            self.edge_offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
            np.cumsum(sizes, out=self.edge_offsets[1:])
            total = int(self.edge_offsets[-1])
            self.edge_prob = np.empty(total, dtype=np.float32)    # float32/int32 halve the memory
            self.edge_alias = np.empty(total, dtype=np.int32)
            build_edge_tables(g.indptr, g.indices, g.weights, self.p, self.q,
                              self.edge_offsets, self.edge_prob, self.edge_alias)
        else:
            self.edge_offsets = np.zeros(1, dtype=np.int64)
            self.edge_prob = np.zeros(1, dtype=np.float32)
            self.edge_alias = np.zeros(1, dtype=np.int32)
        self.timings["preprocess_s"] = time.perf_counter() - t0
        return self

    def table_memory_bytes(self):
        return (self.node_prob.nbytes + self.node_alias.nbytes + self.edge_offsets.nbytes
                + self.edge_prob.nbytes + self.edge_alias.nbytes)

    # ---- Phase 2 ------------------------------------------------------------
    def make_start_nodes(self, num_walks, rng):
        """r rounds; in each round every node starts one walk, in shuffled order."""
        return np.concatenate([rng.permutation(self.graph.num_nodes) for _ in range(num_walks)]).astype(np.int64)

    def simulate_walks(self, num_walks=10, walk_length=80, seed=0):
        if not hasattr(self, "node_prob"):
            self.preprocess()
        rng = np.random.default_rng(seed)
        _seed_numba(seed)
        start_nodes = self.make_start_nodes(num_walks, rng)
        g = self.graph
        t0 = time.perf_counter()
        walks = simulate_walks_alias(g.indptr, g.indices, self.node_prob, self.node_alias,
                                     self.edge_offsets, self.edge_prob, self.edge_alias,
                                     start_nodes, walk_length, self.second_order)
        self.timings["walks_s"] = time.perf_counter() - t0
        return walks

    def simulate_walks_naive(self, num_walks=10, walk_length=80, seed=0):
        rng = np.random.default_rng(seed)
        _seed_numba(seed)
        start_nodes = self.make_start_nodes(num_walks, rng)
        g = self.graph
        t0 = time.perf_counter()
        walks = simulate_walks_naive(g.indptr, g.indices, g.weights, self.p, self.q, start_nodes, walk_length)
        self.timings["naive_walks_s"] = time.perf_counter() - t0
        return walks

    def simulate_walks_python(self, start_nodes, walk_length=80, seed=0):
        """Pure-Python naive walker (no Numba), one walk per start node.
        Only used to show the speed difference."""
        rng = np.random.default_rng(seed)
        walks = []
        for start in start_nodes:
            walk = [int(start)]
            while len(walk) < walk_length:
                cur = walk[-1]
                nbrs = self.graph.neighbors(cur)
                if len(nbrs) == 0:
                    break
                if len(walk) == 1:
                    probs = self.graph.neighbor_weights(cur)
                else:
                    nbrs, probs = self.get_unnormalized_weights(walk[-2], cur)
                walk.append(int(rng.choice(nbrs, p=probs / probs.sum())))
            walks.append(walk)
        return walks

    # ---- used by the sanity-check experiment --------------------------------
    def sample_next_from_tables(self, t, v, num_samples, seed=0):
        """Draw `num_samples` next nodes after walking t -> v, using the alias table."""
        g = self.graph
        nbrs_t = g.neighbors(t)
        e = g.indptr[t] + int(np.searchsorted(nbrs_t, v))     # id of directed edge t -> v
        assert g.indices[e] == v, "t and v must be adjacent"
        _seed_numba(seed)
        ks = _draw_many(self.edge_prob, self.edge_alias, self.edge_offsets[e], g.degrees[v], num_samples)
        return g.neighbors(v)[ks]


@njit(cache=True)
def _draw_many(prob, alias, start, K, n):
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = alias_draw(prob, alias, start, K)
    return out
