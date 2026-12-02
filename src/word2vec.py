"""
Phase 3, paper-faithful version: Skip-gram with negative sampling trained with
plain SGD exactly the way word2vec does it (Mikolov et al. 2013).

The node2vec authors' reference code (github.com/aditya-grover/node2vec, linked
from snap.stanford.edu/node2vec) feeds the walks to word2vec (via gensim) with

    size=d, window=k, min_count=0, sg=1, iter=1        and gensim's defaults
    alpha=0.025 -> min_alpha=0.0001 (linear decay), negative=5,
    sample=1e-3 (subsampling of frequent nodes), noise ~ count^0.75,
    dynamic ("reduced") window.

This module re-implements that training loop from scratch in Numba (no gensim),
so that our numbers are produced by the same optimisation procedure as the
paper's. `src/skipgram.py` (SparseAdam on the GPU) is kept as an alternative.

THE THREE word2vec DETAILS THAT DIFFER FROM THE GPU TRAINER
  1. Subsampling of frequent nodes. A node with corpus frequency f (count / total)
     is kept with probability  (sqrt(f / s) + 1) * s / f,  s = 1e-3  (gensim's
     formula). Dropped nodes are removed from the walk BEFORE windows are formed,
     so hubs are down-weighted and the effective window reaches further.
  2. Dynamic window. For every centre position a random b in [0, k) is drawn and
     the window used is k - b, so nearer context is sampled more often
     (weight (k - |offset| + 1) / k).
  3. Plain SGD, one (centre, context) pair at a time, learning rate decaying
     linearly from 0.025 to 0.0001 over the whole corpus.

UPDATE RULE (word2vec.c, skip-gram + negative sampling)
  for the input vector  h = syn0[context]  and targets {centre (label 1), K negatives (label 0)}:
      g        = (label - sigmoid(h . syn1[target])) * alpha
      neu1e   += g * syn1[target]
      syn1[target] += g * h
  syn0[context] += neu1e
  sigmoid is clipped at |x| > 6 as in word2vec.c (MAX_EXP).

PARALLELISM
  Like word2vec/gensim we use "Hogwild" SGD: T threads each process a contiguous
  block of walks and update the shared matrices without locks. Each thread
  decays its own learning rate over its own share of the corpus, which is the
  same schedule as word2vec's global word counter. Random numbers come from
  word2vec's own linear congruential generator, one stream per thread.
"""
import time

import numba
import numpy as np
from numba import njit, prange

_MUL = np.uint64(25214903917)
_ADD = np.uint64(11)
_MAX_EXP = 6.0


@njit(cache=True, inline="always")
def _lcg(r):
    return r * _MUL + _ADD


@njit(parallel=True, fastmath=True, cache=True)
def _train_sgns(walks, keep_prob, cum_noise, syn0, syn1, window, negative,
                alpha0, min_alpha, epochs, n_threads, seed, dynamic_window):
    W, L = walks.shape
    dim = syn0.shape[1]
    chunk = (W + n_threads - 1) // n_threads
    noise_total = cum_noise[-1]
    pair_counts = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        rnd = np.uint64(seed) * np.uint64(1000003) + np.uint64(t) * np.uint64(7919) + np.uint64(1)
        neu1e = np.zeros(dim, dtype=np.float32)
        sent = np.empty(L, dtype=np.int32)
        lo = t * chunk
        hi = min(W, lo + chunk)
        n_mine = hi - lo
        if n_mine <= 0:
            continue
        npairs = 0
        for ep in range(epochs):
            for w in range(lo, hi):
                progress = (ep * n_mine + (w - lo)) / (epochs * n_mine)
                alpha = alpha0 - (alpha0 - min_alpha) * progress
                if alpha < min_alpha:
                    alpha = min_alpha
                # ---- 1. subsample frequent nodes ---------------------------
                n = 0
                for i in range(L):
                    v = walks[w, i]
                    if v < 0:
                        break
                    if keep_prob[v] < 1.0:
                        rnd = _lcg(rnd)
                        if keep_prob[v] < (rnd & np.uint64(0xFFFF)) / 65536.0:
                            continue
                    sent[n] = v
                    n += 1
                # ---- 2. skip-gram pairs with a dynamic window ---------------
                for pos in range(n):
                    centre = sent[pos]
                    b = 0
                    if dynamic_window:
                        rnd = _lcg(rnd)
                        b = int(rnd % np.uint64(window))
                    start = max(0, pos - window + b)
                    end = min(n, pos + window + 1 - b)
                    for c in range(start, end):
                        if c == pos:
                            continue
                        l1 = sent[c]                      # input vector = context node
                        for j in range(dim):
                            neu1e[j] = 0.0
                        # ---- 3. one positive + K negatives, plain SGD --------
                        for d in range(negative + 1):
                            if d == 0:
                                target = centre
                                label = 1.0
                            else:
                                rnd = _lcg(rnd)
                                r = ((rnd >> np.uint64(16)) & np.uint64(0xFFFFFFFF)) / 4294967296.0
                                target = np.searchsorted(cum_noise, r * noise_total, side="right")
                                if target >= len(cum_noise):
                                    target = len(cum_noise) - 1
                                if target == centre:
                                    continue
                                label = 0.0
                            f = 0.0
                            for j in range(dim):
                                f += syn0[l1, j] * syn1[target, j]
                            if f > _MAX_EXP:
                                g = (label - 1.0) * alpha
                            elif f < -_MAX_EXP:
                                g = label * alpha
                            else:
                                g = (label - 1.0 / (1.0 + np.exp(-f))) * alpha
                            for j in range(dim):
                                neu1e[j] += g * syn1[target, j]
                                syn1[target, j] += g * syn0[l1, j]
                        for j in range(dim):
                            syn0[l1, j] += neu1e[j]
                        npairs += 1
        pair_counts[t] = npairs
    return pair_counts.sum()


def keep_probabilities(counts, sample):
    """gensim/word2vec subsampling: P(keep v) = (sqrt(f/s) + 1) * s / f, capped at 1."""
    counts = counts.astype(np.float64)
    if sample <= 0:
        return np.ones(len(counts))
    threshold = sample * counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (np.sqrt(counts / threshold) + 1.0) * threshold / counts
    p[counts == 0] = 1.0
    return np.minimum(p, 1.0)


def train_word2vec(walks, num_nodes, dim=128, window=10, num_negatives=5, epochs=1,
                   alpha=0.025, min_alpha=0.0001, sample=1e-3, dynamic_window=True,
                   ns_exponent=0.75, seed=0, threads=None, verbose=True):
    """word2vec-style SGNS on the walks. Returns (embeddings (n, dim) float32, info dict)."""
    walks = np.ascontiguousarray(walks, dtype=np.int32)
    threads = threads or numba.config.NUMBA_NUM_THREADS
    t0 = time.perf_counter()

    counts = np.bincount(walks[walks >= 0].ravel(), minlength=num_nodes)
    keep = keep_probabilities(counts, sample)
    noise = counts.astype(np.float64) ** ns_exponent
    cum_noise = np.cumsum(noise)

    rng = np.random.default_rng(seed)
    syn0 = ((rng.random((num_nodes, dim), dtype=np.float32) - 0.5) / dim).astype(np.float32)
    syn1 = np.zeros((num_nodes, dim), dtype=np.float32)

    pairs = _train_sgns(walks, keep, cum_noise, syn0, syn1, int(window), int(num_negatives),
                        float(alpha), float(min_alpha), int(epochs), int(threads), int(seed),
                        bool(dynamic_window))
    info = {"train_s": time.perf_counter() - t0, "pairs": int(pairs), "losses": []}
    if verbose:
        print(f"  word2vec SGD: {pairs / 1e6:.1f}M pairs in {info['train_s']:.1f}s "
              f"({threads} threads, subsampling {sample}, dynamic window {dynamic_window})")
    return syn0, info
