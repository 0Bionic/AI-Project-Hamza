"""
The full node2vec algorithm (Algorithm 1 in the paper) in one function:

    LearnFeatures(G, d, r, l, k, p, q):
        Phase 1: preprocess alias tables          -> Node2VecWalker.preprocess    (src/walker.py)
        Phase 2: r walks of length l per node     -> Node2VecWalker.simulate_walks
        Phase 3: Skip-gram on the walks           -> train_skipgram               (src/skipgram.py)

DeepWalk is the same pipeline with p = q = 1 (uniform random walks).
"""
from .skipgram import train_skipgram
from .walker import Node2VecWalker

# Paper defaults (Section 4.2): d = 128, r = 10, l = 80, k = 10, one epoch; 5 negatives as in word2vec.
DEFAULTS = dict(dim=128, num_walks=10, walk_length=80, window=10, num_negatives=5, epochs=1)


def train_embeddings(walks, num_nodes, dim=128, window=10, num_negatives=5, epochs=1, seed=0, verbose=True,
                     **kwargs):
    """Phase 3 only (used when the walks already exist). Returns (embeddings, info)."""
    return train_skipgram(walks, num_nodes, dim=dim, window=window, num_negatives=num_negatives,
                          epochs=epochs, seed=seed, verbose=verbose, **kwargs)


def node2vec_embeddings(graph, p=1.0, q=1.0, dim=128, num_walks=10, walk_length=80, window=10,
                        num_negatives=5, epochs=1, seed=0, verbose=True, **kwargs):
    """Returns (embeddings (n, dim), timings dict, training losses)."""
    walker = Node2VecWalker(graph, p=p, q=q)
    walker.preprocess()                                                          # Phase 1
    walks = walker.simulate_walks(num_walks=num_walks, walk_length=walk_length, seed=seed)  # Phase 2
    emb, info = train_skipgram(walks, graph.num_nodes, dim=dim, window=window,  # Phase 3
                               num_negatives=num_negatives, epochs=epochs, seed=seed, verbose=verbose, **kwargs)
    timings = dict(walker.timings, train_s=info["train_s"], table_mb=walker.table_memory_bytes() / 1e6)
    if verbose:
        print(f"  p={p} q={q}: preprocess {timings['preprocess_s']:.1f}s, walks {timings['walks_s']:.1f}s, "
              f"train {timings['train_s']:.1f}s, alias tables {timings['table_mb']:.0f} MB")
    del walker, walks  # free the (possibly multi-GB) alias tables right away
    return emb, timings, info["losses"]
