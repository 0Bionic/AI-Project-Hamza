"""
The full node2vec algorithm (Algorithm 1 in the paper) in one function:

    LearnFeatures(G, d, r, l, k, p, q):
        Phase 1: preprocess alias tables         -> Node2VecWalker.preprocess
        Phase 2: r walks of length l per node    -> Node2VecWalker.simulate_walks
        Phase 3: SGD on the Skip-gram objective  -> train_skipgram
"""
from .skipgram import train_skipgram
from .walker import Node2VecWalker

# Paper defaults (Section 4.2)
DEFAULTS = dict(dim=128, num_walks=10, walk_length=80, window=10, num_negatives=5, epochs=1)


def node2vec_embeddings(graph, p=1.0, q=1.0, dim=128, num_walks=10, walk_length=80, window=10,
                        num_negatives=5, epochs=1, lr=0.01, walks_per_batch=64, seed=0, verbose=True):
    walker = Node2VecWalker(graph, p=p, q=q)
    walker.preprocess()
    walks = walker.simulate_walks(num_walks=num_walks, walk_length=walk_length, seed=seed)
    emb, info = train_skipgram(walks, graph.num_nodes, dim=dim, window=window,
                               num_negatives=num_negatives, epochs=epochs, lr=lr,
                               walks_per_batch=walks_per_batch, seed=seed, verbose=verbose)
    timings = dict(walker.timings, train_s=info["train_s"],
                   table_mb=walker.table_memory_bytes() / 1e6)
    if verbose:
        print(f"  p={p} q={q}: preprocess {timings['preprocess_s']:.1f}s, walks {timings['walks_s']:.1f}s, "
              f"train {timings['train_s']:.1f}s, alias tables {timings['table_mb']:.0f} MB")
    del walker  # free the (possibly multi-GB) alias tables right away
    return emb, timings, info["losses"]
