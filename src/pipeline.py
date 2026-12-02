"""
The full node2vec algorithm (Algorithm 1 in the paper) in one function:

    LearnFeatures(G, d, r, l, k, p, q):
        Phase 1: preprocess alias tables         -> Node2VecWalker.preprocess
        Phase 2: r walks of length l per node    -> Node2VecWalker.simulate_walks
        Phase 3: SGD on the Skip-gram objective  -> train_skipgram (PyTorch)
                 trainer="sgd"      : PyTorch, plain SGD with word2vec's recipe (default, as in the paper)
                 trainer="adam"     : PyTorch, SparseAdam (our interim-report trainer)
                 trainer="word2vec" : Numba, one-pair-at-a-time Hogwild SGD exactly like word2vec.c
                                      (CPU cross-check of the PyTorch SGD trainer)
"""
from .walker import Node2VecWalker

# Paper defaults (Section 4.2): d = 128, r = 10, l = 80, k = 10, one epoch.
# The remaining Skip-gram settings are word2vec's defaults, which the authors'
# reference implementation (gensim Word2Vec) used: 5 negatives, lr 0.025 -> 0.0001,
# subsampling 1e-3, dynamic window.
DEFAULTS = dict(dim=128, num_walks=10, walk_length=80, window=10, num_negatives=5, epochs=1)
TRAINERS = ("sgd", "adam", "word2vec")


def train_embeddings(walks, num_nodes, trainer="sgd", dim=128, window=10, num_negatives=5, epochs=1,
                     seed=0, verbose=True, **trainer_kwargs):
    """Phase 3 only. trainer = "sgd" | "adam" (PyTorch, GPU if available) or "word2vec" (Numba, CPU)."""
    if trainer == "word2vec":
        from .word2vec import train_word2vec
        return train_word2vec(walks, num_nodes, dim=dim, window=window, num_negatives=num_negatives,
                              epochs=epochs, seed=seed, verbose=verbose, **trainer_kwargs)
    if trainer in ("sgd", "adam"):
        from .skipgram import train_skipgram
        return train_skipgram(walks, num_nodes, dim=dim, window=window, num_negatives=num_negatives,
                              epochs=epochs, optimizer=trainer, seed=seed, verbose=verbose, **trainer_kwargs)
    raise ValueError(f"unknown trainer {trainer!r}, choose from {TRAINERS}")


def node2vec_embeddings(graph, p=1.0, q=1.0, dim=128, num_walks=10, walk_length=80, window=10,
                        num_negatives=5, epochs=1, seed=0, verbose=True, trainer="sgd",
                        **trainer_kwargs):
    """Returns (embeddings (n, dim), timings dict, training losses (empty for word2vec)).

    Extra keyword arguments go to the trainer, e.g. lr, sample, dynamic_window, walks_per_batch
    for "sgd"/"adam", or sample, dynamic_window, alpha for "word2vec"."""
    walker = Node2VecWalker(graph, p=p, q=q)
    walker.preprocess()
    walks = walker.simulate_walks(num_walks=num_walks, walk_length=walk_length, seed=seed)
    emb, info = train_embeddings(walks, graph.num_nodes, trainer=trainer, dim=dim, window=window,
                                 num_negatives=num_negatives, epochs=epochs, seed=seed, verbose=verbose,
                                 **trainer_kwargs)
    timings = dict(walker.timings, train_s=info["train_s"],
                   table_mb=walker.table_memory_bytes() / 1e6)
    if verbose:
        print(f"  p={p} q={q}: preprocess {timings['preprocess_s']:.1f}s, walks {timings['walks_s']:.1f}s, "
              f"train {timings['train_s']:.1f}s ({trainer}), alias tables {timings['table_mb']:.0f} MB")
    del walker, walks  # free the (possibly multi-GB) alias tables right away
    return emb, timings, info["losses"]
