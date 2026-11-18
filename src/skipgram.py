"""
Phase 3: Skip-gram with negative sampling (SGNS), written from scratch in PyTorch.

OBJECTIVE (Eq. 2 in node2vec, approximated with negative sampling as in Mikolov et al.)
  For every pair (u, c) where c appears within `window` positions of u in some
  walk, and K "negative" nodes n_1..n_K drawn from a noise distribution P_n:

      loss(u, c) = - log sigmoid( f(u) . g(c) )  -  sum_k log sigmoid( - f(u) . g(n_k) )

  f = "input" embedding (the node features we keep at the end)
  g = "output"/context embedding (only used during training)
  The first term pulls u and its walk-neighbours together, the second pushes
  u away from random nodes.

  P_n(x) ~ count(x)^0.75  (count = how often x appears in the walks), the same
  smoothed unigram distribution as word2vec.

WHY THIS IS CHEAP
  The full softmax over all |V| nodes would cost O(|V|) per pair. Negative
  sampling only touches 1 + K rows of the embedding tables per pair.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGramNS(nn.Module):
    def __init__(self, num_nodes, dim):
        super().__init__()
        # sparse=True: the backward pass only produces gradients for the rows we touched
        self.in_emb = nn.Embedding(num_nodes, dim, sparse=True)
        self.out_emb = nn.Embedding(num_nodes, dim, sparse=True)
        # word2vec initialisation: small random input vectors, zero output vectors
        nn.init.uniform_(self.in_emb.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_emb.weight)

    def forward(self, centers, contexts, negatives):
        """centers, contexts: (B,)   negatives: (B, K).  Returns the mean SGNS loss."""
        u = self.in_emb(centers)                       # (B, d)
        c = self.out_emb(contexts)                     # (B, d)
        n = self.out_emb(negatives)                    # (B, K, d)

        pos_score = (u * c).sum(dim=1)                 # (B,)    f(u) . g(c)
        neg_score = torch.bmm(n, u.unsqueeze(2)).squeeze(2)   # (B, K)  f(u) . g(n_k)

        loss = -F.logsigmoid(pos_score) - F.logsigmoid(-neg_score).sum(dim=1)
        return loss.mean()


def make_pairs(walks, window):
    """All (center, context) pairs with 1 <= |distance| <= window, from a batch of walks.

    For an offset o we line the walk up against itself shifted by o positions:
        centers  = walk[:, :-o]      contexts = walk[:, o:]      (context to the right)
        centers  = walk[:, o:]       contexts = walk[:, :-o]     (context to the left)
    Pairs touching padding (-1, from walks that got stuck) are dropped.
    """
    L = walks.shape[1]
    centers, contexts = [], []
    for o in range(1, min(window, L - 1) + 1):
        left, right = walks[:, :L - o].reshape(-1), walks[:, o:].reshape(-1)
        centers += [left, right]
        contexts += [right, left]
    centers = torch.cat(centers)
    contexts = torch.cat(contexts)
    keep = (centers >= 0) & (contexts >= 0)
    return centers[keep], contexts[keep]


def train_skipgram(walks, num_nodes, dim=128, window=10, num_negatives=5, epochs=1,
                   lr=0.01, walks_per_batch=64, device=None, seed=0, verbose=True):
    """Learn node embeddings from random walks. Returns (embeddings as numpy (n, dim), info dict)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    walks_t = torch.as_tensor(walks, dtype=torch.long, device=device)

    # noise distribution for negatives: unigram^0.75
    counts = torch.bincount(walks_t[walks_t >= 0].reshape(-1), minlength=num_nodes).double()
    noise = counts.pow(0.75)
    noise = (noise / noise.sum()).float()

    model = SkipGramNS(num_nodes, dim).to(device)
    # SparseAdam = Adam that only updates the embedding rows used in the batch.
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)

    losses = []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        order = torch.randperm(len(walks_t), device=device, generator=gen)
        for b in range(0, len(order), walks_per_batch):
            batch = walks_t[order[b:b + walks_per_batch]]
            centers, contexts = make_pairs(batch, window)
            negatives = torch.multinomial(noise, len(centers) * num_negatives,
                                          replacement=True, generator=gen).view(-1, num_negatives)

            optimizer.zero_grad()
            loss = model(centers, contexts, negatives)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if verbose:
            print(f"  epoch {epoch + 1}/{epochs}: mean loss {np.mean(losses[-max(1, len(order) // walks_per_batch):]):.4f}")
    if device == "cuda":
        torch.cuda.synchronize()
    info = {"train_s": time.perf_counter() - t0, "losses": losses}
    return model.in_emb.weight.detach().cpu().numpy(), info
