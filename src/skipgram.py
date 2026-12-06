"""
Phase 3 of node2vec: learn node vectors from the walks with Skip-gram + negative sampling,
written from scratch in PyTorch.

THE IDEA
  A walk is treated like a sentence and a node like a word. For every node u in a walk,
  the nodes up to `window` (= k = 10) positions before and after it are its "context".
  Skip-gram learns a vector f(u) for every node so that f(u) can predict its context.

THE MODEL: two weight matrices, both of shape (number of nodes, d)
  in_emb  (W_in)  : f(u), the vector of u as a centre node   <- this is the embedding we keep
  out_emb (W_out) : g(c), the vector of c as a context node  <- only used during training
  Score of a pair (u, c) = dot product f(u) . g(c); sigmoid(score) = probability that c is a
  real context node of u.

THE LOSS (negative sampling, Mikolov et al. 2013; Eq. 2 of the node2vec paper)
  For a real pair (u, c) and K = 5 random "negative" nodes n_1..n_K:

      loss(u, c) = - log sigmoid( f(u) . g(c) )  -  sum_k log sigmoid( - f(u) . g(n_k) )

  The first term pulls u and its real context together, the second pushes u away from random
  nodes. Negatives are drawn with probability proportional to count(node)^0.75 (as in word2vec).
  The exact softmax over all nodes would cost O(number of nodes) per pair; this costs 1 + K.

TRAINING
  Mini-batches of walks -> all (centre, context) pairs in them -> loss -> backpropagation ->
  update with Adam (torch.optim.SparseAdam, a variant of stochastic gradient descent that only
  updates the rows of the matrices used in the batch). One pass over the walks (1 epoch), as in
  the paper.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGram(nn.Module):
    def __init__(self, num_nodes, dim):
        super().__init__()
        # sparse=True: the backward pass only computes gradients for the rows used in the batch
        self.in_emb = nn.Embedding(num_nodes, dim, sparse=True)
        self.out_emb = nn.Embedding(num_nodes, dim, sparse=True)
        # word2vec's initialisation: small random centre vectors, zero context vectors
        nn.init.uniform_(self.in_emb.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_emb.weight)

    def forward(self, centers, contexts, negatives):
        """centers, contexts: (B,) node ids. negatives: (B, K) node ids. Returns the mean loss."""
        u = self.in_emb(centers)                                     # (B, d)     f(u)
        c = self.out_emb(contexts)                                   # (B, d)     g(c)
        n = self.out_emb(negatives)                                  # (B, K, d)  g(n_k)
        pos_score = (u * c).sum(dim=1)                               # (B,)       f(u) . g(c)
        neg_score = torch.bmm(n, u.unsqueeze(2)).squeeze(2)          # (B, K)     f(u) . g(n_k)
        loss = -F.logsigmoid(pos_score) - F.logsigmoid(-neg_score).sum(dim=1)
        return loss.mean()


def make_pairs(walks, window):
    """All (centre, context) pairs with 1 <= distance <= window, from a batch of walks (B, L).

    For an offset o, line the walks up against themselves shifted by o positions:
        centre = walk[:, :-o], context = walk[:, o:]    (context o steps to the right)
        centre = walk[:, o:],  context = walk[:, :-o]   (context o steps to the left)
    Positions padded with -1 (a walk that got stuck at a node with no neighbours) are dropped.
    Example, window 2, walk [12, 7, 3, 9, 3]: centre 9 gets the contexts 7, 3 (left) and 3 (right).
    """
    L = walks.shape[1]
    centers, contexts = [], []
    for o in range(1, min(window, L - 1) + 1):
        left, right = walks[:, :L - o].reshape(-1), walks[:, o:].reshape(-1)
        centers += [left, right]
        contexts += [right, left]
    centers, contexts = torch.cat(centers), torch.cat(contexts)
    keep = (centers >= 0) & (contexts >= 0)
    return centers[keep], contexts[keep]


def train_skipgram(walks, num_nodes, dim=128, window=10, num_negatives=5, epochs=1, lr=0.01,
                   walks_per_batch=64, device=None, seed=0, verbose=True):
    """Learn node embeddings from random walks.
    Returns (embeddings as a numpy array of shape (num_nodes, dim), {"train_s": seconds, "losses": [...]})."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    walks_t = torch.as_tensor(np.asarray(walks), dtype=torch.long, device=device)

    # noise distribution for the negatives: how often each node appears in the walks, ^0.75
    counts = torch.bincount(walks_t[walks_t >= 0], minlength=num_nodes)
    noise = counts.double().pow(0.75)
    noise = (noise / noise.sum()).float()

    model = SkipGram(num_nodes, dim).to(device)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)
    losses = []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        order = torch.randperm(len(walks_t), device=device, generator=gen)   # shuffle the walks
        for b in range(0, len(order), walks_per_batch):
            batch = walks_t[order[b:b + walks_per_batch]]
            centers, contexts = make_pairs(batch, window)
            if len(centers) == 0:
                continue
            negatives = torch.multinomial(noise, len(centers) * num_negatives, replacement=True,
                                          generator=gen).view(-1, num_negatives)
            optimizer.zero_grad()
            loss = model(centers, contexts, negatives)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if verbose:
            n = max(1, len(order) // walks_per_batch)
            print(f"  epoch {epoch + 1}/{epochs}: mean loss {np.mean(losses[-n:]):.4f}")
    if device == "cuda":
        torch.cuda.synchronize()
    info = {"train_s": time.perf_counter() - t0, "losses": losses}
    return model.in_emb.weight.detach().cpu().numpy(), info
