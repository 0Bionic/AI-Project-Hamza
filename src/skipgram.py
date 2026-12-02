"""
Phase 3: Skip-gram with negative sampling (SGNS), written from scratch in PyTorch.

OBJECTIVE (Eq. 2 in node2vec, approximated with negative sampling as in Mikolov et al.)
  For every pair (u, c) where c appears within the context window of u in some
  walk, and K "negative" nodes n_1..n_K drawn from a noise distribution P_n:

      loss(u, c) = - log sigmoid( f(u) . g(c) )  -  sum_k log sigmoid( - f(u) . g(n_k) )

  f = "input" embedding (the node features we keep at the end)
  g = "output"/context embedding (only used during training)
  The first term pulls u and its walk-neighbours together, the second pushes
  u away from random nodes.

  P_n(x) ~ count(x)^0.75  (count = how often x appears in the walks), the same
  smoothed unigram distribution as word2vec.

TWO OPTIMISERS
  optimizer="sgd" (default, paper-faithful). The paper optimises Eq. 2 "using
  SGD", through word2vec (the authors' code calls gensim's Word2Vec). We
  reproduce word2vec's training recipe on the GPU:
    * plain SGD on the SUM of the pair losses (word2vec updates once per pair,
      it does not average), learning rate decaying linearly 0.025 -> 0.0001
      over the corpus;
    * subsampling of frequent nodes: node v is kept with probability
      (sqrt(f_v / s) + 1) * s / f_v, s = 1e-3, f_v = corpus frequency (word2vec's
      formula); dropped nodes are removed from the walk BEFORE windows are formed;
    * dynamic window: for every centre a random b in [0, k) is drawn and only
      context at distance <= k - b is used (nearer context counts more).
  Because a batch applies many pair updates at once (word2vec applies them one
  after the other), batches are kept small (8 walks, ~5k pairs; 1 walk on graphs
  with < 1000 nodes) and the summed step of a row that repeats many times in a
  batch is capped (see sgd_step). The SGD update is written out by hand (as in
  word2vec.c) and applied with index_add_; a test checks it equals autograd's gradient.

  optimizer="adam": SparseAdam, lr 0.01, mean loss over large batches, fixed
  window, no subsampling. This is the trainer of our interim report; it is
  kept so those numbers can be reproduced and for the trainer ablation (Exp. 7).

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

    def forward(self, centers, contexts, negatives, reduction="mean"):
        """centers, contexts: (B,)   negatives: (B, K).  Returns the SGNS loss (mean or sum over pairs)."""
        u = self.in_emb(centers)                       # (B, d)
        c = self.out_emb(contexts)                     # (B, d)
        n = self.out_emb(negatives)                    # (B, K, d)

        pos_score = (u * c).sum(dim=1)                 # (B,)    f(u) . g(c)
        neg_score = torch.bmm(n, u.unsqueeze(2)).squeeze(2)   # (B, K)  f(u) . g(n_k)

        loss = -F.logsigmoid(pos_score) - F.logsigmoid(-neg_score).sum(dim=1)
        return loss.sum() if reduction == "sum" else loss.mean()


def make_pairs(walks, window, dynamic_window=False, generator=None):
    """All (center, context) pairs with 1 <= |distance| <= window, from a batch of walks.

    For an offset o we line the walk up against itself shifted by o positions:
        centers  = walk[:, :-o]      contexts = walk[:, o:]      (context to the right)
        centers  = walk[:, o:]       contexts = walk[:, :-o]     (context to the left)
    Pairs touching padding (-1, from stuck walks or subsampled nodes) are dropped.
    With dynamic_window=True every centre position gets its own window k - b,
    b uniform in [0, k), as in word2vec.
    """
    L = walks.shape[1]
    eff = None
    if dynamic_window:
        b = torch.randint(0, window, walks.shape, device=walks.device, generator=generator)
        eff = window - b                                # effective window of every centre position
    centers, contexts = [], []
    for o in range(1, min(window, L - 1) + 1):
        left, right = walks[:, :L - o], walks[:, o:]
        if eff is None:
            centers += [left.reshape(-1), right.reshape(-1)]
            contexts += [right.reshape(-1), left.reshape(-1)]
        else:
            m_left = (eff[:, :L - o] >= o).reshape(-1)  # centre = left element
            m_right = (eff[:, o:] >= o).reshape(-1)     # centre = right element
            centers += [left.reshape(-1)[m_left], right.reshape(-1)[m_right]]
            contexts += [right.reshape(-1)[m_left], left.reshape(-1)[m_right]]
    centers = torch.cat(centers)
    contexts = torch.cat(contexts)
    keep = (centers >= 0) & (contexts >= 0)
    return centers[keep], contexts[keep]


def subsample_walks(walks, keep_prob, generator=None):
    """Drop every node occurrence v with probability 1 - keep_prob[v] and close the gaps
    (the remaining nodes of a walk move left, the tail is padded with -1)."""
    valid = walks >= 0
    r = torch.rand(walks.shape, device=walks.device, generator=generator)
    keep = valid & (r < keep_prob[walks.clamp(min=0)])
    new_pos = torch.cumsum(keep, dim=1) - 1                # target column of every kept node
    out = torch.full_like(walks, -1)
    rows = torch.arange(walks.shape[0], device=walks.device).unsqueeze(1).expand_as(walks)
    out[rows[keep], new_pos[keep]] = walks[keep]
    return out


def keep_probabilities(counts, sample):
    """word2vec subsampling: P(keep v) = (sqrt(f/s) + 1) * s / f, capped at 1 (counts: torch tensor)."""
    counts = counts.double()
    if sample <= 0:
        return torch.ones_like(counts).float()
    threshold = sample * counts.sum()
    p = (torch.sqrt(counts / threshold) + 1.0) * threshold / counts.clamp(min=1)
    p[counts == 0] = 1.0
    return p.clamp(max=1.0).float()


def _row_scale(idx, num_rows, cap):
    """Per-occurrence factor min(n, cap) / n, n = how often the row occurs in the batch."""
    counts = torch.bincount(idx, minlength=num_rows).float()
    scale = counts.clamp(max=cap) / counts.clamp(min=1)
    return scale[idx]


def sgd_step(w_in, w_out, centers, contexts, negatives, lr, row_cap=None):
    """One batched SGD step on the summed SGNS loss, with the gradient written out by hand
    (exactly what autograd gives for SkipGramNS.forward(..., reduction="sum"); checked in
    tests/test_training.py). With u = f(center), c = g(context), n_k = g(negative k):

        dL/du   = -(1 - s(u.c)) c  +  sum_k s(u.n_k) n_k
        dL/dc   = -(1 - s(u.c)) u
        dL/dn_k =        s(u.n_k) u

    REPEATED ROWS. word2vec applies the updates of one row one after the other, so a node that
    occurs m times moves m small, self-correcting steps. A batch instead SUMS the m gradients
    into one step m times larger, which diverges for frequent nodes (they occur hundreds of
    times per batch as negatives). With row_cap, every row's summed step is rescaled by
    min(m, cap) / m: rows that occur <= cap times get the exact summed SGD step, frequent rows
    move at most `cap` times their average step. Returns the summed loss of the batch."""
    u, c, n = w_in[centers], w_out[contexts], w_out[negatives]           # (B,d) (B,d) (B,K,d)
    pos = (u * c).sum(1)
    neg = torch.bmm(n, u.unsqueeze(2)).squeeze(2)                         # (B,K)
    g_pos = torch.sigmoid(-pos)                                           # 1 - s(u.c)
    g_neg = torch.sigmoid(neg)                                            # s(u.n_k)
    grad_u = -g_pos.unsqueeze(1) * c + (g_neg.unsqueeze(2) * n).sum(1)
    grad_c = -g_pos.unsqueeze(1) * u
    grad_n = (g_neg.unsqueeze(2) * u.unsqueeze(1)).reshape(-1, u.shape[1])
    neg_flat = negatives.reshape(-1)
    if row_cap:
        s_out = _row_scale(torch.cat([contexts, neg_flat]), w_out.shape[0], row_cap)
        grad_u = grad_u * _row_scale(centers, w_in.shape[0], row_cap).unsqueeze(1)
        grad_c = grad_c * s_out[:len(contexts)].unsqueeze(1)
        grad_n = grad_n * s_out[len(contexts):].unsqueeze(1)
    w_in.index_add_(0, centers, grad_u, alpha=-lr)
    w_out.index_add_(0, contexts, grad_c, alpha=-lr)
    w_out.index_add_(0, neg_flat, grad_n, alpha=-lr)
    return float(-(F.logsigmoid(pos).sum() + F.logsigmoid(-neg).sum()))


CHUNK_FACTOR = 8


def _train_sgd(model, walks_t, keep_prob, noise, window, num_negatives, epochs, lr, min_lr, sample,
               dynamic_window, walks_per_batch, row_cap, gen, losses, verbose):
    """Plain SGD, word2vec recipe. Pairs are generated for CHUNK_FACTOR batches of walks at once
    (cheaper on the GPU), shuffled, and then consumed in CHUNK_FACTOR equal SGD steps, so every
    step still sees as many pairs as `walks_per_batch` walks produce."""
    w_in, w_out = model.in_emb.weight.data, model.out_emb.weight.data
    chunk = walks_per_batch * CHUNK_FACTOR
    n_walks = len(walks_t)
    total = epochs * n_walks
    done = 0
    for epoch in range(epochs):
        order = torch.randperm(n_walks, device=walks_t.device, generator=gen)
        ep_loss, ep_pairs = 0.0, 0
        for b in range(0, n_walks, chunk):
            batch = walks_t[order[b:b + chunk]]
            if sample > 0:
                batch = subsample_walks(batch, keep_prob, gen)
            centers, contexts = make_pairs(batch, window, dynamic_window, gen)
            n_pairs = len(centers)
            if n_pairs:
                perm = torch.randperm(n_pairs, device=walks_t.device, generator=gen)
                centers, contexts = centers[perm], contexts[perm]
                negatives = torch.multinomial(noise, n_pairs * num_negatives, replacement=True,
                                              generator=gen).view(-1, num_negatives)
                n_steps = max(1, round(len(batch) / walks_per_batch))
                bounds = np.linspace(0, n_pairs, n_steps + 1).astype(int)
                for s in range(n_steps):
                    lo, hi = bounds[s], bounds[s + 1]
                    if hi <= lo:
                        continue
                    # linear learning-rate decay over the corpus, as in word2vec
                    progress = (done + len(batch) * s / n_steps) / total
                    cur_lr = max(lr * (1.0 - progress), min_lr)
                    loss = sgd_step(w_in, w_out, centers[lo:hi], contexts[lo:hi], negatives[lo:hi],
                                    cur_lr, row_cap)
                    if s == 0:
                        losses.append(loss / (hi - lo))
                        ep_loss += loss
                        ep_pairs += hi - lo
            done += len(batch)
        if verbose:
            print(f"  epoch {epoch + 1}/{epochs} (sgd): mean pair loss {ep_loss / max(ep_pairs, 1):.4f}")


def _train_adam(model, walks_t, noise, window, num_negatives, epochs, lr, sample, dynamic_window,
                walks_per_batch, keep_prob, gen, losses, verbose):
    """SparseAdam on the mean loss with autograd (the interim-report trainer)."""
    opt = torch.optim.SparseAdam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        order = torch.randperm(len(walks_t), device=walks_t.device, generator=gen)
        for b in range(0, len(order), walks_per_batch):
            batch = walks_t[order[b:b + walks_per_batch]]
            if sample > 0:
                batch = subsample_walks(batch, keep_prob, gen)
            centers, contexts = make_pairs(batch, window, dynamic_window, gen)
            if len(centers) == 0:
                continue
            negatives = torch.multinomial(noise, len(centers) * num_negatives,
                                          replacement=True, generator=gen).view(-1, num_negatives)
            opt.zero_grad()
            loss = model(centers, contexts, negatives)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if verbose:
            n = max(1, len(order) // walks_per_batch)
            print(f"  epoch {epoch + 1}/{epochs} (adam): mean loss {np.mean(losses[-n:]):.4f}")


def train_skipgram(walks, num_nodes, dim=128, window=10, num_negatives=5, epochs=1,
                   optimizer="sgd", lr=None, min_lr=0.0001, sample=None, dynamic_window=None,
                   walks_per_batch=None, row_cap=32, device=None, seed=0, verbose=True):
    """Learn node embeddings from random walks. Returns (embeddings as numpy (n, dim), info dict).

    optimizer="sgd" defaults : lr 0.025 -> 0.0001 linear decay, sample 1e-3, dynamic window, 8 walks/batch,
                               repeated-row cap 32 (see sgd_step; row_cap=None disables it)
    optimizer="adam" defaults: SparseAdam lr 0.01, no subsampling, fixed window, 64 walks/batch
    """
    sgd = optimizer == "sgd"
    if optimizer not in ("sgd", "adam"):
        raise ValueError("optimizer must be 'sgd' or 'adam'")
    lr = lr if lr is not None else (0.025 if sgd else 0.01)
    sample = sample if sample is not None else (1e-3 if sgd else 0.0)
    dynamic_window = dynamic_window if dynamic_window is not None else sgd
    if walks_per_batch is None:
        # SGD: small batches (see sgd_step). On tiny graphs (Les Misérables, 77 nodes)
        # every node repeats in every batch, so there we go down to one walk per batch.
        walks_per_batch = (8 if num_nodes >= 1000 else 1) if sgd else 64

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    walks_t = torch.as_tensor(np.asarray(walks), dtype=torch.long, device=device)

    # noise distribution for negatives: unigram^0.75
    counts = torch.bincount(walks_t[walks_t >= 0].reshape(-1), minlength=num_nodes)
    noise = counts.double().pow(0.75)
    noise = (noise / noise.sum()).float()
    keep_prob = keep_probabilities(counts, sample)

    model = SkipGramNS(num_nodes, dim).to(device)
    losses = []
    t0 = time.perf_counter()
    with torch.no_grad() if sgd else torch.enable_grad():
        if sgd:
            _train_sgd(model, walks_t, keep_prob, noise, window, num_negatives, epochs, lr, min_lr, sample,
                       dynamic_window, walks_per_batch, row_cap, gen, losses, verbose)
        else:
            _train_adam(model, walks_t, noise, window, num_negatives, epochs, lr, sample, dynamic_window,
                        walks_per_batch, keep_prob, gen, losses, verbose)
    if device == "cuda":
        torch.cuda.synchronize()
    info = {"train_s": time.perf_counter() - t0, "losses": losses}
    return model.in_emb.weight.detach().cpu().numpy(), info
