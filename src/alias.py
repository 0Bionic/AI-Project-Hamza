"""
The alias method (Walker 1974, Vose 1991): sample from a fixed discrete
distribution over K outcomes in O(1) time after an O(K) setup.

IDEA
  Draw K "columns", each of height 1. Column i is split into two parts:
      * the bottom part (height prob[i])     -> outcome i
      * the top part    (height 1 - prob[i]) -> outcome alias[i]
  To sample: pick a column i uniformly at random (1 random int), then flip a
  biased coin (1 random float): if coin < prob[i] return i, else alias[i].

SETUP (Vose's version)
  1. Scale the probabilities by K so that the average is exactly 1.
  2. Put every outcome with scaled < 1 into `small`, the rest into `large`.
  3. Repeatedly take one small s and one large l:
        prob[s]  = scaled[s]          (s keeps its own mass at the bottom)
        alias[s] = l                  (the rest of column s is filled by l)
        scaled[l] -= (1 - scaled[s])  (l gave away that much mass)
        l goes back into `small` or `large` depending on its new value.
  4. Anything left over has scaled == 1 (up to rounding): prob = 1.

Worked example, probabilities [0.5, 0.3, 0.2] (K = 3):
  scaled = [1.5, 0.9, 0.6]           small = [1, 2], large = [0]
  take s=2, l=0: prob[2]=0.6, alias[2]=0, scaled[0]=1.5-0.4=1.1  (still large)
  take s=1, l=0: prob[1]=0.9, alias[1]=0, scaled[0]=1.1-0.1=1.0  (-> large)
  leftover 0:    prob[0]=1.0
  P(0) = (1/3)(1.0 + 0.4 + 0.1) = 0.5   P(1) = 0.9/3 = 0.3   P(2) = 0.6/3 = 0.2  ✓

Both functions are compiled with Numba (@njit). The code is ordinary Python;
Numba turns it into machine code so that it is ~100x faster. You can still
call the slow pure-Python version with `build_alias_table.py_func(...)`.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def build_alias_table(probs, prob_out, alias_out):
    """Fill prob_out / alias_out (length K) for the distribution `probs` (sums to 1)."""
    K = len(probs)
    scaled = probs * K
    small = np.empty(K, dtype=np.int64)
    large = np.empty(K, dtype=np.int64)
    n_small = 0
    n_large = 0
    for i in range(K):
        if scaled[i] < 1.0:
            small[n_small] = i
            n_small += 1
        else:
            large[n_large] = i
            n_large += 1

    while n_small > 0 and n_large > 0:
        n_small -= 1
        s = small[n_small]
        n_large -= 1
        l = large[n_large]

        prob_out[s] = scaled[s]
        alias_out[s] = l
        scaled[l] = scaled[l] - (1.0 - scaled[s])
        if scaled[l] < 1.0:
            small[n_small] = l
            n_small += 1
        else:
            large[n_large] = l
            n_large += 1

    # Leftovers are (numerically) exactly 1: they always return themselves.
    while n_large > 0:
        n_large -= 1
        prob_out[large[n_large]] = 1.0
        alias_out[large[n_large]] = large[n_large]
    while n_small > 0:
        n_small -= 1
        prob_out[small[n_small]] = 1.0
        alias_out[small[n_small]] = small[n_small]


@njit(cache=True)
def alias_draw(prob, alias, start, K):
    """Draw one outcome in 0..K-1 from the table stored in prob/alias[start : start+K]."""
    i = np.random.randint(0, K)            # pick a column uniformly
    if np.random.random() < prob[start + i]:
        return i                           # bottom part of the column
    return alias[start + i]                # top part of the column


def build_alias_table_numpy(probs):
    """Convenience wrapper: returns (prob, alias) arrays for a single distribution."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum()
    prob = np.empty(len(probs), dtype=np.float64)
    alias = np.empty(len(probs), dtype=np.int32)
    build_alias_table(probs, prob, alias)
    return prob, alias
