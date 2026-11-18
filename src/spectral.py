"""
Spectral clustering baseline (Tang & Liu 2011), as described in the node2vec paper:
"take the top d eigenvectors of the normalized Laplacian matrix of G as the
feature vector representations for nodes".

Normalized Laplacian:   L = I - D^{-1/2} A D^{-1/2}
The "top" eigenvectors for spectral clustering are the ones with the SMALLEST
eigenvalues of L. Those are exactly the eigenvectors with the LARGEST eigenvalues
of S = D^{-1/2} A D^{-1/2}, which is what we ask scipy for (it is easier for
the sparse eigen-solver).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def spectral_embedding(graph, dim=128, seed=0):
    deg = np.asarray(graph.adj.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(deg)
    inv_sqrt[deg > 0] = 1.0 / np.sqrt(deg[deg > 0])      # isolated nodes -> 0
    D = sp.diags(inv_sqrt)
    S = D @ graph.adj @ D
    v0 = np.random.default_rng(seed).random(graph.num_nodes)
    eigenvalues, eigenvectors = eigsh(S, k=dim, which="LA", v0=v0)
    order = np.argsort(-eigenvalues)
    return eigenvectors[:, order]
