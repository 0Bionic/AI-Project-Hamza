"""
Graph storage and dataset loaders.

We store every graph in CSR (Compressed Sparse Row) form, i.e. three flat arrays:

    indptr  : length n+1. The neighbours of node v live in positions
              indptr[v] ... indptr[v+1]-1 of the next two arrays.
    indices : the neighbour ids, SORTED inside each node's block.
    weights : the matching edge weights (1.0 for unweighted graphs).

Example (path graph 0-1-2):
    indptr  = [0, 1, 3, 4]
    indices = [1, 0, 2, 1]        node 0 -> [1], node 1 -> [0, 2], node 2 -> [1]

Why CSR and not a networkx graph or dict-of-lists?
  * The walker is compiled with Numba, which only understands numpy arrays.
  * A position j in `indices` is also a unique id for the DIRECTED edge
    (row-of-j -> indices[j]). The walker uses that id to find the alias table
    of the edge it just walked along, in O(1), without any dictionary lookup.
"""
import gzip

import networkx as nx
import numpy as np
import scipy.io as sio
import scipy.sparse as sp


class Graph:
    """An undirected, optionally weighted graph stored in CSR format."""

    def __init__(self, adjacency, node_names=None):
        adj = sp.csr_matrix(adjacency, dtype=np.float64)
        adj = adj.maximum(adj.T)          # make it symmetric (undirected)
        adj.setdiag(0)                    # drop self-loops
        adj.eliminate_zeros()
        adj.sort_indices()                # neighbours sorted -> fast "is x a neighbour of t?"

        self.adj = adj
        self.num_nodes = adj.shape[0]
        self.indptr = adj.indptr.astype(np.int64)
        self.indices = adj.indices.astype(np.int32)
        self.weights = adj.data.astype(np.float64)
        self.node_names = node_names if node_names is not None else list(range(self.num_nodes))

    # ---- small helpers -------------------------------------------------
    @property
    def num_edges(self):
        """Number of undirected edges."""
        return len(self.indices) // 2

    @property
    def degrees(self):
        return np.diff(self.indptr)

    def neighbors(self, v):
        return self.indices[self.indptr[v]:self.indptr[v + 1]]

    def neighbor_weights(self, v):
        return self.weights[self.indptr[v]:self.indptr[v + 1]]

    def is_weighted(self):
        return not np.all(self.weights == 1.0)

    def to_networkx(self):
        G = nx.from_scipy_sparse_array(self.adj)
        return nx.relabel_nodes(G, dict(enumerate(self.node_names)))

    def __repr__(self):
        return f"Graph(nodes={self.num_nodes}, edges={self.num_edges}, weighted={self.is_weighted()})"

    # ---- constructors --------------------------------------------------
    @classmethod
    def from_networkx(cls, G, weighted=True):
        nodes = list(G.nodes())
        adj = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight" if weighted else None)
        return cls(adj, node_names=nodes)

    @classmethod
    def from_edge_array(cls, edges, num_nodes):
        """edges: (m, 2) int array of undirected edges between nodes 0..num_nodes-1."""
        data = np.ones(len(edges))
        adj = sp.coo_matrix((data, (edges[:, 0], edges[:, 1])), shape=(num_nodes, num_nodes)).tocsr()
        adj.data[:] = 1.0          # duplicate edges would otherwise be summed into weight 2
        return cls(adj)


# ---------------------------------------------------------------------------
# Dataset loaders (all files come from snap.stanford.edu/node2vec and the
# original DeepWalk/BlogCatalog release; see data/README.md)
# ---------------------------------------------------------------------------
def load_mat_dataset(path):
    """BlogCatalog / PPI style .mat file with a 'network' and a 'group' matrix.

    Returns (Graph, labels) where labels is a dense 0/1 array (num_nodes x num_labels).
    """
    mat = sio.loadmat(path)
    graph = Graph(mat["network"])
    labels = sp.csr_matrix(mat["group"]).toarray().astype(np.int8)
    return graph, labels


def load_edgelist(path):
    """Plain (or .gz) whitespace-separated edge list, e.g. facebook_combined.txt.gz."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        edges = np.loadtxt(f, dtype=np.int64)
    # relabel node ids to 0..n-1
    names, edges = np.unique(edges, return_inverse=True)
    edges = edges.reshape(-1, 2)
    graph = Graph.from_edge_array(edges, len(names))
    graph.node_names = names.tolist()
    return graph


def load_les_miserables(weighted=True):
    """The 77-character co-appearance network used in the paper's case study."""
    return Graph.from_networkx(nx.les_miserables_graph(), weighted=weighted)


DATA_FILES = {
    # node classification (.mat with 'network' and 'group')
    "blogcatalog": "data/blogcatalog.mat",
    "ppi": "data/Homo_sapiens.mat",
    "wikipedia": "data/POS.mat",
    # link prediction (edge lists)
    "facebook": "data/facebook_combined.txt.gz",
    "ppi_biogrid": "data/biogrid_human_3.4.136.txt.gz",
    "arxiv": "data/ca-AstroPh.txt.gz",
}
CLASSIFICATION_DATASETS = ("blogcatalog", "ppi", "wikipedia")
LINK_DATASETS = ("facebook", "ppi_biogrid", "arxiv")


def load_dataset(name):
    """Returns (Graph, labels or None) for any dataset name in DATA_FILES, or 'lesmis'."""
    if name == "lesmis":
        return load_les_miserables(weighted=False), None
    if name in CLASSIFICATION_DATASETS:
        return load_mat_dataset(DATA_FILES[name])
    return load_edgelist(DATA_FILES[name]), None
