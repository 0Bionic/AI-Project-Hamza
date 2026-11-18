"""Shared pieces of the Les Misérables experiments (graph, clustering, metrics)."""
import common  # noqa: F401
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from src.graph import load_les_miserables

graph = load_les_miserables(weighted=False)
G = graph.to_networkx()
names = graph.node_names
log_deg = np.log(graph.degrees)


def cluster(emb, k, seed=0):
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(emb)


def modularity(labels):
    """Newman modularity of the partition: high = clusters are dense communities."""
    communities = [{names[i] for i in np.flatnonzero(labels == c)} for c in np.unique(labels)]
    return nx.community.modularity(G, communities)


def eta_squared(values, labels):
    """Between-cluster variance / total variance (0 = clusters say nothing about `values`)."""
    total = ((values - values.mean()) ** 2).sum()
    between = sum((labels == c).sum() * (values[labels == c].mean() - values.mean()) ** 2 for c in np.unique(labels))
    return between / total
