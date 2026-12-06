# Datasets

| File | Dataset | Nodes | Edges | Labels | Source |
|---|---|---|---|---|---|
| `blogcatalog.mat` | BlogCatalog (social network of bloggers) | 10,312 | 333,983 | 39 | Original release by Tang & Liu, `leitang.net/code/social-dimension/data/blogcatalog.mat` (site is offline; downloaded through the Internet Archive copy) |
| `Homo_sapiens.mat` | PPI, Homo sapiens (protein interactions) | 3,890 | 37,845 after removing self-loops (76,584 non-zeros in the file) | 50 | `http://snap.stanford.edu/node2vec/Homo_sapiens.mat` |
| `POS.mat` | Wikipedia word co-occurrence (POS tags) | 4,777 | 92,295 undirected, weighted (184,812 non-zeros in the file, the paper's count) | 40 | `http://snap.stanford.edu/node2vec/POS.mat` |
| `facebook_combined.txt.gz` | Facebook ego networks (friendships) | 4,039 | 88,234 | – | `https://snap.stanford.edu/data/facebook_combined.txt.gz` |
| `ca-AstroPh.txt.gz` | arXiv ASTRO-PH collaboration network | 18,772 | 198,050 (paper: 18,722 / 198,110) | – | `https://snap.stanford.edu/data/ca-AstroPh.txt.gz` |
| (built in) | Les Misérables co-appearance network | 77 | 254 | – | `networkx.les_miserables_graph()` |

The `.mat` files contain two sparse matrices: `network` (adjacency) and `group` (node × label, 0/1).
All graphs are treated as undirected; self-loops are removed (894 in PPI, 222 in Wikipedia).
