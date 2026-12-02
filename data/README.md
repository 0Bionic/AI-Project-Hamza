# Datasets

| File | Dataset | Nodes | Edges | Labels | Source |
|---|---|---|---|---|---|
| `blogcatalog.mat` | BlogCatalog (social network of bloggers) | 10,312 | 333,983 | 39 | Original release by Tang & Liu, `leitang.net/code/social-dimension/data/blogcatalog.mat` (site is offline; downloaded through the Internet Archive copy) |
| `Homo_sapiens.mat` | PPI, Homo sapiens (protein interactions) | 3,890 | 37,845 after removing self-loops (76,584 non-zeros in the file) | 50 | `http://snap.stanford.edu/node2vec/Homo_sapiens.mat` |
| `POS.mat` | Wikipedia word co-occurrence (POS tags) | 4,777 | 92,295 undirected, weighted (184,812 non-zeros in the file, the paper's count) | 40 | `http://snap.stanford.edu/node2vec/POS.mat` |
| `facebook_combined.txt.gz` | Facebook ego networks (friendships) | 4,039 | 88,234 | – | `https://snap.stanford.edu/data/facebook_combined.txt.gz` |
| `ca-AstroPh.txt.gz` | arXiv ASTRO-PH collaboration network | 18,772 | 198,050 (paper: 18,722 / 198,110) | – | `https://snap.stanford.edu/data/ca-AstroPh.txt.gz` |
| `biogrid_human_3.4.136.txt.gz` | PPI for link prediction: BioGRID release 3.4.136 (June 2016), *Homo sapiens*, human–human interactions, Entrez ids, unique undirected pairs | 16,043 | 213,996 | – | built from `BIOGRID-ORGANISM-3.4.136.tab2.zip` (downloads.thebiogrid.org release archive) |
| (built in) | Les Misérables co-appearance network | 77 | 254 | – | `networkx.les_miserables_graph()` |

The `.mat` files contain two sparse matrices: `network` (adjacency) and `group` (node × label, 0/1).
All graphs are treated as undirected; self-loops are removed (only PPI has them, 894).

**PPI for link prediction.** The paper uses "the PPI network for Homo Sapiens" from BioGRID with
19,706 nodes and 390,633 edges, without naming the release. No 2016–2019 release we checked
(3.4.136, 3.4.150, 3.4.158, 3.4.164, 3.5.169) has that many human–human edges
(214k → 313k unique pairs), so the exact graph cannot be recovered. We use release 3.4.136,
the one published right before the paper (June 2016). Its graph is smaller and sparser than the paper's.
