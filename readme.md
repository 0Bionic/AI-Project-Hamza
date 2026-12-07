# node2vec from scratch

Reimplementation of *node2vec: Scalable Feature Learning for Networks* (Grover & Leskovec, KDD 2016).
Muhammad Hamza Bin Tariq (mb09640), Hassan Akhter (ha10609).

## How node2vec works, and where each step lives

```
graph  ->  alias tables  ->  biased random walks  ->  Skip-gram  ->  one 128-number vector per node
           (Phase 1)         (Phase 2)                 (Phase 3)      -> classifier / link predictor
```

| Step | File | What it does |
|---|---|---|
| graph storage | `src/graph.py` | loads the datasets; stores each node's neighbour list (CSR arrays) |
| alias method | `src/alias.py` | a lookup table that samples from a fixed distribution in O(1) |
| 1. preprocessing | `src/walker.py` | one alias table per **directed edge** t → v for the rule α(t,x)·w(v,x) (α = 1/p, 1 or 1/q) |
| 2. walks | `src/walker.py` | r = 10 walks of length l = 80 from every node, O(1) per step (+ a naive walker for comparison) |
| 3. Skip-gram | `src/skipgram.py` | PyTorch: (centre, context) pairs from a window of k = 10, negative-sampling loss, training loop |
| all three | `src/pipeline.py` | `node2vec_embeddings(graph, p, q)` runs the whole algorithm |
| baseline | `src/spectral.py` | spectral clustering: top-128 eigenvectors of the normalised Laplacian |
| baseline | DeepWalk | the same pipeline with p = q = 1 |
| evaluation | `src/evaluation.py` | node classification (Micro/Macro-F1), 10-fold CV choice of p, q, link prediction (AUC) |

We wrote all of it ourselves; no node2vec, word2vec/gensim or graph-learning library is used.
The walker loops use Numba (`@njit`), which compiles ordinary Python loops to machine code so they run ~100× faster.

## Setup
```
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest tests -q
```

## Demo
```
py -3.10 -m pytest -q tests
py -3.10 main.py --dataset ppi --p 4 --q 1 --evaluate
py -3.10 experiments/exp7_pq_visualization.py --dataset lesmis --method pca --grid 0.25 1 4
```

## Run
```
python main.py --dataset ppi --p 4 --q 1 --evaluate                      # node2vec, paper's p, q for PPI
python main.py --dataset ppi --p 1 --q 1 --evaluate                      # DeepWalk
python main.py --dataset blogcatalog --p 0.25 --q 0.25 --evaluate
```

## Experiments (each writes `results/*.json` and `results/figures/*.png`)
Paper settings everywhere: d = 128, r = 10, l = 80, k = 10, one epoch, 5 negatives, p, q ∈ {0.25, 0.5, 1, 2, 4}.

| Script | Paper | What |
|---|---|---|
| `exp1_walk_sanity.py` | Fig. 2 | sampled vs exact transition probabilities (is the walk correct?) |
| `exp3_pq_grid.py` | §4.2 | Macro/Micro-F1 heatmaps over the p–q grid + choosing p, q by 10-fold CV on 10% labels |
| `exp2_classification.py` | Table 2, Fig. 4 | Spectral / DeepWalk / node2vec on BlogCatalog and PPI, 10%–90% labelled, 5 seeds |
| `exp4_link_prediction.py` | Table 4 | Facebook: heuristics, Spectral, DeepWalk, node2vec, 4 edge operators |
| `exp5_les_miserables.py` | Fig. 3 | Les Misérables case study: does q switch clusters from communities to roles? (not in our runs) |
| `exp6_sampling_speed.py` | Fig. 6 | alias vs naive sampling; scalability on random graphs up to 10⁶ nodes |
| `exp7_pq_visualization.py` | proposal | p–q visualisation tool: PCA / t-SNE of the embeddings across the p–q grid |

To rerun everything, run Exp. 3 before Exp. 2, because Exp. 2 uses the p, q that Exp. 3 selects.

## Report and slides
* `report/node2vec_final_report.pdf`: the final report.
* `presentation/node2vec_presentation.pptx`: the slides of our talk.
