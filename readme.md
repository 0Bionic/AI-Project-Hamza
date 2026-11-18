# node2vec from scratch

Reimplementation of *node2vec: Scalable Feature Learning for Networks* (Grover & Leskovec, KDD 2016).
Muhammad Hamza Bin Tariq (mb09640), Hassan Akhter (ha10609).

Everything is implemented by us. No node2vec, word2vec/gensim or PyTorch-Geometric code is used:

| Phase | File | What it does |
|---|---|---|
| graph storage | `src/graph.py` | CSR arrays + loaders for BlogCatalog, PPI, Facebook, Les Misérables |
| alias method | `src/alias.py` | O(K) table build (Vose), O(1) sampling |
| 1. preprocessing | `src/walker.py` | one alias table per **directed edge** for the 2nd-order rule α(t,x)·w(v,x) |
| 2. walks | `src/walker.py` | r walks of length l per node, O(1) per step (+ naive versions for comparison) |
| 3. Skip-gram | `src/skipgram.py` | negative-sampling loss in PyTorch, trained on GPU |
| baseline | `src/spectral.py` | top-d eigenvectors of the normalized Laplacian |
| evaluation | `src/evaluation.py` | multi-label classification (Micro/Macro-F1), link prediction (AUC, 4 operators, 4 heuristics) |

Hot loops use Numba (`@njit`): plain Python loops compiled to machine code.

## Setup
```
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest tests -q
```

## Run
```
python main.py --dataset blogcatalog --p 0.25 --q 0.25 --evaluate
python main.py --dataset ppi --p 1 --q 1 --evaluate          # DeepWalk
```

## Experiments (each writes `results/*.json` and `results/figures/*.png`)
| Script | What |
|---|---|
| `experiments/exp1_walk_sanity.py` | sampled vs exact transition probabilities |
| `experiments/exp2_classification.py` | Spectral / DeepWalk / node2vec on BlogCatalog and PPI (paper Table 2, Fig. 4) |
| `experiments/exp3_pq_grid.py` | Macro/Micro-F1 heatmaps over p, q ∈ {0.25, 0.5, 1, 2, 4} |
| `experiments/exp4_link_prediction.py` | Facebook link prediction (paper Table 4) |
| `experiments/exp5_les_miserables.py`, `exp5b_lesmis_window.py` | Les Misérables case study + q / window sweeps |
| `experiments/exp6_sampling_speed.py` | alias vs naive sampling, Erdős–Rényi scalability |

`python report/build_report.py` rebuilds the study notes `report/node2vec_interim_notes.pdf` from the results.
