# node2vec from scratch

Reimplementation of *node2vec: Scalable Feature Learning for Networks* (Grover & Leskovec, KDD 2016).
Muhammad Hamza Bin Tariq (mb09640), Hassan Akhter (ha10609).

Everything is implemented by us. No node2vec, word2vec/gensim, LINE or PyTorch-Geometric code is used:

| Phase | File | What it does |
|---|---|---|
| graph storage | `src/graph.py` | CSR arrays + loaders for all 7 datasets |
| alias method | `src/alias.py` | O(K) table build (Vose), O(1) sampling |
| 1. preprocessing | `src/walker.py` | one alias table per **directed edge** for the 2nd-order rule α(t,x)·w(v,x) |
| 2. walks | `src/walker.py` | r walks of length l per node, O(1) per step (+ naive versions for comparison) |
| 3. Skip-gram | `src/skipgram.py` | negative-sampling loss in **PyTorch**; default optimiser = plain **SGD** with word2vec's recipe (lr 0.025 → 0.0001 linear decay, subsampling 1e-3, dynamic window), as in the paper; SparseAdam kept as the interim alternative |
| 3. Skip-gram (check) | `src/word2vec.py` | the same objective trained one pair at a time like `word2vec.c` (Numba, Hogwild); used to cross-check the PyTorch trainer and for the 10⁶-node scalability run |
| baseline | `src/spectral.py` | top-d eigenvectors of the normalized Laplacian |
| baseline | `src/line.py` | LINE: 1st order (d/2) + 2nd order (d/2), edge sampling, as configured in the paper |
| evaluation | `src/evaluation.py` | multi-label classification (Micro/Macro-F1), 10-fold CV selection of p, q on 10% labels, link prediction (AUC, 4 operators, 4 heuristics) |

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
python main.py --dataset ppi --p 1 --q 1 --evaluate                      # DeepWalk
python main.py --dataset wikipedia --p 4 --q 0.5 --trainer word2vec --evaluate
```

## Experiments (each writes `results/*.json` and `results/figures/*.png`)
Paper settings everywhere: d = 128, r = 10, l = 80, k = 10, one epoch, 5 negatives, p, q ∈ {0.25, 0.5, 1, 2, 4}.

| Script | Paper | What |
|---|---|---|
| `exp1_walk_sanity.py` | Fig. 2 | sampled vs exact transition probabilities |
| `exp2_classification.py` | Table 2, Fig. 4 | Spectral / DeepWalk / LINE / node2vec on BlogCatalog, PPI, Wikipedia, 10%–90% labelled, 10 seeds |
| `exp3_pq_grid.py` | §4.2 | Macro/Micro-F1 heatmaps over the p–q grid + the paper's selection (10-fold CV on 10% labels) |
| `exp4_link_prediction.py` | Table 4 | Facebook, PPI (BioGRID), arXiv ASTRO-PH; heuristics, Spectral, DeepWalk, LINE, node2vec |
| `exp5_les_miserables.py`, `exp5b_lesmis_window.py` | Fig. 3 | Les Misérables case study + q / window sweeps |
| `exp6_sampling_speed.py` | Fig. 6 | alias vs naive sampling; Erdős–Rényi scalability 10² … 10⁶ nodes (sampling + optimisation) |
| `exp7_trainer_ablation.py` | – | which word2vec ingredient matters for the node2vec gain on BlogCatalog |
| `exp8_sensitivity.py` | Fig. 5a | sensitivity to p, q, d, r, l, k on BlogCatalog |
| `exp9_perturbation.py` | Fig. 5b | missing and noisy edges on BlogCatalog |
| `exp10_pq_visualization.py` | proposal | p–q visualisation tool: PCA / t-SNE of the embeddings across the p–q grid |

`run_all.ps1` runs everything in the right order (Exp. 3 before Exp. 2/9, because they use its selected p, q).

## Reports
* `python report/build_final_report.py` → `report/node2vec_final_report.pdf` (from `results/`).
* `python report/build_report.py` → `report/node2vec_interim_notes.pdf` (from the snapshot in `results/interim/`).
