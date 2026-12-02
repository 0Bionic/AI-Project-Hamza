"""
Run node2vec end-to-end on one dataset and (optionally) evaluate it.

Examples
  python main.py --dataset ppi --p 4 --q 1
  python main.py --dataset blogcatalog --p 0.25 --q 0.25 --evaluate
  python main.py --dataset lesmis --p 1 --q 0.5 --dim 16 --epochs 20
  python main.py --dataset ppi --p 1 --q 1 --save results/ppi_deepwalk.npy   (DeepWalk)
  python main.py --dataset wikipedia --p 4 --q 0.5 --trainer word2vec --evaluate
"""
import argparse
import warnings

import numpy as np

from src.evaluation import evaluate_node_classification
from src.graph import DATA_FILES, load_dataset
from src.pipeline import TRAINERS, node2vec_embeddings

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description="node2vec from scratch")
    ap.add_argument("--dataset", default="ppi", choices=list(DATA_FILES) + ["lesmis"])
    ap.add_argument("--p", type=float, default=1.0, help="return parameter")
    ap.add_argument("--q", type=float, default=1.0, help="in-out parameter")
    ap.add_argument("--dim", type=int, default=128, help="embedding dimension d")
    ap.add_argument("--num-walks", type=int, default=10, help="walks per node r")
    ap.add_argument("--walk-length", type=int, default=80, help="walk length l")
    ap.add_argument("--window", type=int, default=10, help="context size k")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trainer", default="sgd", choices=TRAINERS,
                    help="sgd: PyTorch SGD with word2vec's recipe (default); adam: PyTorch SparseAdam; "
                         "word2vec: Numba one-pair-at-a-time SGD (CPU)")
    ap.add_argument("--evaluate", action="store_true", help="node classification at 10%%..90%% labelled")
    ap.add_argument("--save", default=None, help="path to save the embeddings (.npy)")
    args = ap.parse_args()

    graph, labels = load_dataset(args.dataset)
    print(graph)

    emb, timings, _ = node2vec_embeddings(graph, p=args.p, q=args.q, dim=args.dim, num_walks=args.num_walks,
                                          walk_length=args.walk_length, window=args.window,
                                          epochs=args.epochs, seed=args.seed, trainer=args.trainer)
    if args.save:
        np.save(args.save, emb)
        print("saved embeddings to", args.save)

    if args.evaluate:
        if labels is None:
            print("this dataset has no node labels; use experiments/exp4_link_prediction.py instead")
            return
        res = evaluate_node_classification(emb, labels, repeats=3)
        print("labelled  Micro-F1  Macro-F1")
        for ratio, r in res.items():
            print(f"  {ratio:.0%}     {np.mean(r['micro']):.4f}    {np.mean(r['macro']):.4f}")


if __name__ == "__main__":
    main()
