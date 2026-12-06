"""
Builds report/node2vec_final_report.pdf from results/*.json and results/figures/*.png.
Run after the experiments:   python report/build_final_report.py
Every number in the PDF is read from the result files, so the text always matches the results.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer  # noqa: E402
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402

import style  # noqa: E402
from style import INK2, RULE, S, Paragraph, bullets, box, code, eq, h1, h2, h3, load, para, pct, story, table  # noqa: E402

OUT = os.path.join(style.ROOT, "report", "node2vec_final_report.pdf")
CLS = ["blogcatalog", "ppi", "wikipedia"]
LNK = ["facebook", "arxiv"]
NICE = {"blogcatalog": "BlogCatalog", "ppi": "PPI", "wikipedia": "Wikipedia", "facebook": "Facebook",
        "arxiv": "arXiv ASTRO-PH"}
OPS = ["Average", "Hadamard", "Weighted-L1", "Weighted-L2"]
GREY = "<font color='#52514e'>"

# ---------------------------------------------------------------- results
exp1 = load("exp1_walk_sanity.json")
exp2 = {d: load(f"exp2_classification_{d}.json") for d in CLS}
exp3 = {d: load(f"exp3_pq_grid_{d}.json") for d in CLS}
exp4 = {d: load(f"exp4_link_prediction_{d}.json") for d in LNK}
exp5 = load("exp5_lesmis.json")
exp6 = load("exp6_sampling_speed.json")
exp10 = load("exp10_pq_visualization.json")
SEEDS = exp2["blogcatalog"]["seeds"]


def m(d, method, ratio="0.5", metric="macro"):
    return exp2[d]["summary"][method][ratio][f"{metric}_mean"]


def sd(d, method, ratio="0.5", metric="macro"):
    return exp2[d]["summary"][method][ratio][f"{metric}_std"]


def paper(d, method):
    return exp2[d]["paper"][method]


def gain(d, method="node2vec (paper p,q)"):
    return 100 * (m(d, method) / m(d, "DeepWalk") - 1)


def paper_gain(d):
    return 100 * (paper(d, "node2vec") / paper(d, "DeepWalk") - 1)


def pq_str(pq):
    return f"{pq[0]:g}, {pq[1]:g}"


_fig_no = [0]


def figure(name, width_cm, caption):
    _fig_no[0] += 1
    style.figure(name, width_cm, f"Figure {_fig_no[0]}. {caption}")


# ---------------------------------------------------------------- derived facts (used in the text)
max_err = max(r["max_abs_error"] for r in exp1)
cells = [(d, op) for d in LNK for op in OPS]
n2v_ge_dw_links = sum(exp4[d]["node2vec"][op] >= exp4[d]["DeepWalk"][op] for d, op in cells)
best_op = {d: max(OPS, key=lambda o: exp4[d]["node2vec"][o]) for d in LNK}
close_baselines = [d for d in ("blogcatalog", "ppi") if abs(m(d, "DeepWalk") - paper(d, "DeepWalk")) < 0.015
                   and abs(m(d, "Spectral") - paper(d, "Spectral")) < 0.015]
er = exp6["erdos_renyi"]
bc = exp6["datasets"]["BlogCatalog"]
les = exp5["part_a"]
sweep = exp5["sweep"]          # 6 clusters
sweep3 = exp5["sweep_k3"]      # 3 clusters

# ================================================================ TITLE
story.append(Spacer(1, 4.0 * cm))
story.append(Paragraph("node2vec from Scratch", S["title"]))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("Final report: reimplementation and reproduction", S["subtitle"]))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph("Grover &amp; Leskovec, <i>node2vec: Scalable Feature Learning for Networks</i> (KDD 2016)",
                       S["subtitle"]))
story.append(Spacer(1, 0.9 * cm))
story.append(Paragraph("Muhammad Hamza Bin Tariq (mb09640) &nbsp;·&nbsp; Hassan Akhter (ha10609)", S["subtitle"]))
story.append(Spacer(1, 1.6 * cm))
box("Abstract", [
    "!We reimplemented node2vec from scratch: the second-order biased random walk with alias sampling, a Skip-gram "
    "model with negative sampling in PyTorch, and the paper’s evaluation protocols. On node classification "
    f"(Macro-F1, 50% labelled, {SEEDS} seeds) node2vec with the paper’s p, q scores {m('blogcatalog', 'node2vec (paper p,q)'):.3f} "
    f"on BlogCatalog (paper {paper('blogcatalog', 'node2vec'):.3f}), {m('ppi', 'node2vec (paper p,q)'):.3f} on PPI "
    f"(paper {paper('ppi', 'node2vec'):.3f}) and {m('wikipedia', 'node2vec (paper p,q)'):.3f} on Wikipedia "
    f"(paper {paper('wikipedia', 'node2vec'):.3f}); DeepWalk scores {m('blogcatalog', 'DeepWalk'):.3f}, "
    f"{m('ppi', 'DeepWalk'):.3f} and {m('wikipedia', 'DeepWalk'):.3f} (paper {paper('blogcatalog', 'DeepWalk'):.3f}, "
    f"{paper('ppi', 'DeepWalk'):.3f}, {paper('wikipedia', 'DeepWalk'):.3f}). In link prediction node2vec is at least "
    f"as good as DeepWalk in {n2v_ge_dw_links} of {len(cells)} dataset–operator combinations. We also show what p and q "
    "do with heatmaps over the p–q grid, a Les Misérables case study and a visualisation tool, and measure how much "
    "faster alias sampling is than naive sampling."])

story.append(PageBreak())
story.append(Paragraph("Contents", S["h1"]))
toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
story.append(toc)

# ================================================================ 1. INTRODUCTION
h1("1. Introduction")
para("Machine-learning models need a fixed-length feature vector for every example, but a node in a network has no "
     "natural one. node2vec learns a d-dimensional vector for every node from the graph structure alone, without "
     "labels, so that standard classifiers can use nodes as inputs. It borrows word2vec’s Skip-gram from NLP: random "
     "walks turn the graph into “sentences”, and nodes that appear near each other in walks get similar vectors.")
para("Its contribution over DeepWalk is the walk. A second-order biased walk with a return parameter p and an in-out "
     "parameter q can stay local (BFS-like, which the paper links to structural roles such as hubs) or move outward (DFS-like, "
     "which captures communities). This report describes our implementation, the experiments of the paper we "
     "reproduced, and how our numbers compare with the published ones.")
h2("1.1 What we proposed and what we delivered")
table([["Proposal item", "Delivered"],
       ["Biased 2nd-order walks with alias sampling", "src/walker.py, src/alias.py; checked against exact probabilities (§5.1)"],
       ["Skip-gram with negative sampling in PyTorch, training loop", "src/skipgram.py (§2.1, §3)"],
       ["Node classification: BlogCatalog, PPI, 10–90% labelled", "§5.2, plus Wikipedia as a third dataset"],
       ["Link prediction: Facebook", "§5.4, plus arXiv ASTRO-PH as a second dataset"],
       ["Baselines: DeepWalk, spectral clustering (LINE if time allows)", "DeepWalk and spectral (§5.2, §5.4); LINE not included"],
       ["Macro-F1 heatmaps over p, q; p, q ablation", "§5.3, with the paper’s cross-validation choice of p, q"],
       ["Alias vs naive sampling, scalability on Erdős–Rényi graphs", "§5.6"],
       ["p–q visualisation tool (PCA / t-SNE)", "experiments/exp10_pq_visualization.py (§5.7)"],
       ["Case study of homophily vs structural equivalence", "Les Misérables (§5.5)"]],
      [8.0, 9.0])

# ================================================================ 2. METHOD
h1("2. Method")
h2("2.1 Skip-gram with negative sampling")
para("node2vec learns f : V → R<super>d</super> by maximising the log-probability of observing each node’s sampled "
     "neighbourhood N<sub>S</sub>(u) given f(u). Every pair (centre u, context c) where c appears within k positions "
     "of u in some walk is a training example. The exact softmax over all nodes is too expensive, so, as in word2vec, "
     "it is replaced by negative sampling:")
eq("loss(u, c) = − log σ( f(u)·g(c) ) − Σ<sub>k=1..K</sub> log σ( −f(u)·g(n<sub>k</sub>) ),  "
   "n<sub>k</sub> ~ P<sub>n</sub>(v) ∝ count(v)<super>0.75</super>")
para("f is the table of node vectors we keep (the embedding), g a second table of context vectors used only during "
     "training, σ the sigmoid and K = 5 the number of random negative nodes. The first term pulls a node and its real "
     "context together, the second pushes it away from random nodes.")
h2("2.2 The 2nd-order biased random walk")
para("After moving t → v, the next node x ∈ N(v) is chosen with probability ∝ α<sub>pq</sub>(t, x)·w<sub>vx</sub>, "
     "with α = 1/p if x = t (go back), α = 1 if x is also a neighbour of t (stay close), and α = 1/q otherwise (move "
     "away). Low q gives DFS-like walks (homophily), high q BFS-like walks (structural equivalence); p = q = 1 is the "
     "uniform walk of DeepWalk.")
h2("2.3 The three phases (Algorithm 1 of the paper)")
bullets([
    "<b>Phase 1, preprocessing</b>: the next-step distribution depends on the edge t → v just walked, so we build one "
    "alias table per directed edge (deg(v) entries each). After that, every step of every walk costs O(1).",
    "<b>Phase 2, walks</b>: r = 10 rounds; in each round every node starts one walk of length l = 80, in shuffled order.",
    "<b>Phase 3, Skip-gram</b>: (centre, context) pairs from a window of k = 10, the loss above, one pass over the walks.",
])

# ================================================================ 3. IMPLEMENTATION
h1("3. Implementation")
table([["File", "Content"],
       ["src/graph.py", "graph storage (CSR arrays: one sorted neighbour list per node) and dataset loaders"],
       ["src/alias.py", "the alias method: O(K) table build (Vose), O(1) draw"],
       ["src/walker.py", "Phase 1 (one alias table per directed edge) and Phase 2 (walks); a naive walker and a "
                         "pure-Python walker for the speed comparison"],
       ["src/skipgram.py", "Phase 3 in PyTorch: pair generation, the negative-sampling loss, the training loop"],
       ["src/pipeline.py, main.py", "the whole algorithm in one call; command-line entry point"],
       ["src/spectral.py", "spectral clustering baseline: top-d eigenvectors of the normalised Laplacian"],
       ["src/evaluation.py", "node classification (F1), 10-fold CV choice of p, q, link prediction (AUC)"],
       ["experiments/", "one script per experiment; each writes results/*.json and results/figures/*.png"],
       ["tests/", "10 correctness tests (alias sampling, transition probabilities, pairs, training, splits)"]],
      [4.2, 12.8])
para("The walker loops are compiled with Numba (@njit), which turns ordinary Python loops into machine code; the "
     "code reads as plain Python. Skip-gram runs on the GPU with PyTorch.")
h2("3.1 Training details")
para("Each training step takes 64 walks, forms all (centre, context) pairs within the window, draws 5 negatives per "
     "pair, computes the mean loss, back-propagates, and updates the two embedding tables with SparseAdam "
     "(learning rate 0.01), an adaptive variant of stochastic gradient descent that only updates the rows used in "
     "the batch. One epoch, as in the paper. Initialisation follows word2vec: small random node vectors, zero "
     "context vectors.")
para("The paper trains with word2vec’s plain SGD. We use Adam because it trains stably with large GPU batches without "
     "tuning a learning-rate schedule. We also leave out two optional word2vec tricks (sub-sampling of frequent nodes "
     "and a randomly shrinking window) to keep the trainer short and easy to follow. §6 discusses the effect.")

# ================================================================ 4. SETUP
h1("4. Experimental setup")
table([["Setting", "Paper", "Ours"],
       ["d, r, l, k", "128, 10, 80, 10", "128, 10, 80, 10"],
       ["Skip-gram training", "SGD, 1 epoch (word2vec)", "SparseAdam lr 0.01, 1 epoch, 5 negatives, 64 walks per batch"],
       ["p, q grid", "{0.25, 0.5, 1, 2, 4}", "{0.25, 0.5, 1, 2, 4}"],
       ["p, q selection", "10-fold CV on 10% labelled data", "10-fold CV on a fixed random 10% of nodes (Macro-F1)"],
       ["Classifier", "one-vs-rest logistic regression, L2", "one-vs-rest logistic regression (L2); each test node gets "
                                                          "its top-k labels, k = its true number of labels"],
       ["Repetitions", "10 random seeds", f"{SEEDS} seeds, each with its own embedding and train/test split"],
       ["Link prediction", "remove 50% of edges, residual graph connected; equal number of non-edges",
        "same; classifier on 50% of the pairs, AUC on the other 50%; p, q chosen per operator on validation pairs"]],
      [3.0, 5.0, 9.0])
h2("4.1 Datasets")
rows = [["Dataset", "Task", "Nodes", "Edges", "Labels", "Paper (nodes / edges)"]]
for d, task, pap in [("blogcatalog", "classification", "10,312 / 333,983"), ("ppi", "classification", "3,890 / 76,584"),
                     ("wikipedia", "classification", "4,777 / 184,812"), ("facebook", "link prediction", "4,039 / 88,234"),
                     ("arxiv", "link prediction", "18,722 / 198,110")]:
    if d in exp2:
        n, e, lab = exp2[d]["graph"]["nodes"], exp2[d]["graph"]["edges"], exp2[d]["graph"]["labels"]
    else:
        n, e, lab = exp4[d]["nodes"], exp4[d]["edges"], "–"
    rows.append([NICE[d], task, f"{n:,}", f"{e:,}", lab, pap])
rows.append(["Les Misérables", "case study", "77", "254", "–", "77 / 254"])
table(rows, [3.0, 2.8, 1.8, 2.0, 1.4, 6.0])
para("We count each undirected edge once; the paper counts both directions for PPI and Wikipedia (hence the doubled "
     "edge counts). Every evaluation uses the full test split.", "small")

# ================================================================ 5. RESULTS
h1("5. Results")
h2("5.1 Is the walk correct? (Exp. 1)")
figure("exp1_walk_sanity.png", 15.5, "Exact node2vec transition probabilities (from the formula) vs frequencies of "
       "200,000 draws from our alias tables, on the toy graph of the paper’s Figure 2.")
para(f"For every (p, q) setting tested, the sampled frequencies match the exact probabilities to within {max_err:.4f}. "
     "For example, with p = 4 and q = 0.25 the four neighbours get probabilities 0.027, 0.108, 0.432 and 0.432: the "
     "walk almost always moves outward.")

h2("5.2 Multi-label classification (Exp. 2, paper Table 2 and Figure 4)")
rows = [["Algorithm"] + [NICE[d] for d in CLS]]
for meth, label in [("Spectral", "Spectral"), ("DeepWalk", "DeepWalk"), ("node2vec (paper p,q)", "node2vec (paper’s p, q)")]:
    key = "node2vec" if meth.startswith("node2vec") else meth
    rows.append([label] + [f"{m(d, meth):.4f} ± {sd(d, meth):.4f} {GREY}(paper {paper(d, key):.4f})</font>" for d in CLS])
rows.append(["node2vec (p, q from our CV)"] + [f"{m(d, 'node2vec'):.4f} {GREY}(p, q = {pq_str(exp2[d]['pq'])})</font>"
                                               for d in CLS])
rows.append(["Gain of node2vec over DeepWalk"] + [f"{gain(d):+.1f}% {GREY}(paper {paper_gain(d):+.1f}%)</font>" for d in CLS])
table(rows, [4.4, 4.2, 4.2, 4.2])
para(f"Table. Macro-F1 at 50% labelled data, mean ± std over {SEEDS} seeds (paper values in grey). The paper’s p, q are "
     + ", ".join(f"{NICE[d]} ({pq_str(exp2[d]['paper_pq'])})" for d in CLS) + ".", "caption")
for d in CLS:
    figure(f"exp2_classification_{d}.png", 16, f"{NICE[d]}: Micro- and Macro-F1 vs fraction of labelled nodes "
           f"(10%–90%), mean ± std over {SEEDS} seeds.")
items = []
if close_baselines:
    items.append("<b>Baselines.</b> Spectral and DeepWalk are within 0.015 of the paper on "
                 + " and ".join(NICE[d] for d in close_baselines) + ", so our data and evaluation are set up like theirs.")
for d in CLS:
    items.append(f"<b>{NICE[d]}.</b> node2vec {m(d, 'node2vec (paper p,q)'):.4f} vs DeepWalk {m(d, 'DeepWalk'):.4f}: "
                 f"{gain(d):+.1f}% (paper {paper_gain(d):+.1f}%). With the p, q our cross-validation chose "
                 f"({pq_str(exp2[d]['pq'])}): {m(d, 'node2vec'):.4f}.")
items.append("<b>Micro vs Macro.</b> Micro-F1 pools all decisions, so frequent labels dominate it; Macro-F1 averages the "
             "F1 of each label, so rare labels count equally. Macro-F1 is lower on every dataset because rare labels are "
             "harder; it is the metric the paper reports in its Table 2.")
bullets(items)

h2("5.3 The p–q grid and choosing p, q (Exp. 3)")
for d in CLS:
    figure(f"exp3_pq_grid_{d}.png", 16, f"{NICE[d]}: Micro/Macro-F1 at 50% labelled for every (p, q). Dashed: DeepWalk "
           "(p = q = 1). Orange: the cell chosen by 10-fold cross-validation on 10% of the labels.")
items = []
for d in CLS:
    rows3 = exp3[d]["rows"]
    best = max(rows3, key=lambda r: r["macro"])
    dw = next(r for r in rows3 if r["p"] == 1 and r["q"] == 1)
    cv = [r["cv10_macro"] for r in rows3]
    low_q = np.mean([r["macro"] for r in rows3 if r["q"] < 1])
    high_q = np.mean([r["macro"] for r in rows3 if r["q"] > 1])
    items.append(f"<b>{NICE[d]}.</b> Best cell on the test split: p = {best['p']:g}, q = {best['q']:g} "
                 f"(Macro-F1 {best['macro']:.4f}, DeepWalk cell {dw['macro']:.4f}). Mean Macro-F1 for q &lt; 1: "
                 f"{low_q:.4f}; for q &gt; 1: {high_q:.4f}. Cross-validation chose {pq_str(exp3[d]['selected_pq'])} "
                 f"(paper {pq_str(exp2[d]['paper_pq'])}); its CV scores span only {min(cv):.3f}–{max(cv):.3f}, so the "
                 "choice is sensitive to noise.")
bullets(items)

h2("5.4 Link prediction (Exp. 4, paper Table 4)")
for d in LNK:
    e = exp4[d]
    rows = [["Method", "Average", "Hadamard", "Weighted-L1", "Weighted-L2"]]
    for meth in ["Spectral", "DeepWalk", "node2vec"]:
        rows.append([meth] + [f"{e[meth][o]:.4f} {GREY}({e['paper'][meth][o]:.4f})</font>" for o in OPS])
    rows.append(["node2vec p, q (per operator)"] + [e["node2vec_best_pq"][o] for o in OPS])
    h3(f"{NICE[d]} ({e['nodes']:,} nodes, {e['edges']:,} edges)")
    table(rows, [4.2, 3.2, 3.2, 3.2, 3.2])
    hrow = [["Heuristic"] + list(e["heuristics"]),
            ["AUC (paper)"] + [f"{v:.4f} ({e['paper']['heuristics'][k]:.4f})" for k, v in e["heuristics"].items()]]
    table(hrow, [3.0, 3.5, 3.5, 3.5, 3.5])
for d in LNK:
    figure(f"exp4_link_prediction_{d}.png", 16, f"{NICE[d]}: link-prediction AUC per operator, ours (left) vs the paper "
           "(right). Dashed: best heuristic.")
cn = {d: exp4[d]["heuristics"]["Common Neighbors"] for d in LNK}
bullets([
    f"node2vec is at least as good as DeepWalk in {n2v_ge_dw_links} of {len(cells)} dataset–operator combinations. "
    "The best operator for node2vec is " + ", ".join(f"{best_op[d]} on {NICE[d]}" for d in LNK) + ".",
    "In the paper Hadamard works best: Skip-gram trains f(u)·g(v) to be large for co-occurring nodes, and summing the "
    "Hadamard features gives a dot product. In our runs Hadamard, Weighted-L1 and Weighted-L2 are all well above "
    "Average, and Weighted-L2 is slightly ahead, so the paper’s preference for Hadamard does not reproduce.",
    "Almost every number, including the training-free heuristics, is higher than in the paper (Common Neighbours: "
    + ", ".join(f"{cn[d]:.3f} vs {exp4[d]['paper']['heuristics']['Common Neighbors']:.3f} on {NICE[d]}" for d in LNK)
    + f"). The exception is DeepWalk with Hadamard on arXiv ({exp4['arxiv']['DeepWalk']['Hadamard']:.3f} vs "
      f"{exp4['arxiv']['paper']['DeepWalk']['Hadamard']:.3f}). A heuristic has no training, so its difference must come from "
      "the test pairs or the data. Our negatives are uniformly random non-edges, which rarely share a neighbour and are easy "
      "to reject; the paper also describes random non-edges, so we do not know what it did differently.",
])

h2("5.5 Les Misérables case study (Exp. 5, paper Figure 3)")
figure("exp5_lesmis_network.png", 16.5, "Les Misérables, d = 16, k-means clusters of the embeddings. Left: p = 1, "
       "q = 0.5. Right: p = 1, q = 2. Both use 6 clusters and one seed.")
figure("exp5_lesmis_q_sweep.png", 15, "Modularity (how well clusters match communities) and degree η² (how well "
       "clusters match node degree, a proxy for structural role) as q varies (p = 1), with 3 and with 6 clusters.")
bullets([
    f"The embeddings recover the communities of the novel: modularity is {sweep['modularity'][1][0]:.2f} at q = 0.5 "
    "with 6 clusters (mean of 5 seeds).",
    "The paper’s figure shows communities at q = 0.5 and structural roles at q = 2. <b>We could not reproduce this "
    f"switch.</b> At q = 2 the clusters are still communities: modularity {sweep['modularity'][3][0]:.2f} and degree η² "
    f"{sweep['degree_eta2'][3][0]:.2f}, against {sweep['modularity'][1][0]:.2f} and {sweep['degree_eta2'][1][0]:.2f} at "
    "q = 0.5.",
    "The paper uses 6 clusters for q = 0.5 and 3 for q = 2. The number of clusters changes modularity by itself "
    f"(with 3 clusters it is {sweep3['modularity'][1][0]:.2f} at q = 0.5 and {sweep3['modularity'][3][0]:.2f} at q = 2), so "
    "we compare settings only at the same number of clusters.",
])

h2("5.6 Alias vs naive sampling, and scalability (Exp. 6, paper Figure 6)")
figure("exp6_scalability.png", 14, "Erdős–Rényi graphs with average degree 10, 10<super>2</super> to 10<super>6</super> "
       "nodes: time of each phase (log–log).")
rows = [["Dataset", "Σ deg² (M)", "tables (MB)", "prep. (s)", "alias walks (s)", "naive walks (s)", "Python (s, proj.)"]]
for name, a in exp6["datasets"].items():
    rows.append([name, f"{a['sum_deg_sq_M']:.0f}", f"{a['alias_table_MB']:.0f}", f"{a['alias_preprocess_s']:.2f}",
                 f"{a['alias_walks_s']:.2f}", f"{a['naive_walks_s']:.2f}", f"{a['python_projected_s']:.0f}"])
table(rows, [2.6, 2.0, 2.2, 2.0, 2.6, 2.6, 3.0])
n = np.array(er["n"], dtype=float)
walk_slope = np.polyfit(np.log10(n[1:]), np.log10(np.array(er["alias_walks_s"])[1:]), 1)[0]
trained = [(a, b) for a, b in zip(er["n"], er["train_s"]) if b is not None]
bullets([
    f"On BlogCatalog the alias walker does {bc['alias_steps_per_s'] / 1e6:.1f} M steps/s, "
    f"{bc['alias_steps_per_s'] / bc['naive_steps_per_s']:.0f}× faster than a naive sampler compiled the same way and "
    f"about {bc['alias_steps_per_s'] / bc['python_steps_per_s']:.0f}× faster than plain Python. The price is memory: "
    f"{bc['alias_table_MB'] / 1000:.1f} GB of tables, built in {bc['alias_preprocess_s']:.1f} s.",
    f"Walk time grows with slope {walk_slope:.2f} on the log–log plot from 10<super>3</super> to 10<super>6</super> "
    "nodes (1.0 = linear). Training time: " + ", ".join(f"{int(a):,} nodes {b:.0f} s" for a, b in trained)
    + "; training dominates the total time, as the paper notes.",
])

h2("5.7 The p–q visualisation tool (Exp. 10, proposal)")
figure("exp10_pq_pca_lesmis.png", 15, "Les Misérables: PCA of the embeddings for every (p, q); colours are the "
       "communities found at p = 1, q = 0.5, marker size is the degree.")
figure("exp10_pq_tsne_lesmis.png", 15, "The same with t-SNE.")
figure("exp10_pq_tsne_blogcatalog.png", 13, "BlogCatalog: t-SNE for p, q ∈ {0.25, 1, 4}, nodes coloured by their "
       "label (only nodes with exactly one of the 6 most frequent labels).")
lt = exp10["lesmis_tsne"]
bullets([
    "The tool (python experiments/exp10_pq_visualization.py --dataset … --method pca|tsne --grid …) draws one 2-D "
    "projection per (p, q) with fixed node colours, so the same nodes can be followed across the grid.",
    f"On Les Misérables the communities stay separated (t-SNE silhouette {min(lt.values()):.2f}–{max(lt.values()):.2f}). "
    "On BlogCatalog the 39 overlapping labels cannot be separated in two dimensions; the classifier uses all 128.",
])

# ================================================================ 6. DISCUSSION
h1("6. Discussion")
h2("6.1 What reproduces")
bullets([
    f"The walk is exact (§5.1), and alias sampling makes it O(1) per step and {bc['alias_steps_per_s'] / bc['naive_steps_per_s']:.0f}× "
    "faster than naive sampling (§5.6).",
    "On BlogCatalog, outward walks (low q) work better than local ones, and the best grid cell is the paper’s (§5.3).",
    f"In link prediction node2vec is at least as good as DeepWalk in {n2v_ge_dw_links} of {len(cells)} cases (§5.4).",
] + ([f"Spectral and DeepWalk land close to the paper on {' and '.join(NICE[d] for d in close_baselines)} (§5.2)."]
     if close_baselines else []))
h2("6.2 What differs, and why")
bullets([
    f"<b>The size of node2vec’s lead.</b> On BlogCatalog node2vec beats DeepWalk by {gain('blogcatalog'):+.1f}% "
    f"instead of the paper’s {paper_gain('blogcatalog'):+.1f}%. Possible reasons: our simpler trainer (Adam, no "
    "sub-sampling, fixed window) differs from word2vec’s, we average fewer seeds, and the paper reports no error bars.",
    "<b>Link-prediction numbers are higher</b> in almost every cell, including the heuristics. Random non-edges make the "
    "test easy, but we do not know what the paper did differently (§5.4). Our best operator is Weighted-L2, not Hadamard.",
    "<b>Structural roles on Les Misérables.</b> With equal numbers of clusters, q makes almost no difference (§5.5).",
    "<b>p, q selection</b> by cross-validation on 10% of the labels is noisy: the 25 settings score within a narrow "
    "range, so our choice can differ from the paper’s (§5.3).",
])
h2("6.3 Deviations from the paper and the proposal")
bullets([
    "Skip-gram is trained with SparseAdam instead of word2vec’s SGD, without sub-sampling or a dynamic window (§3.1).",
    f"{SEEDS} random seeds instead of 10, to fit our compute budget.",
    "LINE, listed in the proposal as optional (“if time allows”), is not included.",
    "Extra datasets beyond the proposal: Wikipedia (classification) and arXiv ASTRO-PH (link prediction).",
    "Scalability: training is timed up to 10<super>5</super> nodes; sampling up to 10<super>6</super>.",
])
h2("6.4 Limitations")
bullets([
    "The p–q grid uses one seed per cell, so small differences between cells are within noise.",
    "Random non-edges make link prediction easy; degree-matched negatives would be a harder, fairer test.",
    "node2vec is transductive: a new node needs new walks and retraining.",
])

h1("7. Conclusion")
para("We built a complete node2vec pipeline from scratch and ran the paper’s main experiments with its parameters. "
     "The walk works as described: it follows the exact probabilities and is cheap with alias tables, and node2vec "
     "matches or beats DeepWalk on most tasks. We could not reproduce the switch from communities to structural roles "
     "on Les Misérables. The "
     "size of node2vec’s advantage is smaller than the paper reports, which we attribute partly to our simpler "
     "training setup and partly to details the paper does not state.")

h1("Appendix: reproducing everything")
code("""
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest tests -q                          # 10 correctness tests

.\\run_all.ps1                                      # every experiment in order + this PDF
# or one at a time (Exp. 3 before Exp. 2, which uses its selected p, q):
python experiments/exp1_walk_sanity.py              # is the walk correct?
python experiments/exp3_pq_grid.py                  # p-q heatmaps + CV selection
python experiments/exp2_classification.py          # paper Table 2, Figure 4
python experiments/exp4_link_prediction.py         # paper Table 4
python experiments/exp5_les_miserables.py          # paper Figure 3
python experiments/exp6_sampling_speed.py          # paper Figure 6
python experiments/exp10_pq_visualization.py       # p-q visualisation tool
python report/build_final_report.py                # this PDF

python main.py --dataset ppi --p 4 --q 1 --evaluate
""")


# ---------------------------------------------------------------- build
def on_page(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Body", 8.5)
        canvas.setFillColor(INK2)
        canvas.drawString(2 * cm, 1.2 * cm, "node2vec from scratch · final report")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(2 * cm, 1.55 * cm, A4[0] - 2 * cm, 1.55 * cm)
    canvas.restoreState()


class Doc(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        level = getattr(flowable, "_toc_level", None)
        if level is not None:
            self.notify("TOCEntry", (level, flowable.getPlainText(), self.page))


if __name__ == "__main__":
    doc = Doc(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
              title="node2vec from scratch: final report", author="M. Hamza Bin Tariq, Hassan Akhter")
    doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", OUT)
