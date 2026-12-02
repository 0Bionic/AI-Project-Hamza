"""
Builds report/node2vec_final_report.pdf from results/*.json and results/figures/*.png.
Run after the experiments:   python report/build_final_report.py
Every number in the PDF is read from the result files; the discussion text lives in final_text.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer  # noqa: E402
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402

import style  # noqa: E402
from style import (INK2, RULE, S, Paragraph, bullets, box, code, eq, f4, h1, h2, h3, load,  # noqa: E402
                   para, pct, story, table)

OUT = os.path.join(style.ROOT, "report", "node2vec_final_report.pdf")
CLS = ["blogcatalog", "ppi", "wikipedia"]
LNK = ["facebook", "ppi_biogrid", "arxiv"]
NICE = {"blogcatalog": "BlogCatalog", "ppi": "PPI", "wikipedia": "Wikipedia", "facebook": "Facebook",
        "ppi_biogrid": "PPI (BioGRID)", "arxiv": "arXiv ASTRO-PH"}
OPS = ["Average", "Hadamard", "Weighted-L1", "Weighted-L2"]

# ---------------------------------------------------------------- results
R = {
    "exp1": load("exp1_walk_sanity.json"),
    "exp2": {d: load(f"exp2_classification_{d}.json") for d in CLS},
    "exp3": {d: load(f"exp3_pq_grid_{d}.json") for d in CLS},
    "exp4": {d: load(f"exp4_link_prediction_{d}.json") for d in LNK},
    "exp5": load("exp5_lesmis.json"),
    "exp5b": load("exp5b_lesmis_window.json"),
    "exp6": load("exp6_sampling_speed.json"),
    "exp7": load("exp7_trainer_ablation.json"),
    "exp8": load("exp8_sensitivity.json"),
    "exp9": load("exp9_perturbation.json"),
    "exp10": load("exp10_pq_visualization.json"),
}
exp2, exp3, exp4 = R["exp2"], R["exp3"], R["exp4"]


def m(d, method, ratio="0.5", metric="macro"):
    return exp2[d]["summary"][method][ratio][f"{metric}_mean"]


def sd(d, method, ratio="0.5", metric="macro"):
    return exp2[d]["summary"][method][ratio][f"{metric}_std"]


_fig_no = [0]


def figure(name, width_cm, caption):
    """style.figure with automatic numbering: a caption starting with 'Figure.' becomes 'Figure N.'."""
    if caption.startswith("Figure."):
        _fig_no[0] += 1
        caption = caption.replace("Figure.", f"Figure {_fig_no[0]}.", 1)
    style.figure(name, width_cm, caption)


def pq_str(pq):
    return f"{pq[0]:g}, {pq[1]:g}"


import final_text  # noqa: E402  (uses the helpers above through `globals()`)

T = final_text.texts(globals())

# ================================================================ TITLE
story.append(Spacer(1, 4.0 * cm))
story.append(Paragraph("node2vec from Scratch", S["title"]))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("Final report: a full reimplementation and reproduction study", S["subtitle"]))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph("Grover &amp; Leskovec, <i>node2vec: Scalable Feature Learning for Networks</i> (KDD 2016)",
                       S["subtitle"]))
story.append(Spacer(1, 0.9 * cm))
story.append(Paragraph("Muhammad Hamza Bin Tariq (mb09640) &nbsp;·&nbsp; Hassan Akhter (ha10609)", S["subtitle"]))
story.append(Spacer(1, 1.6 * cm))
box("Abstract", ["!" + T["abstract"]])

story.append(PageBreak())
story.append(Paragraph("Contents", S["h1"]))
toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
story.append(toc)

# ================================================================ 1. INTRODUCTION
h1("1. Introduction")
for t in T["intro"]:
    para(t)
h2("1.1 What we set out to do (proposal) and what we delivered")
table([["Proposal item", "Status", "Where"]] + T["proposal_rows"], [7.2, 6.0, 3.8])

# ================================================================ 2. METHOD
h1("2. Method")
h2("2.1 Skip-gram objective with negative sampling")
para("node2vec learns f : V → R<super>d</super> by maximising the log-probability of observing each node's "
     "sampled neighbourhood N<sub>S</sub>(u) given f(u). With negative sampling (Mikolov et al. 2013), every "
     "(centre u, context c) pair found within k positions of each other in a walk contributes")
eq("loss(u, c) = − log σ( f(u)·g(c) ) − Σ<sub>k=1..K</sub> log σ( −f(u)·g(n<sub>k</sub>) ),  "
   "n<sub>k</sub> ~ P<sub>n</sub>(v) ∝ count(v)<super>0.75</super>")
para("with K = 5 negatives, f the node features we keep and g a second table of context vectors.")
h2("2.2 The 2nd-order biased random walk")
para("After moving t → v, the next node x ∈ N(v) is chosen with probability ∝ α<sub>pq</sub>(t, x)·w<sub>vx</sub>, "
     "with α = 1/p if x = t (return), α = 1 if x is also a neighbour of t, and α = 1/q otherwise (move outward). "
     "Low q gives DFS-like walks (homophily), high q BFS-like walks (structural equivalence); p = q = 1 is DeepWalk.")
h2("2.3 Algorithm and data structures")
bullets([
    "<b>Phase 1, preprocessing</b>: one alias table per directed edge t → v (deg(v) entries each, "
    "Σ<sub>v</sub> deg(v)<super>2</super> in total), stored flat in CSR order so that the id of the edge just walked "
    "is the index of the next table: O(1) per step without any lookup.",
    "<b>Phase 2, walks</b>: r = 10 rounds, one walk of length l = 80 from every node per round, in shuffled order.",
    "<b>Phase 3, optimisation</b>: SGD on the Skip-gram objective, using word2vec's recipe, as the authors' "
    "reference code does: learning rate 0.025 decaying linearly to 0.0001, sub-sampling of frequent nodes (10<super>−3</super>), "
    "dynamic window, one epoch.",
])

# ================================================================ 3. IMPLEMENTATION
h1("3. Implementation")
table([["File", "Content"],
       ["src/graph.py", "CSR graph, loaders for the 7 datasets"],
       ["src/alias.py", "alias method (Vose): O(K) build, O(1) draw (Numba)"],
       ["src/walker.py", "Phase 1 edge alias tables (parallel), Phase 2 walks; naive and pure-Python walkers for comparison"],
       ["src/skipgram.py", "Phase 3 in PyTorch: SGNS model, batched SGD with word2vec's recipe (default), SparseAdam (interim)"],
       ["src/word2vec.py", "Phase 3 one pair at a time like word2vec.c (Numba, Hogwild): reference / cross-check"],
       ["src/line.py", "LINE baseline: 1st + 2nd order, d/2 each, edge sampling (Numba, Hogwild)"],
       ["src/spectral.py", "spectral clustering baseline: top-d eigenvectors of the normalised Laplacian"],
       ["src/evaluation.py", "node classification, 10-fold CV selection of p, q, link-prediction splits, operators, heuristics"],
       ["src/pipeline.py, main.py", "Algorithm 1 in one call; command-line entry point"],
       ["experiments/exp1..exp10", "one script per experiment; each writes results/*.json and results/figures/*.png"],
       ["tests/", "11 correctness tests (alias sampling, transition probabilities, trainers, LINE, splits, gradients)"]],
      [4.2, 12.8])
h2("3.1 Changes since the interim report")
bullets(T["changes"])
h2("3.2 Making batched SGD behave like word2vec")
for t in T["sgd_design"]:
    para(t)

# ================================================================ 4. SETUP
h1("4. Experimental setup")
table([["Setting", "Paper", "Ours"],
       ["d, r, l, k", "128, 10, 80, 10", "128, 10, 80, 10"],
       ["Optimisation", "SGD, 1 epoch (word2vec)", "SGD, 1 epoch, lr 0.025 → 0.0001, 5 negatives, sub-sampling 1e-3, dynamic window"],
       ["p, q grid", "{0.25, 0.5, 1, 2, 4}", "{0.25, 0.5, 1, 2, 4}"],
       ["p, q selection", "10-fold CV on 10% labelled data", "10-fold CV on a fixed random 10% of nodes (Macro-F1)"],
       ["Classifier", "one-vs-rest logistic regression, L2", "one-vs-rest logistic regression (liblinear, L2); top-k label prediction"],
       ["Repetitions", "10 random seeds", "10 seeds; each with its own embedding and train/test split"],
       ["LINE", "d/2 1st order + d/2 2nd order", "64 + 64, K = 5, lr 0.025 linear decay, r·l·|V| edge samples per order"],
       ["Link prediction", "remove 50% of edges, residual connected; equal number of non-edges",
        "same (random spanning forest protected); classifier on 50% of pairs, AUC on the other 50%; "
        "p, q chosen per operator on a validation part of the training pairs"]],
      [3.0, 5.0, 9.0])
h2("4.1 Datasets")
rows = [["Dataset", "Task", "Nodes", "Edges", "Labels", "Paper (nodes / edges)"]]
for d, task, paper in [("blogcatalog", "classification", "10,312 / 333,983"), ("ppi", "classification", "3,890 / 76,584"),
                       ("wikipedia", "classification", "4,777 / 184,812"), ("facebook", "link prediction", "4,039 / 88,234"),
                       ("ppi_biogrid", "link prediction", "19,706 / 390,633"), ("arxiv", "link prediction", "18,722 / 198,110")]:
    if d in exp2:
        n, e, lab = exp2[d]["graph"]["nodes"], exp2[d]["graph"]["edges"], exp2[d]["graph"]["labels"]
    else:
        n, e, lab = exp4[d]["nodes"], exp4[d]["edges"], "–"
    rows.append([NICE[d], task, f"{n:,}", f"{e:,}", lab, paper])
rows.append(["Les Misérables", "case study", "77", "254", "–", "77 / 254"])
table(rows, [3.0, 2.8, 1.8, 2.0, 1.4, 6.0])
para(T["dataset_note"], "small")

# ================================================================ 5. RESULTS
h1("5. Results")
h2("5.1 Correctness of the walker (Exp. 1)")
figure("exp1_walk_sanity.png", 15.5, "Figure. Exact node2vec transition probabilities (from the formula) vs "
       "frequencies of 200,000 draws from our alias tables, on the toy graph of the paper's Figure 2.")
para(T["exp1"])

h2("5.2 Multi-label classification (Exp. 2, paper Table 2 and Figure 4)")
rows = [["Algorithm"] + [NICE[d] for d in CLS]]
for meth in ["Spectral", "DeepWalk", "LINE", "node2vec"]:
    rows.append([meth] + [f"{m(d, meth):.4f} ± {sd(d, meth):.4f} <font color='#52514e'>(paper {exp2[d]['paper'][meth]:.4f})</font>"
                          for d in CLS])
rows.append(["node2vec (p, q) chosen by our CV"] + [pq_str(exp2[d]["pq"]) + f" <font color='#52514e'>(paper "
                                                      f"{pq_str(exp2[d]['paper_pq'])})</font>" for d in CLS])
rows.append(["node2vec with the paper's (p, q)"] + [f"{m(d, 'node2vec (paper p,q)'):.4f}" for d in CLS])
rows.append(["Gain of node2vec over DeepWalk"] + [f"{pct(m(d, 'node2vec'), m(d, 'DeepWalk'))} <font color='#52514e'>"
                                                    f"(paper {100 * (exp2[d]['paper']['node2vec'] / exp2[d]['paper']['DeepWalk'] - 1):+.1f}%)</font>"
                                                    for d in CLS])
table(rows, [4.4, 4.2, 4.2, 4.2])
para("Table 1. Macro-F1 at 50% labelled data, mean ± std over 10 seeds (paper values in grey).", "caption")
for d in CLS:
    figure(f"exp2_classification_{d}.png", 16, f"Figure. {NICE[d]}: Micro- and Macro-F1 vs fraction of labelled "
           "nodes (10%–90%), mean ± std over 10 seeds.")
bullets(T["exp2"])

h2("5.3 The p–q grid and model selection (Exp. 3)")
for d in CLS:
    figure(f"exp3_pq_grid_{d}.png", 16, f"Figure. {NICE[d]}: Micro/Macro-F1 at 50% labelled for every (p, q). Dashed: "
           "DeepWalk. Orange: the cell chosen by 10-fold cross-validation on 10% of the labels.")
bullets(T["exp3"])

h2("5.4 Link prediction (Exp. 4, paper Table 4)")
for d in LNK:
    e = exp4[d]
    rows = [["Method", "Average", "Hadamard", "Weighted-L1", "Weighted-L2"]]
    for meth in ["Spectral", "DeepWalk", "LINE", "node2vec"]:
        rows.append([meth] + [f"{e[meth][o]:.4f} <font color='#52514e'>({e['paper'][meth][o]:.4f})</font>" for o in OPS])
    rows.append(["node2vec p, q (per operator)"] + [e["node2vec_best_pq"][o] for o in OPS])
    h3(f"{NICE[d]} ({e['nodes']:,} nodes, {e['edges']:,} edges)")
    table(rows, [4.2, 3.2, 3.2, 3.2, 3.2])
    hrow = [["Heuristic"] + list(e["heuristics"]),
            ["AUC (paper)"] + [f"{v:.4f} ({e['paper']['heuristics'][k]:.4f})" for k, v in e["heuristics"].items()]]
    table(hrow, [3.0, 3.5, 3.5, 3.5, 3.5])
for d in LNK:
    figure(f"exp4_link_prediction_{d}.png", 16, f"Figure. {NICE[d]}: link-prediction AUC per operator, ours (left) "
           "vs the paper (right). Dashed: best heuristic.")
bullets(T["exp4"])

h2("5.5 Les Misérables case study (Exp. 5, paper Figure 3)")
figure("exp5_lesmis_network.png", 16.5, "Figure. Les Misérables, d = 16, k-means clusters. Left: p = 1, q = 0.5. "
       "Right: p = 1, q = 2.")
figure("exp5_lesmis_q_sweep.png", 15, "Figure. Modularity (homophily) and degree η² (structural role) of the "
       "k-means clusters as q varies (p = 1, 5 seeds).")
figure("exp5b_lesmis_window.png", 15, "Figure. The same two measures as a function of the Skip-gram window k.")
bullets(T["exp5"])

h2("5.6 Parameter sensitivity (Exp. 8, paper Figure 5a)")
figure("exp8_sensitivity.png", 16.5, "Figure. BlogCatalog, 50% labelled: Macro-F1 (solid) and Micro-F1 (dotted) "
       "when one parameter varies and the others stay at d = 128, r = 10, l = 80, k = 10, p = q = 1.")
bullets(T["exp8"])

h2("5.7 Robustness to missing and noisy edges (Exp. 9, paper Figure 5b)")
figure("exp9_perturbation.png", 15.5, "Figure. BlogCatalog, 50% labelled: F1 as edges are removed (left; connected "
       "components preserved) or random edges added (right).")
bullets(T["exp9"])

h2("5.8 Sampling efficiency and scalability (Exp. 6, paper Figure 6)")
figure("exp6_scalability.png", 14, "Figure. Erdős–Rényi graphs with average degree 10, 10<super>2</super> to "
       "10<super>6</super> nodes: time of each phase (log–log).")
rows = [["Dataset", "Σ deg² (M)", "tables (MB)", "prep. (s)", "alias walks (s)", "naive walks (s)", "Python (s, proj.)"]]
for name, a in R["exp6"]["datasets"].items():
    rows.append([name, f"{a['sum_deg_sq_M']:.0f}", f"{a['alias_table_MB']:.0f}", f"{a['alias_preprocess_s']:.2f}",
                 f"{a['alias_walks_s']:.2f}", f"{a['naive_walks_s']:.2f}", f"{a['python_projected_s']:.0f}"])
table(rows, [2.6, 2.0, 2.2, 2.0, 2.6, 2.6, 3.0])
bullets(T["exp6"])

h2("5.9 Which part of the training recipe matters? (Exp. 7)")
rows = [["Trainer", "DeepWalk", "node2vec (0.25, 0.25)", "gain", "train time (s)"]]
for c, v in R["exp7"]["summary"].items():
    rows.append([c, f"{v['DeepWalk']['macro_mean']:.4f}", f"{v['node2vec']['macro_mean']:.4f}", f"{v['gain_pct']:+.1f}%",
                 f"{v['node2vec']['train_s']:.0f}"])
rows.append(["paper", "0.2110", "0.2581", "+22.3%", "–"])
table(rows, [6.0, 2.4, 3.6, 2.0, 3.0])
figure("exp7_trainer_ablation.png", 14, "Figure. BlogCatalog Macro-F1 at 50% labelled for each Skip-gram trainer "
       "(same walks; 3 seeds × 2 splits).")
bullets(T["exp7"])

h2("5.10 The p–q visualisation tool (Exp. 10, proposal)")
figure("exp10_pq_pca_lesmis.png", 15, "Figure. Les Misérables: PCA of the embeddings for every (p, q); colours are the "
       "communities found at p = 1, q = 0.5, marker size is the degree.")
figure("exp10_pq_tsne_lesmis.png", 15, "Figure. The same with t-SNE.")
figure("exp10_pq_tsne_blogcatalog.png", 13, "Figure. BlogCatalog: t-SNE for p, q ∈ {0.25, 1, 4}, nodes coloured by "
       "their label (only nodes with exactly one of the 6 most frequent labels).")
bullets(T["exp10"])

# ================================================================ 6. DISCUSSION
h1("6. Discussion")
h2("6.1 What reproduces")
bullets(T["reproduces"])
h2("6.2 What does not, and why")
bullets(T["gaps"])
h2("6.3 Deviations from the paper and from the proposal")
bullets(T["deviations"])
h2("6.4 Limitations")
bullets(T["limitations"])

h1("7. Conclusion")
for t in T["conclusion"]:
    para(t)

h1("Appendix: reproducing everything")
code("""
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m pytest tests -q                          # 11 correctness tests

.\\run_all.ps1                                      # every experiment in order + this PDF
# or one at a time (Exp. 3 before Exp. 2 and 9, they use its selected p, q):
python experiments/exp1_walk_sanity.py              # Figure 1
python experiments/exp3_pq_grid.py                  # p-q heatmaps + CV selection
python experiments/exp2_classification.py          # Table 1 (paper Table 2), Figure 4
python experiments/exp4_link_prediction.py         # paper Table 4
python experiments/exp5_les_miserables.py          # paper Figure 3
python experiments/exp5b_lesmis_window.py
python experiments/exp6_sampling_speed.py          # paper Figure 6
python experiments/exp7_trainer_ablation.py
python experiments/exp8_sensitivity.py             # paper Figure 5a
python experiments/exp9_perturbation.py            # paper Figure 5b
python experiments/exp10_pq_visualization.py       # p-q visualisation tool
python report/build_final_report.py                # this PDF

python main.py --dataset blogcatalog --p 0.25 --q 0.25 --evaluate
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
