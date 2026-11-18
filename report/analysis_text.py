"""Hand-written analysis paragraphs for the report. `g` = globals of build_report.py (data + helpers)."""
from reportlab.platypus import Spacer


def sections(g):
    Paragraph = g["Paragraph"]          # the symbol-aware Paragraph from build_report.py
    S, exp2, exp3, exp4, exp5, exp5b, exp6 = g["S"], g["exp2"], g["exp3"], g["exp4"], g["exp5"], g["exp5b"], g["exp6"]
    m50, s50, pct, grid_best, f4 = g["m50"], g["s50"], g["pct"], g["grid_best"], g["f4"]

    def P(text, style="body"):
        return Paragraph(text, S[style])

    def B(items):
        return [Paragraph(t, S["bullet"], bulletText="•") for t in items]

    def QA(q, a):
        return [Paragraph(f"<b>Q: {q}</b>", S["body"]), Paragraph(a, S["bullet"], bulletText="→"), Spacer(1, 3)]

    out = {}

    # ------------------------------------------------------------------ link prediction
    pp4 = exp4["paper"]
    h = exp4["heuristics"]
    best_h_name = max(h, key=h.get)
    grid4 = exp4["node2vec_grid"]
    had_vals = [v["Hadamard"] for v in grid4.values()]
    nonavg = [exp4[m][o] for m in ["DeepWalk", "node2vec"] for o in ["Hadamard", "Weighted-L1", "Weighted-L2"]]
    out["LINK_ANALYSIS_PLACEHOLDER"] = B([
        f"<b>On our split, Facebook link prediction is saturated.</b> The heuristics already reach "
        f"{min(h[k] for k in h if k != 'Pref. Attachment'):.3f}–{max(h.values()):.3f} (Common Neighbours, Jaccard, Adamic-Adar), "
        f"and DeepWalk/node2vec with Hadamard, Weighted-L1 or Weighted-L2 all land in {min(nonavg):.3f}–{max(nonavg):.3f}. "
        f"All 9 (p, q) settings give a Hadamard AUC between {min(had_vals):.4f} and {max(had_vals):.4f}. Differences "
        "this small are within noise, so <b>this experiment cannot separate the methods</b>. The paper also reports a tie "
        "between node2vec and DeepWalk for Hadamard on Facebook (0.9680 vs 0.9680).",
        f"<b>What does reproduce</b>: the embedding operators Hadamard/L1/L2 beat the best heuristic "
        f"({best_h_name}, {h[best_h_name]:.4f}), and <b>Average is clearly the worst operator</b> "
        f"({exp4['DeepWalk']['Average']:.3f} for DeepWalk; paper {pp4['DeepWalk']['Average']:.3f}). Averaging f(u) and f(v) "
        "throws away whether the two vectors <i>agree</i>. Hadamard and the L1/L2 distances measure agreement dimension by "
        "dimension, which is exactly what Skip-gram optimises (a large f(u)·g(v) for nodes that co-occur).",
        f"<b>Our heuristic scores are much higher than the paper's</b> (Common Neighbours {h['Common Neighbors']:.3f} vs "
        f"{pp4['heuristics']['Common Neighbors']:.3f}). The heuristics involve no training and no randomness, so this "
        "difference can only come from how the positive and negative pairs are sampled. Facebook is a union of very dense "
        "ego-networks, so a <i>uniformly random</i> non-edge almost always joins two nodes with no common neighbour, which "
        "makes negatives easy to recognise. The paper does not describe its sampling in more detail; it probably produced "
        "harder pairs.",
        f"<b>Spectral + Hadamard is surprisingly strong</b> ({exp4['Spectral']['Hadamard']:.3f}; paper "
        f"{pp4['Spectral']['Hadamard']:.3f}). This has a clean explanation. Our spectral features are eigenvectors x<sub>i</sub> "
        "of the normalised adjacency, and the Hadamard feature is x<sub>i</sub>(u)·x<sub>i</sub>(v). Logistic regression "
        "then learns weights λ<sub>i</sub> for Σ<sub>i</sub> λ<sub>i</sub> x<sub>i</sub>(u)x<sub>i</sub>(v), i.e. a learned "
        "low-rank reconstruction of the adjacency matrix, which is a strong link predictor. The paper's lower number "
        "suggests it used a different variant (e.g. other eigenvectors or no normalisation).",
        "<b>Next step</b>: harder negatives (e.g. pairs at distance 2) and the other two graphs of the paper (PPI, arXiv), "
        "where the paper reports larger differences between methods.",
    ])

    # ------------------------------------------------------------------ Les Mis
    sw, w5 = exp5["sweep"], exp5b
    mod = {q: v[0] for q, v in zip(sw["q"], sw["modularity"])}
    eta = {q: v[0] for q, v in zip(sw["q"], sw["degree_eta2"])}
    w_eta1 = w5["q=2.0"]["degree_eta2"][0][0]
    w_eta10 = w5["q=2.0"]["degree_eta2"][-1][0]
    w_mod1 = w5["q=2.0"]["modularity"][0][0]
    w_mod10 = w5["q=2.0"]["modularity"][-1][0]
    out["LESMIS_ANALYSIS_PLACEHOLDER"] = B([
        f"<b>With the paper's window (k = 10), q has almost no effect on what the clusters capture.</b> Modularity "
        f"stays between {min(mod.values()):.2f} and {max(mod.values()):.2f} for q from 0.25 to 4, and degree η² "
        f"between {min(eta.values()):.2f} and {max(eta.values()):.2f}. On this graph every setting mainly finds "
        "communities.",
        f"<b>The window size matters much more than q.</b> With k = 1 (only direct neighbours count as context) "
        f"the clusters become clearly more role-based: degree η² rises from {w_eta10:.2f} to {w_eta1:.2f} and modularity "
        f"drops from {w_mod10:.2f} to {w_mod1:.2f} (q = 2). With k = 10 and 80-step walks on a 77-node graph, the "
        "context of every node covers most of its community no matter how the walk is biased.",
        "<b>Interpretation.</b> A BFS-like walk only produces structural-equivalence embeddings if the Skip-gram "
        "context is also local. The paper's Figure 3 (bottom) is therefore hard to reproduce from p and q alone. "
        "This matches the later criticism (e.g. struc2vec, Ribeiro et al. 2017) that node2vec captures structural "
        "equivalence only between <i>nearby</i> nodes, since two hubs in different parts of the graph never appear "
        "in the same walk.",
        "<b>Limitation of the measurement</b>: degree η² only measures one aspect of a role (degree). Bridge-ness "
        "(betweenness η², stored in results/exp5_lesmis.json) was below 0.02 in every setting.",
    ])

    # ------------------------------------------------------------------ speed
    ds = exp6["datasets"]
    er = exp6["erdos_renyi"]
    bc = ds["BlogCatalog"]
    out["SPEED_ANALYSIS_PLACEHOLDER"] = B([
        f"<b>Alias vs naive (both compiled with Numba).</b> On BlogCatalog the alias walker needs "
        f"{bc['alias_walks_s']:.1f} s for all {exp6['r']}×{exp6['l']}×10,312 steps against {bc['naive_walks_s']:.1f} s for the "
        f"naive walker ({bc['naive_walks_s'] / bc['alias_walks_s']:.0f}× faster), plus a one-off {bc['alias_preprocess_s']:.1f} s "
        "preprocessing. The gap grows with degree: a naive step costs O(deg(v) + deg(t)), and random walks visit "
        "high-degree nodes more often (a node is visited with probability ∝ its degree).",
        f"On sparse, low-degree graphs the gap is small (Erdős–Rényi with average degree 10: naive "
        f"{er['naive_walks_s'][-1]:.1f} s vs alias {er['alias_walks_s'][-1]:.1f} s at 1M nodes), and the precomputation is not worth its memory.",
        f"<b>Plain Python is the real bottleneck</b>: ≈{bc['python_steps_per_s'] / 1000:.0f}k steps/s against "
        f"{bc['alias_steps_per_s'] / 1e6:.1f}M steps/s for the compiled alias walker, i.e. "
        f"≈{bc['python_projected_s'] / 60:.0f} min instead of {bc['alias_walks_s']:.0f} s for one set of BlogCatalog walks.",
        "<b>Scalability</b> (Figure 10): time per walk step in microseconds for n = "
        + ", ".join(f"{n:,}: {1e6 * t / (n * exp6['r'] * exp6['l']):.2f}" for n, t in zip(er["n"], er["alias_walks_s"]))
        + f". The algorithm does O(1) work per step, but the measured cost per step grows once the alias tables "
        "no longer fit in the CPU cache (≈10 MB at n = 10,000) and every step becomes a random memory access. So "
        "the scaling is linear in the number of steps up to a memory-bandwidth constant, not perfectly flat. At 1M "
        f"nodes (800M steps): {er['preprocess_s'][-1]:.1f} s preprocessing + {er['alias_walks_s'][-1]:.0f} s walking, "
        f"{er['table_MB'][-1]:.0f} MB of tables. The paper's Figure 6 shows the same near-linear trend.",
        "<b>Memory is the real cost of the alias approach</b>: Σ deg² grows much faster than |E| on graphs with hubs "
        "(BlogCatalog: 0.67M directed edges but 369M table entries).",
    ])

    # ------------------------------------------------------------------ observations
    bp, bq, bv = grid_best("blogcatalog")
    out["OBSERVATIONS_PLACEHOLDER"] = B([
        "<b>The implementation is correct.</b> The sampled transition probabilities match the exact formula (Exp. 1), "
        "and the parameter-free spectral baseline reproduces the paper's numbers to the 3rd decimal (Exp. 2).",
        f"<b>The classification baselines reproduce.</b> DeepWalk Macro-F1 at 50%: PPI {f4(m50('ppi', 'DeepWalk'))} "
        f"(paper 0.1768), BlogCatalog {f4(m50('blogcatalog', 'DeepWalk'))} (paper 0.2110).",
        f"<b>The flexibility of node2vec helps when the data has a clear preference.</b> On BlogCatalog low q "
        f"(DFS, homophily) is consistently better, and the best grid cell ({bp}, {bq}) is the paper's. node2vec beats "
        f"DeepWalk at every labelled fraction ({pct(m50('blogcatalog', 'node2vec'), m50('blogcatalog', 'DeepWalk'))} "
        "Macro-F1 at 50%).",
        "<b>When the data has no preference, node2vec ≈ DeepWalk</b> (the PPI grid is flat). Since DeepWalk is the "
        "special case p = q = 1, tuned node2vec should never be worse, only more expensive (p, q search + alias memory).",
        "<b>Our link-prediction protocol is too easy</b>: on Facebook every reasonable method scores about 0.98–0.99 AUC, "
        "including simple heuristics, so it cannot rank the methods yet. The operator ranking (Average clearly worst) does "
        "reproduce.",
        "<b>Macro-F1 is the harder and more informative metric</b> (rare labels). On BlogCatalog the node2vec gain is "
        f"larger in Macro-F1 ({pct(m50('blogcatalog', 'node2vec'), m50('blogcatalog', 'DeepWalk'))}) than in Micro-F1 "
        f"({pct(m50('blogcatalog', 'node2vec', 'micro'), m50('blogcatalog', 'DeepWalk', 'micro'))}), so the biased walks "
        "help the rare interest groups most.",
        "<b>The structural-equivalence claim is the weakest part of the paper</b> in our experiments: q alone does not "
        "turn communities into roles on Les Misérables; a small context window does.",
    ])

    out["GAP_PLACEHOLDER"] = [P(
        f"Our node2vec reaches {f4(m50('blogcatalog', 'node2vec'))} Macro-F1 against the paper's 0.2581, while our "
        f"DeepWalk is close to the paper's ({f4(m50('blogcatalog', 'DeepWalk'))} vs 0.2110). So the gain shrinks from "
        f"+22.3% to {pct(m50('blogcatalog', 'node2vec'), m50('blogcatalog', 'DeepWalk'))}. Candidate explanations, "
        "which we will test as ablations:")] + B([
        "<b>Optimisation differences.</b> The paper trains with word2vec's SGD (linearly decaying learning rate, "
        "one pair at a time). We use SparseAdam on large GPU batches. Hub nodes receive many updates per batch, and "
        "biased walks visit hubs differently from uniform walks, so the optimiser may interact with p and q.",
        "<b>word2vec details we have not implemented yet</b>: subsampling of frequent nodes (gensim default 10<super>−3</super>), "
        "which down-weights hubs, and the dynamic window, which gives nearby context more weight. Both change the "
        "effective neighbourhood, which is exactly what p and q control.",
        "<b>Variance and selection.</b> The paper reports the best (p, q) found by cross-validation and averages 10 seeds. "
        "Our std on BlogCatalog is ≈0.005, so it does not explain a 0.04 gap, but model selection over 25 settings "
        "favours the luckiest one.",
        "<b>What we can rule out</b>: the data and the evaluation protocol. The deterministic spectral baseline matches the "
        "paper (0.0405 vs 0.0405 on BlogCatalog) and DeepWalk is close, so the gap is specific to how the biased walks are turned into embeddings.",
    ])

    out["CHALLENGES_PLACEHOLDER"] = B([
        f"<b>Memory of the 2nd-order alias tables.</b> BlogCatalog needs {exp6['datasets']['BlogCatalog']['sum_deg_sq_M']:.0f}M "
        "table entries. A dictionary with one pair of float64/int64 arrays per edge (as in the reference code) would need "
        "≈6 GB plus the overhead of 668k separate objects, built in a slow Python loop. We designed a flat CSR layout instead: "
        "one offsets array plus float32/int32 arrays, 3 GB in total, built in parallel in about 1 s.",
        "<b>Finding the alias table of the current edge in O(1).</b> Solved with the CSR edge-id trick (the sampled "
        "neighbour index gives the id of the next edge directly), so no (t, v) → table lookup is needed.",
        f"<b>Speed of Python.</b> The pure-Python walker would need ≈{exp6['datasets']['BlogCatalog']['python_projected_s'] / 60:.0f} "
        "min of walking per (p, q) setting on BlogCatalog, i.e. most of a day for the 25-cell grid, before any training. "
        "Numba solved this without rewriting the logic in C.",
        "<b>Skip-gram training on GPU.</b> word2vec updates one pair at a time; on a GPU we need large batches, where a hub "
        "node can appear hundreds of times in one batch. We therefore chose SparseAdam (per-row adaptive step) over plain "
        "SGD; with lr 0.01 and one epoch it matches the paper's DeepWalk numbers. We tried lr 0.025 and 3 epochs on PPI: "
        "both were worse (Macro-F1 0.162 and 0.175 vs 0.184). Plain SGD with learning-rate decay is still to be tested.",
        "<b>Data availability.</b> The original BlogCatalog host (leitang.net) is offline; we recovered the original .mat "
        "file from the Internet Archive and verified node/edge/label counts against the paper.",
        "<b>Evaluation details missing from the paper</b> (multi-label prediction rule, link-prediction split). We followed "
        "the DeepWalk protocol (top-k labels) and kept a spanning tree to satisfy the connectivity requirement.",
    ])

    out["LIMITATIONS_PLACEHOLDER"] = B([
        "3 embedding seeds × 3 splits instead of 10 seeds; the p–q grid uses 1 seed per cell.",
        "(p, q) for Table 2 taken from the paper, not chosen by our own 10-fold cross-validation on 10% labelled data.",
        "The grid search selects (p, q) on the same splits it reports, so its best value is optimistic.",
        "LINE is not implemented yet, and neither is the Wikipedia dataset; link prediction is only on Facebook "
        "(the paper also uses PPI and arXiv).",
        "Fixed context window and no frequent-node subsampling (Section 2.6).",
        "Link prediction: our split uses uniformly random negatives, which are too easy on Facebook (all methods "
        "≈0.99 AUC), so the task does not yet discriminate between methods; p, q were picked on the test pairs.",
        "Alias tables need Σ deg² memory: fine up to BlogCatalog, but a graph with bigger hubs would need a "
        "different strategy (e.g. rejection sampling, as used by later node2vec implementations).",
    ])

    out["NEXT_PLACEHOLDER"] = [P("Remaining work, in priority order:")] + B([
        "<b>Close the BlogCatalog gap (ablations):</b> (a) frequent-node subsampling, (b) dynamic window, (c) plain SGD "
        "with linear learning-rate decay as in word2vec, (d) more epochs. One change at a time, DeepWalk and node2vec "
        "side by side.",
        "<b>Proper model selection:</b> choose p, q by 10-fold cross-validation on 10% labelled data, as the paper does, "
        "and report 10 seeds.",
        "<b>LINE baseline</b> (1st + 2nd order, d/2 dimensions each) if time allows, as stated in the proposal.",
        "<b>Link prediction on more graphs</b> (PPI, arXiv ASTRO-PH) and with p, q chosen on a validation split.",
        "<b>p–q visualisation tool</b> (proposal novelty): PCA/t-SNE of the embeddings across the p–q grid for Les "
        "Misérables and BlogCatalog, plus the window-size finding of Experiment 5b.",
        "<b>Scalability:</b> include Skip-gram time in the Erdős–Rényi test (paper Figure 6), and compare alias tables "
        "with rejection sampling for memory.",
        "<b>Robustness</b> (paper Figure 5b): performance with missing and noisy edges on BlogCatalog.",
        "Final report and demo notebook.",
    ])

    qa = []
    qa += QA("What exactly do p and q do?",
             "They reweight the next step after a move t → v: back to t gets 1/p, a common neighbour of t and v gets 1, "
             "a node farther from t gets 1/q. Low q pushes the walk outward (DFS, communities/homophily); high q keeps it "
             "near t (BFS, local structure/structural equivalence). Low p makes it backtrack often.")
    qa += QA("Why is it called a 2nd-order walk?",
             "The transition probabilities depend on the current node and the previous node, so the state of the "
             "Markov chain is an edge, not a node.")
    qa += QA("How does DeepWalk relate to node2vec?",
             "DeepWalk is node2vec with p = q = 1 (uniform walks). Same Skip-gram training. That is why it is our baseline; "
             "the paper also switches DeepWalk to negative sampling for a fair comparison, and so do we.")
    qa += QA("Explain the alias method.",
             "K columns of height 1, each split between its own outcome (prob[i]) and one alias outcome. Pick a column "
             "uniformly, then a uniform number decides bottom or top. O(K) to build (Vose's small/large lists), O(1) to sample.")
    qa += QA("Why one alias table per edge and not per node?",
             "The distribution depends on (t, v). A per-node table would only give a 1st-order walk. Cost: Σ deg² entries "
             "(3 GB for BlogCatalog).")
    qa += QA("How do you find the right table during the walk?",
             "In CSR, choosing neighbour k of node v means walking along edge id indptr[v] + k, and that id is the index of "
             "the table needed for the next step. No search, O(1).")
    qa += QA("What is negative sampling and why is it needed?",
             "The softmax normaliser sums over all |V| nodes. Instead, each true pair is contrasted with K = 5 random nodes "
             "drawn ∝ count^0.75: maximise σ(f(u)·g(c)), minimise σ(f(u)·g(n)). Cost O(K·d) per pair.")
    qa += QA("Why two embedding tables (in/out)?",
             "As in word2vec: a node plays two roles, centre and context. Using one table would force f(u)·f(u) to be large, "
             "which is meaningless. We keep the input table as the features.")
    qa += QA("Micro- vs Macro-F1?",
             "Micro pools all decisions (frequent labels dominate); Macro averages per-label F1 (rare labels count equally). "
             "Paper's Table 2 uses Macro.")
    qa += QA("How do you predict multiple labels?",
             "One logistic regression per label (one-vs-rest). For a test node with k true labels we predict its k "
             "highest-scoring labels, the standard DeepWalk/node2vec protocol (it assumes k is known at test time).")
    qa += QA("Why is your BlogCatalog node2vec lower than the paper?",
             "DeepWalk and Spectral match, so data and evaluation are fine; the difference is in training details "
             "(SparseAdam vs SGD, no subsampling, fixed window) and model selection. These are our next ablations (Section 5.2).")
    qa += QA("Why do Hadamard / L1 / L2 work and Average does not?",
             "Hadamard measures per-dimension agreement of f(u) and f(v) (summing it gives the dot product; the classifier "
             "learns a weight per dimension), and L1/L2 measure per-dimension disagreement. Skip-gram puts co-occurring "
             "nodes close together, so agreement is the signal. Average loses it: (a+b)/2 can be the same for very "
             "different a and b. The paper found Hadamard the most stable; on our Facebook split Hadamard, L1 and L2 tie.")
    qa += QA("Your link prediction numbers are higher than the paper's. Why?",
             "Even the training-free heuristics are higher (Common Neighbours 0.98 vs 0.81), so the difference is in how the "
             "pairs are sampled, not in our embeddings. Uniformly random non-edges in Facebook's dense ego-networks are easy "
             "negatives. We will use harder negatives and add PPI/arXiv.")
    qa += QA("Did you use any library for node2vec?",
             "No. NetworkX only loads Les Misérables; NumPy/Numba for walks, PyTorch for Skip-gram, scikit-learn only for the "
             "logistic regression/k-means/metrics used in evaluation.")
    qa += QA("What is Numba and does it change the algorithm?",
             "A just-in-time compiler for numerical Python. The code is the same Python loops; Numba compiles them to machine "
             "code. Calling .py_func runs the identical pure-Python version.")
    qa += QA("How do you know the walker is correct?",
             "Unit tests: fast weights equal the readable reference on every edge; sampled frequencies from the tables match "
             "the exact α·w/Z to < 0.003 over 200k samples; walks only follow edges.")
    qa += QA("Complexity?",
             "Preprocessing O(Σ deg²) time and memory; walks O(r·l·|V|) with O(1) per step; training O(r·l·|V|·k·(K+1)·d). "
             "All linear in |V| for bounded degree (Exp. 6).")
    out["QA_PLACEHOLDER"] = qa
    return out
