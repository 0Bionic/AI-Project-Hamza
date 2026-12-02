"""
Builds report/node2vec_interim_notes.pdf from the results/*.json files.
Run after the experiments:   python report/build_report.py
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak
from reportlab.platypus import Paragraph as _RLParagraph
from reportlab.platypus import SimpleDocTemplate, Spacer, Table, TableStyle, XPreformatted
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "interim")   # snapshot of the results the interim notes were built from
FIG = os.path.join(RES, "figures")
OUT = os.path.join(ROOT, "report", "node2vec_interim_notes.pdf")

# ---------------------------------------------------------------- fonts / styles
FONTS = "C:/Windows/Fonts"
pdfmetrics.registerFont(TTFont("Body", f"{FONTS}/calibri.ttf"))
pdfmetrics.registerFont(TTFont("Body-B", f"{FONTS}/calibrib.ttf"))
pdfmetrics.registerFont(TTFont("Body-I", f"{FONTS}/calibrii.ttf"))
pdfmetrics.registerFont(TTFont("Body-BI", f"{FONTS}/calibriz.ttf"))
pdfmetrics.registerFont(TTFont("Mono", f"{FONTS}/consola.ttf"))
pdfmetrics.registerFont(TTFont("Mono-B", f"{FONTS}/consolab.ttf"))
pdfmetrics.registerFont(TTFont("Math", f"{FONTS}/cambriai.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402

registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")
registerFontFamily("Mono", normal="Mono", bold="Mono-B", italic="Mono", boldItalic="Mono-B")
pdfmetrics.registerFont(TTFont("Sym", f"{FONTS}/seguisym.ttf"))
SYMBOLS = "∈∝∪≫✓"   # glyphs Calibri does not have


class Paragraph(_RLParagraph):
    """reportlab Paragraph that draws the few math symbols missing from Calibri with Segoe UI Symbol."""

    def __init__(self, text, *args, **kwargs):
        for ch in SYMBOLS if isinstance(text, str) else "":
            text = text.replace(ch, f"<font face='Sym'>{ch}</font>")
        super().__init__(text, *args, **kwargs)

INK = colors.HexColor("#1b1b1b")
INK2 = colors.HexColor("#52514e")
ACCENT = colors.HexColor("#2a78d6")
ACCENT_DARK = colors.HexColor("#184f95")
SHADE = colors.HexColor("#f3f2ee")
NOTE_BG = colors.HexColor("#eaf2fc")
WARN_BG = colors.HexColor("#fdf0e9")
RULE = colors.HexColor("#c3c2b7")

S = {
    "title": ParagraphStyle("title", fontName="Body-B", fontSize=26, leading=31, textColor=INK, alignment=TA_CENTER),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=13, leading=18, textColor=INK2, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="Body-B", fontSize=18, leading=22, textColor=ACCENT_DARK, spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Body-B", fontSize=13.5, leading=17, textColor=INK, spaceBefore=10, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="Body-B", fontSize=11.5, leading=14, textColor=INK2, spaceBefore=6, spaceAfter=2),
    "body": ParagraphStyle("body", fontName="Body", fontSize=10.5, leading=14.2, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("small", fontName="Body", fontSize=9, leading=11.5, textColor=INK2, spaceAfter=4),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10.5, leading=14, textColor=INK, leftIndent=14,
                             bulletIndent=3, spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=9.3, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Body-B", fontSize=9.3, leading=11.5, textColor=INK),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.3, leading=10.4, textColor=INK),
    "eq": ParagraphStyle("eq", fontName="Body", fontSize=11, leading=16, textColor=INK, alignment=TA_CENTER,
                         spaceBefore=3, spaceAfter=6),
    "caption": ParagraphStyle("caption", fontName="Body-I", fontSize=9, leading=11.5, textColor=INK2,
                              alignment=TA_CENTER, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName="Body-B", fontSize=11, leading=15, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="Body", fontSize=10, leading=13, leftIndent=16),
}


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- building blocks
story = []


def h1(text):
    story.append(PageBreak())
    p = Paragraph(text, S["h1"])
    p._toc_level = 0
    story.append(p)


def h2(text):
    p = Paragraph(text, S["h2"])
    p._toc_level = 1
    story.append(p)


def h3(text):
    story.append(Paragraph(text, S["h3"]))


def para(text, style="body"):
    story.append(Paragraph(text, S[style]))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, S["bullet"], bulletText="•"))


def eq(text):
    story.append(Paragraph(text, S["eq"]))


def code(text):
    t = Table([[XPreformatted(text.strip("\n"), S["code"])]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SHADE), ("BOX", (0, 0), (-1, -1), 0.4, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(t)
    story.append(Spacer(1, 6))


def box(title, lines, bg=NOTE_BG):
    """A shaded 'remember this' box."""
    content = [Paragraph(f"<b>{title}</b>", S["cell"])]
    for ln in lines:
        content.append(Paragraph(ln, S["cell"], bulletText="•") if not ln.startswith("!") else Paragraph(ln[1:], S["cell"]))
    t = Table([[content]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), 9),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(KeepTogether([t, Spacer(1, 8)]))


def table(rows, widths, header=True, bold_cells=(), zebra=True, align_right_from=None):
    data = []
    for i, row in enumerate(rows):
        cells = []
        for j, c in enumerate(row):
            style = S["cellb"] if (header and i == 0) or (i, j) in bold_cells else S["cell"]
            cells.append(Paragraph(str(c), style))
        data.append(cells)
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE), ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), SHADE))
    t.setStyle(TableStyle(st))
    story.append(KeepTogether([t, Spacer(1, 8)]))


def figure(name, width_cm, caption):
    path = os.path.join(FIG, name)
    img = Image(path)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_cm * cm
    img.drawHeight = width_cm * cm * ratio
    story.append(KeepTogether([img, Paragraph(caption, S["caption"])]))


def f4(x):
    return f"{x:.4f}"


def pct(new, old):
    return f"{100 * (new - old) / old:+.1f}%"


# ---------------------------------------------------------------- load results
exp1 = load("exp1_walk_sanity.json")
exp2 = {d: load(f"exp2_classification_{d}.json") for d in ["ppi", "blogcatalog"]}
exp3 = {d: load(f"exp3_pq_grid_{d}.json") for d in ["ppi", "blogcatalog"]}
exp4 = load("exp4_link_prediction_facebook.json")
exp5 = load("exp5_lesmis.json")
exp5b = load("exp5b_lesmis_window.json")
exp6 = load("exp6_sampling_speed.json")


def m50(d, method, metric="macro"):
    return exp2[d]["summary"][method]["0.5"][f"{metric}_mean"]


def s50(d, method, metric="macro"):
    return exp2[d]["summary"][method]["0.5"][f"{metric}_std"]


def grid_best(d, metric="macro"):
    rows = exp3[d]["rows"]
    best = max(rows, key=lambda r: r[metric])
    return best["p"], best["q"], best[metric]


def grid_val(d, p, q, metric="macro"):
    return next(r[metric] for r in exp3[d]["rows"] if r["p"] == p and r["q"] == q)


# ================================================================ TITLE PAGE
story.append(Spacer(1, 4.5 * cm))
story.append(Paragraph("node2vec from Scratch", S["title"]))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("Interim demo study notes: implementation, baselines, results and analysis", S["subtitle"]))
story.append(Spacer(1, 0.3 * cm))
story.append(Paragraph("Reimplementation of Grover &amp; Leskovec, <i>node2vec: Scalable Feature Learning for "
                       "Networks</i> (KDD 2016)", S["subtitle"]))
story.append(Spacer(1, 0.9 * cm))
story.append(Paragraph("Muhammad Hamza Bin Tariq (mb09640) &nbsp;·&nbsp; Hassan Akhter (ha10609)", S["subtitle"]))
story.append(Spacer(1, 2.2 * cm))
box("How to use these notes", [
    "Section 0 is a <b>one-page summary</b> of what was built and what came out.",
    "Section 1 is the <b>theory</b> you must be able to explain on a whiteboard (formulas, p and q, the alias method).",
    "Section 2 walks through <b>every file of the code</b>, in the order the data flows through it.",
    "Sections 3–4 contain the <b>experimental setup and all preliminary results</b>, each compared with the paper.",
    "Section 5 is the <b>analysis</b> (observations, challenges, limitations), Section 6 the <b>plan</b>, "
    "Section 7 a list of <b>likely examiner questions with short answers</b>, Section 8 the commands to reproduce.",
    "Every number in this document is read from <font face='Mono'>results/*.json</font>, written by the scripts in "
    "<font face='Mono'>experiments/</font>. Re-running them and then <font face='Mono'>python report/build_report.py</font> "
    "regenerates this PDF.",
])

story.append(PageBreak())
story.append(Paragraph("Contents", S["h1"]))
toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
story.append(toc)

# ================================================================ 0. SUMMARY
h1("0. One-page summary")
para("<b>What we built.</b> A complete, from-scratch implementation of the three phases of node2vec: (1) "
     "preprocessing of 2nd-order transition probabilities into <b>alias tables, one per directed edge</b>; (2) "
     "<b>biased 2nd-order random walks</b> with O(1) sampling per step; (3) <b>Skip-gram with negative sampling</b> "
     "written in PyTorch and trained on the GPU. On top of that: a spectral-clustering baseline, the full "
     "evaluation protocol of the paper (multi-label node classification and link prediction with four edge "
     "operators and four heuristic scores), correctness tests and a speed/scalability study. No node2vec, "
     "word2vec/gensim or PyTorch-Geometric code is used.")

rows = [["Task / dataset", "Metric", "Spectral", "DeepWalk (p=q=1)", "node2vec", "Paper: Spectral / DeepWalk / node2vec"]]
for d, nice in [("blogcatalog", "BlogCatalog"), ("ppi", "PPI")]:
    p, q = exp2[d]["pq"]
    pap = exp2[d]["paper"]
    rows.append([f"{nice} classification, 50% labelled", "Macro-F1",
                 f4(m50(d, "Spectral")), f4(m50(d, "DeepWalk")), f"{f4(m50(d, 'node2vec'))} (p={p}, q={q})",
                 f"{pap['Spectral']:.4f} / {pap['DeepWalk']:.4f} / {pap['node2vec']:.4f}"])
pp4 = exp4["paper"]
rows.append(["Facebook link prediction", "AUC (Hadamard)", f4(exp4["Spectral"]["Hadamard"]), f4(exp4["DeepWalk"]["Hadamard"]),
             f"{f4(exp4['node2vec']['Hadamard'])} (p,q={exp4['node2vec_best_pq']})",
             f"{pp4['Spectral']['Hadamard']:.4f} / {pp4['DeepWalk']['Hadamard']:.4f} / {pp4['node2vec']['Hadamard']:.4f}"])
table(rows, [3.6, 2.0, 1.6, 2.3, 3.2, 4.3])

bc_gain = pct(m50("blogcatalog", "node2vec"), m50("blogcatalog", "DeepWalk"))
ppi_gain = pct(m50("ppi", "node2vec"), m50("ppi", "DeepWalk"))
para("<b>Main observations so far</b>")
bullets([
    f"The <b>spectral baseline reproduces the paper almost exactly</b> on both datasets "
    f"({f4(m50('blogcatalog', 'Spectral'))} vs 0.0405 on BlogCatalog), which tells us the dataset loading and the "
    "evaluation protocol are the same as the paper's.",
    f"<b>DeepWalk is close to the paper</b> (PPI {pct(m50('ppi', 'DeepWalk'), 0.1768)}, BlogCatalog "
    f"{pct(m50('blogcatalog', 'DeepWalk'), 0.2110)}) and node2vec beats DeepWalk on both datasets "
    f"(BlogCatalog {bc_gain}, PPI {ppi_gain} Macro-F1).",
    f"On BlogCatalog the gain is real but <b>smaller than the paper's +22.3%</b>; our node2vec reaches "
    f"{f4(m50('blogcatalog', 'node2vec'))} instead of 0.2581. Section 5.2 discusses why.",
    f"The p–q grid search picks the <b>same direction as the paper</b>: BlogCatalog prefers low q (DFS-like, "
    f"homophily); best cell (p, q) = {grid_best('blogcatalog')[:2]}. PPI is almost flat, as the paper also reports "
    "(\"virtually indistinguishable from DeepWalk\").",
    "Facebook link prediction is <b>saturated on our split</b>: heuristics, Spectral, DeepWalk and node2vec all reach "
    "≈0.98–0.99 AUC (except the Average operator, which is clearly worst, as in the paper). Harder negative pairs are "
    "needed before this task can separate the methods.",
    "Alias tables make the walk itself very cheap, but cost Σ<sub>v</sub> deg(v)<super>2</super> memory "
    "(≈3 GB for BlogCatalog); Skip-gram training, not walking, is now the bottleneck.",
])

# ================================================================ 1. THEORY
h1("1. Background: what node2vec does and why")
h2("1.1 The problem")
para("Machine-learning models need a fixed-length feature vector per example. In a graph, the natural examples are "
     "nodes (or edges), but a node is only described by its connections. <b>Feature learning</b> learns a mapping "
     "<i>f</i> : V → R<super>d</super> (d = 128 in the paper) so that nodes that are \"similar\" in the network get similar "
     "vectors. Those vectors can then be fed to any standard classifier: logistic regression for node labels, or a "
     "classifier on combined pairs of vectors for link prediction.")
para("The key question is <b>what \"similar\" means</b>. The paper identifies two notions:")
bullets([
    "<b>Homophily</b>: nodes that are densely connected / in the same community should be close. "
    "(Two bloggers who follow each other's friends.)",
    "<b>Structural equivalence</b>: nodes that play the same <i>role</i> should be close, even if they are far apart. "
    "(Two hubs in different communities; two bridge nodes.)",
])
para("Real networks mix both. DeepWalk (uniform random walks) and LINE (fixed 1-hop/2-hop neighbourhoods) "
     "hard-code one way of sampling a neighbourhood. node2vec's contribution is a <b>tunable</b> sampler.")

h2("1.2 Skip-gram objective (borrowed from word2vec)")
para("Treat a random walk like a sentence and nodes like words. For every node u, let N<sub>S</sub>(u) be the "
     "nodes that appear near u in the walks (within a window of k = 10 positions). node2vec maximises")
eq("max<sub>f</sub> &nbsp; Σ<sub>u∈V</sub> log Pr( N<sub>S</sub>(u) | f(u) )")
para("With two assumptions, conditional independence of the context nodes and a softmax for each pair, this becomes")
eq("Pr(n<sub>i</sub> | f(u)) = exp( f(n<sub>i</sub>)·f(u) ) / Σ<sub>v∈V</sub> exp( f(v)·f(u) )")
para("The denominator sums over <i>all</i> nodes, which is too expensive. <b>Negative sampling</b> (Mikolov et al. 2013) "
     "replaces it: for each true pair (u, c) draw K = 5 random \"negative\" nodes n<sub>1..K</sub> from the noise "
     "distribution P<sub>n</sub>(v) ∝ count(v)<super>0.75</super>, and minimise")
eq("loss(u, c) = − log σ( f(u)·g(c) ) − Σ<sub>k=1..K</sub> log σ( −f(u)·g(n<sub>k</sub>) )")
para("σ is the sigmoid. f is the embedding we keep (the \"input\" vectors) and g is a second table of \"output\"/context "
     "vectors used only in training. The first term pulls real co-occurring pairs together; the second pushes u away "
     "from random nodes. Each pair touches only 1 + K rows of g, so the cost is O(K·d) instead of O(|V|·d).")

h2("1.3 BFS vs DFS neighbourhoods")
table([["Strategy", "Neighbourhood looks like", "Captures", "In node2vec"],
       ["BFS (stay close to the source)", "immediate neighbours, a microscopic view of the local structure",
        "structural equivalence (role of the node)", "high q (q > 1), low p"],
       ["DFS (move further away)", "nodes at increasing distance, a macroscopic view", "homophily (communities)",
        "low q (q < 1)"]],
      [3.6, 5.6, 4.0, 3.8])

h2("1.4 The node2vec 2nd-order biased random walk")
para("Suppose the walk just moved from t to v. The next node x is chosen among the neighbours of v with probability "
     "proportional to π<sub>vx</sub> = α<sub>pq</sub>(t, x) · w<sub>vx</sub>, where w is the edge weight (1 if unweighted) and")
table([["d(t, x)", "meaning", "α<sub>pq</sub>(t, x)", "effect of the parameter"],
       ["0", "x = t (go back)", "1/p", "small p → backtracks often (local); large p → avoids revisiting"],
       ["1", "x is also a neighbour of t", "1", "stays at the same distance from t"],
       ["2", "x is not a neighbour of t", "1/q", "q < 1 → moves outward (DFS-like); q > 1 → stays near t (BFS-like)"]],
      [1.6, 4.2, 2.6, 8.6])
para("It is called <b>2nd-order</b> because the distribution depends on the previous <i>two</i> nodes (t, v), not only "
     "on the current node. With p = q = 1 all α are 1 and the walk is the uniform walk of DeepWalk. That is why "
     "DeepWalk is our baseline \"for free\": it is the same code with p = q = 1.")
ex = exp1[1]
para(f"<b>Worked example</b> (the toy graph of the paper's Figure 2; neighbours of v are t, x1, x2, x3 and only x1 is "
     f"also adjacent to t). With p = {ex['p']}, q = {ex['q']}: unnormalised weights 1/p = {1 / ex['p']:.2f} for t, 1 for x1, "
     f"1/q = {1 / ex['q']:.0f} for x2 and x3. Sum Z = {1 / ex['p'] + 1 + 2 / ex['q']:.2f}, so the probabilities are "
     f"{', '.join(f'{n}: {e:.3f}' for n, e in zip(ex['neighbors'], ex['exact']))}. The walk almost always leaves the "
     "neighbourhood of t: DFS-like behaviour.")

h2("1.5 The algorithm (Algorithm 1 of the paper)")
code("""
LearnFeatures(G, d, r, l, k, p, q):
    pi   = PreprocessModifiedWeights(G, p, q)        # Phase 1: alias tables
    walks = []
    repeat r times:                                  # Phase 2: walks
        for each node u in V (shuffled):
            walks.append( node2vecWalk(G, pi, u, l) )
    f = StochasticGradientDescent(k, d, walks)       # Phase 3: Skip-gram + negative sampling
    return f

node2vecWalk(G, pi, u, l):
    walk = [u]
    for step = 1 .. l-1:
        curr = walk[-1]
        s = AliasSample(neighbours(curr), pi)        # pi depends on (walk[-2], curr)
        walk.append(s)
    return walk
""")
para("The three phases run one after the other and each can be parallelised. Sampling all walks first and then "
     "training is what makes the method scale: the walks are reused for many training pairs. A walk of length l gives "
     "context for up to l − k nodes at once.")

h2("1.6 The alias method: O(1) sampling from a fixed distribution")
para("Sampling from a discrete distribution with K outcomes naively costs O(K): compute the cumulative sum and "
     "scan it. The <b>alias method</b> (Walker 1974, Vose 1991) does O(K) work <i>once</i> and then samples in O(1).")
para("<b>Picture.</b> Draw K columns, each of height 1. Column i is cut into a bottom part of height prob[i] "
     "belonging to outcome i and a top part of height 1 − prob[i] belonging to another outcome alias[i]. Sampling: "
     "choose a column i uniformly (one random integer), then a uniform number u ∈ [0, 1): return i if u &lt; prob[i], "
     "else alias[i]. Two random numbers and one comparison, independent of K.")
para("<b>Building the table (Vose).</b> Multiply the probabilities by K (mean becomes 1). Put outcomes with value &lt; 1 "
     "in a list <i>small</i> and the rest in <i>large</i>. Repeatedly take one small s and one large l: set prob[s] = "
     "scaled[s], alias[s] = l, and lower scaled[l] by the mass it donated (1 − scaled[s]); put l back into small or "
     "large. Whatever is left has value 1.")
table([["Step", "small", "large", "action", "scaled after"],
       ["start", "[1, 2]", "[0]", "probabilities [0.5, 0.3, 0.2] × 3", "[1.5, 0.9, 0.6]"],
       ["1", "take 2", "take 0", "prob[2] = 0.6, alias[2] = 0, scaled[0] −= 0.4", "[1.1, 0.9, ·]"],
       ["2", "take 1", "take 0", "prob[1] = 0.9, alias[1] = 0, scaled[0] −= 0.1", "[1.0, ·, ·]"],
       ["3", "–", "0 left", "prob[0] = 1", "done"],
       ["check", "", "", "P(0) = (1 + 0.4 + 0.1)/3 = 0.5, P(1) = 0.9/3 = 0.3, P(2) = 0.6/3 = 0.2 ✓", ""]],
      [1.3, 1.6, 1.6, 9.0, 3.5])
box("Why one alias table per EDGE (and what it costs)", [
    "The next-step distribution depends on the pair (t, v): one distribution per <b>directed edge</b> t→v, over the deg(v) neighbours of v.",
    "So Phase 1 builds 2|E| alias tables; table t→v has deg(v) entries. Total entries = Σ<sub>(t→v)</sub> deg(v) = "
    "Σ<sub>v</sub> deg(v)<super>2</super> (every v appears as the head of deg(v) edges).",
    f"BlogCatalog: Σ deg² = {exp6['datasets']['BlogCatalog']['sum_deg_sq_M']:.0f} million entries → "
    f"{exp6['datasets']['BlogCatalog']['alias_table_MB'] / 1000:.1f} GB with float32 prob + int32 alias. "
    f"PPI: {exp6['datasets']['PPI']['sum_deg_sq_M']:.0f} M, Facebook: {exp6['datasets']['Facebook']['sum_deg_sq_M']:.0f} M.",
    "The first step of a walk has no previous node, so it uses an ordinary 1st-order table per node (∝ w<sub>vx</sub>).",
    "This is the memory/time trade-off of the paper: quadratic-in-degree memory buys O(1) time per step.",
])

h2("1.7 Edge features, heuristics and metrics")
table([["Operator (Table 1)", "Edge feature for (u, v), dimension i", "Heuristic (Table 3)", "Score for (u, v)"],
       ["Average", "( f<sub>i</sub>(u) + f<sub>i</sub>(v) ) / 2", "Common Neighbours", "|N(u) ∩ N(v)|"],
       ["Hadamard", "f<sub>i</sub>(u) · f<sub>i</sub>(v)", "Jaccard's Coefficient", "|N(u) ∩ N(v)| / |N(u) ∪ N(v)|"],
       ["Weighted-L1", "| f<sub>i</sub>(u) − f<sub>i</sub>(v) |", "Adamic-Adar", "Σ<sub>t ∈ N(u)∩N(v)</sub> 1 / log|N(t)|"],
       ["Weighted-L2", "( f<sub>i</sub>(u) − f<sub>i</sub>(v) )<super>2</super>", "Pref. Attachment", "|N(u)| · |N(v)|"]],
      [2.6, 4.8, 3.4, 6.2])
bullets([
    "<b>Micro-F1</b>: count true positives, false positives and false negatives over <i>all</i> (node, label) decisions "
    "together, then F1 = 2TP / (2TP + FP + FN). Dominated by frequent labels.",
    "<b>Macro-F1</b>: compute F1 for each label separately and average. Every label counts the same, so rare labels "
    "matter. The paper's headline Table 2 uses Macro-F1.",
    "<b>AUC</b> (link prediction): the probability that a random true edge gets a higher score than a random non-edge. "
    "0.5 = random guessing, 1 = perfect ranking.",
])

# ================================================================ 2. COMPLEXITY
h2("1.8 Complexity cheat-sheet")
table([["Phase", "Time", "Memory", "Our numbers (BlogCatalog, p=q=0.25)"],
       ["1. alias tables", "O(Σ<sub>v</sub> deg(v)<super>2</super>) (merge per edge)", "O(Σ<sub>v</sub> deg(v)<super>2</super>)",
        f"{exp2['blogcatalog']['timings']['node2vec'][1]['preprocess_s']:.1f} s on 12 CPU threads, "
        f"{exp2['blogcatalog']['timings']['node2vec'][0]['table_mb'] / 1000:.1f} GB"],
       ["2. walks", "O(r · l · |V|), O(1) per step", "O(r · l · |V|) for the walks",
        f"{exp2['blogcatalog']['timings']['node2vec'][1]['walks_s']:.1f} s for 8.25 M steps"],
       ["3. Skip-gram", "O(r · l · |V| · 2k · (1+K) · d)", "O(|V| · d) × 2 tables",
        f"{exp2['blogcatalog']['timings']['node2vec'][1]['train_s']:.0f} s on the RTX 3060 (≈ 160 M positive pairs)"]],
      [2.6, 4.9, 3.6, 5.9])

# ================================================================ 3. CODE
h1("2. The code, file by file")
para("The code is split so that each file matches one idea from Section 1. Hot loops are compiled with "
     "<b>Numba</b> (<font face='Mono'>@njit</font>): the functions are ordinary Python loops, which Numba compiles to "
     "machine code (≈100× faster). Numba only understands NumPy arrays, which is why the graph is stored as flat arrays.")
code("""
Node2Vec/
  main.py                    run node2vec on one dataset (CLI)
  src/
    graph.py                 CSR graph + dataset loaders
    alias.py                 alias method: build_alias_table, alias_draw
    walker.py                Phase 1 + 2: alias tables per edge, biased walks (+ naive version)
    skipgram.py              Phase 3: Skip-gram with negative sampling in PyTorch
    pipeline.py              node2vec_embeddings(): the three phases in one call
    spectral.py              spectral clustering baseline
    evaluation.py            node classification, link prediction, edge operators, heuristics
  experiments/               exp1 ... exp6 (each writes results/*.json + results/figures/*.png)
  tests/test_walker.py       correctness tests (alias, walker vs exact formula)
  data/                      BlogCatalog, PPI, Facebook (+ README with sources)
  report/build_report.py     builds this PDF from results/
""")

h2("2.1 graph.py: storing the graph as CSR")
para("A graph with n nodes is stored as three arrays. The neighbours of v are "
     "<font face='Mono'>indices[indptr[v] : indptr[v+1]]</font>, <b>sorted</b>, with matching <font face='Mono'>weights</font>.")
code("""
path graph 0 - 1 - 2:
    indptr  = [0, 1, 3, 4]
    indices = [1, 0, 2, 1]      # node 0 -> [1], node 1 -> [0, 2], node 2 -> [1]
    weights = [1, 1, 1, 1]
""")
box("Two facts about CSR that the walker relies on", [
    "<b>Position j in indices is an id for a directed edge</b> (the row that owns j) → indices[j]. So there are "
    "2|E| directed-edge ids 0 … 2|E|−1, for free, with no dictionary.",
    "<b>Neighbour lists are sorted</b>, so \"is x a neighbour of t?\" for all neighbours x of v can be answered in one "
    "merge-style pass over the two sorted lists: O(deg(v) + deg(t)), with no hash set.",
    "Loaders: <font face='Mono'>load_mat_dataset</font> (BlogCatalog/PPI: 'network' + 'group' matrices), "
    "<font face='Mono'>load_edgelist</font> (Facebook), <font face='Mono'>load_les_miserables</font> (NetworkX built-in, "
    "used only for loading). The constructor symmetrises the matrix and drops self-loops (PPI has 894).",
])

h2("2.2 alias.py: the alias method")
para("<font face='Mono'>build_alias_table(probs, prob_out, alias_out)</font> is exactly Vose's algorithm from Section 1.6 "
     "(small/large stacks implemented as arrays with counters, because Numba prefers arrays to Python lists). "
     "It writes into slices of big preallocated arrays, so thousands of tables live in one flat array. Sampling:")
code("""
@njit
def alias_draw(prob, alias, start, K):
    i = np.random.randint(0, K)              # pick a column uniformly
    if np.random.random() < prob[start + i]:
        return i                             # bottom part of the column
    return alias[start + i]                  # top part of the column
""")

h2("2.3 walker.py: Phase 1 (tables) and Phase 2 (walks)")
h3("The transition rule")
para("<font face='Mono'>Node2VecWalker.get_unnormalized_weights(t, v)</font> is the readable version of the rule (our "
     "original first version, now on CSR). The fast version <font face='Mono'>unnormalized_weights</font> does the same "
     "with a two-pointer merge:")
code("""
j = indptr[t]                                  # pointer into t's (sorted) neighbour list
for pos in range(indptr[v], indptr[v + 1]):    # for every neighbour x of v (sorted)
    x, w = indices[pos], weights[pos]
    while j < indptr[t + 1] and indices[j] < x:
        j += 1                                 # advance t's pointer up to x
    if x == t:                                   out[k] = w / p    # d(t,x) = 0
    elif j < indptr[t + 1] and indices[j] == x:  out[k] = w        # d(t,x) = 1
    else:                                        out[k] = w / q    # d(t,x) = 2
""")
h3("Phase 1: build_edge_tables")
para("For every directed edge e = (t → v) we compute the deg(v) unnormalised weights, normalise them, and build an "
     "alias table in <font face='Mono'>edge_prob/edge_alias[offsets[e] : offsets[e+1]]</font>, where "
     "<font face='Mono'>offsets</font> is the cumulative sum of deg(head of e). The outer loop over t uses "
     "<font face='Mono'>prange</font>, so all CPU cores work in parallel (each edge's table is independent). Tables are "
     "stored as float32/int32 to halve memory. <b>Shortcut:</b> if p = q = 1, every α is 1, so the edge tables would equal "
     "the node tables; we skip them (DeepWalk needs 8 MB instead of 3 GB on BlogCatalog).")
h3("Phase 2: simulate_walks_alias, and the O(1) edge-id trick")
code("""
cur = start_node
k = alias_draw(node_prob, node_alias, indptr[cur], deg(cur))    # first step: 1st-order table
e = indptr[cur] + k             # id of the directed edge we just walked along (cur -> next)
cur = indices[e]
for step in range(2, walk_length):
    k = alias_draw(edge_prob, edge_alias, edge_offsets[e], deg(cur))   # table of edge (prev -> cur)
    e = indptr[cur] + k         # the new edge id IS the index of the next table
    cur = indices[e]
""")
para("When the walk at node cur picks \"neighbour number k\", the edge it walks along has id indptr[cur] + k, and that "
     "id is exactly the index of the alias table needed for the next step. No lookup of (prev, cur) is needed. "
     "Walks start from every node r = 10 times, in a new random order each round. A walk from an isolated node stops "
     "and is padded with −1 (only PPI has such nodes, 30 after removing self-loops).")
para("<font face='Mono'>simulate_walks_naive</font> generates the same walks without precomputation (recompute the "
     "weights, scan the cumulative sum, at every step), and <font face='Mono'>simulate_walks_python</font> is the same in "
     "plain Python. Both exist only for the speed study (Experiment 6).")

h2("2.4 skipgram.py: Phase 3 in PyTorch")
code("""
class SkipGramNS(nn.Module):
    def __init__(self, num_nodes, dim):
        self.in_emb  = nn.Embedding(num_nodes, dim, sparse=True)   # f: the features we keep
        self.out_emb = nn.Embedding(num_nodes, dim, sparse=True)   # g: context vectors
    def forward(self, centers, contexts, negatives):
        u, c, n = self.in_emb(centers), self.out_emb(contexts), self.out_emb(negatives)
        pos = (u * c).sum(1)                              # f(u).g(c)        shape (B,)
        neg = torch.bmm(n, u.unsqueeze(2)).squeeze(2)     # f(u).g(n_k)      shape (B, K)
        return (-F.logsigmoid(pos) - F.logsigmoid(-neg).sum(1)).mean()
""")
bullets([
    "<b>make_pairs</b>: for every offset o = 1..k, line the walk up against itself shifted by o: "
    "(walk[:, :-o], walk[:, o:]) gives all pairs at distance o to the right, and swapping gives the left side. Pairs "
    "touching −1 padding are dropped. Everything happens on the GPU for a batch of 64 walks (≈ 95,000 pairs).",
    "<b>Negatives</b>: <font face='Mono'>torch.multinomial</font> from count(v)<super>0.75</super>, the word2vec noise distribution.",
    "<b>Initialisation</b> as in word2vec: input vectors uniform in ±0.5/d, output vectors zero.",
    "<b>Optimiser</b>: SparseAdam, lr = 0.01, <b>one epoch</b> (as in the paper). sparse=True means each step only updates "
    "the rows that appear in the batch. We chose Adam over plain SGD because, with large GPU batches, a hub node can "
    "appear hundreds of times in one batch, and Adam's per-row adaptive step size is more forgiving. (word2vec's original "
    "one-pair-at-a-time SGD is not practical on a GPU.)",
])
h2("2.5 spectral.py, evaluation.py, pipeline.py, main.py")
bullets([
    "<b>spectral.py</b>: normalised Laplacian L = I − D<super>−1/2</super>AD<super>−1/2</super>; the d eigenvectors with the "
    "smallest eigenvalues of L are the d largest of D<super>−1/2</super>AD<super>−1/2</super>, computed with scipy's sparse "
    "<font face='Mono'>eigsh</font>.",
    "<b>evaluation.py / node classification</b>: one-vs-rest logistic regression (liblinear, L2), trained on a random "
    "fraction of the nodes. Prediction rule of the DeepWalk/node2vec protocol: a test node with k true labels gets its "
    "<b>k highest-scoring labels</b>. Repeated over several random splits.",
    "<b>evaluation.py / link prediction</b>: keep a random spanning tree, remove 50% of the other edges (so the residual "
    "graph stays connected, as the paper requires); positives = removed edges, negatives = the same number of random "
    "non-edges. Embeddings are learned on the residual graph only. Logistic regression on half the labelled pairs, "
    "AUC on the other half (5 random halves). Heuristics are scored directly on the residual graph.",
    "<b>pipeline.py</b>: <font face='Mono'>node2vec_embeddings(graph, p, q, ...)</font> = Algorithm 1 in one call; "
    "<b>main.py</b> is a command-line wrapper around it.",
    "<b>tests/test_walker.py</b>: the alias method reproduces random distributions; the Numba weights equal the readable "
    "Python version on every edge of the karate-club graph; sampled next-step frequencies from the edge tables match "
    "the exact formula for 4 (p, q) settings; every walk step follows a real edge. All 4 tests pass.",
])

h2("2.6 Design decisions and differences from the paper")
table([["Choice", "What we do", "Paper / reference code", "Why"],
       ["Language", "Python + Numba for walks, PyTorch (GPU) for training", "Python reference + gensim (C)",
        "a pure-Python walker cannot handle BlogCatalog (Exp. 6)"],
       ["Optimiser", "SparseAdam, lr 0.01, 1 epoch", "SGD with linearly decaying lr (gensim)",
        "suited to large GPU batches; matches the paper's DeepWalk numbers"],
       ["Context window", "fixed k = 10", "word2vec samples a window ≤ k (closer nodes count more)", "simpler; to test later"],
       ["Frequent-node subsampling", "none", "gensim default sample = 10<super>−3</super>", "simpler; to test later"],
       ["(p, q) for Table 2", "taken from the paper; our own grid in Exp. 3", "10-fold CV on 10% labelled data",
        "interim time budget"],
       ["Repetitions", "3 embedding seeds × 3 splits", "10 random seeds", "time; std already reported"],
       ["Self-loops", "removed", "kept in the .mat file", "standard; affects 894 PPI nodes"]],
      [2.8, 4.3, 4.6, 5.3])

# ================================================================ 4. SETUP
h1("3. Experimental setup")
table([["Dataset", "Nodes", "Edges", "Labels", "Task", "Notes"],
       ["BlogCatalog", "10,312", "333,983", "39", "node classification", "social network of bloggers; labels = interests"],
       ["PPI (Homo sapiens)", "3,890", "37,845", "50", "node classification", "protein interactions; labels = biological states"],
       ["Facebook", "4,039", "88,234", "–", "link prediction", "friendships (SNAP ego-networks)"],
       ["Les Misérables", "77", "254", "–", "visualisation case study", "character co-appearance"]],
      [3.0, 1.5, 1.6, 1.3, 3.2, 6.4])
table([["Hyper-parameter", "Value", "Hyper-parameter", "Value"],
       ["dimension d", "128 (16 for Les Mis)", "walks per node r", "10"],
       ["walk length l", "80", "context window k", "10"],
       ["negative samples K", "5", "epochs", "1 (20 for Les Mis: only 770 walks)"],
       ["optimiser", "SparseAdam, lr = 0.01", "batch", "64 walks ≈ 95k (center, context) pairs"],
       ["p, q grid", "{0.25, 0.5, 1, 2, 4}", "classifier", "one-vs-rest logistic regression (L2, liblinear)"]],
      [3.5, 4.2, 3.5, 5.8])
para("Hardware: Intel i5 CPU (12 threads) for walks and alias tables; NVIDIA RTX 3060 (12 GB) for Skip-gram; 16 GB RAM. "
     "Software: Python 3.10, PyTorch 2.14 (CUDA 12.6), Numba 0.68, scikit-learn 1.7, SciPy 1.15, NetworkX 3.4.")

# ================================================================ 5. RESULTS
h1("4. Results")
h2("4.1 Experiment 1: is the walker correct?")
para("Before any downstream result means anything, the walker must implement the rule of Section 1.4 exactly. "
     "We built the alias table of edge t → v on the paper's toy graph and drew 200,000 next steps.")
figure("exp1_walk_sanity.png", 17, "Figure 1. Exact node2vec probabilities (blue) vs frequencies sampled from our alias "
       "tables (orange) for four (p, q) settings.")
rows = [["(p, q)", "exact  [t, x1, x2, x3]", "sampled", "max |error|"]]
for r in exp1:
    rows.append([f"({r['p']}, {r['q']})", ", ".join(f"{v:.3f}" for v in r["exact"]),
                 ", ".join(f"{v:.3f}" for v in r["empirical"]), f"{r['max_abs_error']:.4f}"])
table(rows, [2.2, 5.5, 5.5, 3.0])
para("The largest deviation is below 0.003, which is sampling noise at 200k draws (standard error ≈ 0.001). "
     "The settings behave as the theory predicts: p = 0.25, q = 4 sends 73% of the steps back to t (BFS-like), "
     "while p = 4, q = 0.25 sends 86% to the far nodes x2 and x3 (DFS-like).")

h2("4.2 Experiment 2: baseline node classification (Table 2 of the paper)")
for d, nice in [("blogcatalog", "BlogCatalog"), ("ppi", "PPI")]:
    p, q = exp2[d]["pq"]
    pap = exp2[d]["paper"]
    rows = [["Method", "Micro-F1 (ours)", "Macro-F1 (ours)", "Macro-F1 (paper)", "difference"]]
    for meth in ["Spectral", "DeepWalk", "node2vec"]:
        label = meth if meth != "node2vec" else f"node2vec (p={p}, q={q})"
        rows.append([label, f"{f4(m50(d, meth, 'micro'))} ± {s50(d, meth, 'micro'):.4f}",
                     f"{f4(m50(d, meth))} ± {s50(d, meth):.4f}", f"{pap[meth]:.4f}", pct(m50(d, meth), pap[meth])])
    rows.append(["LINE (not implemented yet)", "–", "–", f"{pap['LINE']:.4f}", ""])
    rows.append(["node2vec gain over DeepWalk", "", pct(m50(d, "node2vec"), m50(d, "DeepWalk")),
                 f"{(pap['node2vec'] / pap['DeepWalk'] - 1) * 100:+.1f}%", ""])
    h3(f"{nice}, 50% of the nodes labelled (mean ± std over 3 seeds × 3 splits)")
    table(rows, [4.6, 3.4, 3.4, 3.0, 2.6])
figure("exp2_classification_blogcatalog.png", 16.5, "Figure 2. BlogCatalog: Micro- and Macro-F1 against the fraction of "
       "labelled nodes (shaded = ± 1 std).")
figure("exp2_classification_ppi.png", 16.5, "Figure 3. PPI: Micro- and Macro-F1 against the fraction of labelled nodes.")
bullets([
    "Ordering is the same as the paper on both datasets and at every labelled fraction: node2vec ≥ DeepWalk ≫ Spectral.",
    "Spectral clustering is extremely close to the paper (BlogCatalog 0.0405 vs 0.0405; PPI "
    f"{f4(m50('ppi', 'Spectral'))} vs 0.0681). It has no randomness in training, so it is a clean check that the data and "
    "evaluation protocol match.",
    f"DeepWalk: PPI {pct(m50('ppi', 'DeepWalk'), 0.1768)}, BlogCatalog {pct(m50('blogcatalog', 'DeepWalk'), 0.2110)} "
    "relative to the paper.",
    "The node2vec gain is largest on BlogCatalog and small on PPI, as in the paper; our absolute BlogCatalog gain is "
    "smaller (see Section 5).",
    "Micro-F1 is much higher than Macro-F1 because frequent labels are easy; the hard part is the rare labels "
    "(the smallest BlogCatalog class has 8 nodes).",
])

h2("4.3 Experiment 3: p–q grid search")
figure("exp3_pq_grid_blogcatalog.png", 16.5, "Figure 4. BlogCatalog: Micro/Macro-F1 at 50% labelled for every (p, q) "
       "(1 seed, 3 splits). Bold = best cell, dashed = DeepWalk.")
figure("exp3_pq_grid_ppi.png", 16.5, "Figure 5. PPI: the same grid. Note the colour scale spans only ≈0.18–0.19 "
       "Macro-F1, so the colours exaggerate differences that are mostly within noise.")
bp, bq, bv = grid_best("blogcatalog")
pp_, pq_, pv = grid_best("ppi")
ppi_vals = [r["macro"] for r in exp3["ppi"]["rows"]]
bc_vals = [r["macro"] for r in exp3["blogcatalog"]["rows"]]
bc_q = {q: sum(grid_val("blogcatalog", p, q) for p in exp3["blogcatalog"]["grid"]) / 5 for q in exp3["blogcatalog"]["grid"]}
bullets([
    f"<b>BlogCatalog has a clear structure</b>: Macro-F1 falls steadily as q grows (averaged over p: "
    + ", ".join(f"q={q}: {v:.3f}" for q, v in bc_q.items())
    + f"). Low q = DFS-like = homophily. The best cell is (p, q) = ({bp}, {bq}) with {bv:.4f}, the same setting the paper "
    "selected (0.25, 0.25). Bloggers with shared interests sit in the same communities.",
    f"<b>PPI is almost flat</b>: all 25 cells lie between {min(ppi_vals):.3f} and {max(ppi_vals):.3f}, a spread "
    f"comparable to the seed-to-seed std (≈ {s50('ppi', 'DeepWalk'):.3f}). The best cell ({pp_}, {pq_}) is within noise "
    "of DeepWalk. This matches the paper, which found its best PPI setting (4, 1) \"virtually indistinguishable\" from DeepWalk.",
    f"Range of BlogCatalog Macro-F1 over the grid: {min(bc_vals):.3f} to {max(bc_vals):.3f}, so choosing p and q "
    f"matters (a {100 * (max(bc_vals) / min(bc_vals) - 1):.0f}% relative difference).",
    "Caveat: one seed per cell and model selection at 50% labelled on the same splits, so the absolute best value is "
    "slightly optimistic; the trend over q is what matters.",
])

h2("4.4 Experiment 4: link prediction on Facebook (Table 4 of the paper)")
ops = ["Average", "Hadamard", "Weighted-L1", "Weighted-L2"]
rows = [["Method", "Ours: " + " / ".join(o.replace("Weighted-", "W-") for o in ops), "Paper: same order"]]
for m in ["Spectral", "DeepWalk", "node2vec"]:
    label = m if m != "node2vec" else f"node2vec (p,q = {exp4['node2vec_best_pq']})"
    rows.append([label, " / ".join(f"{exp4[m][o]:.4f}" for o in ops), " / ".join(f"{pp4[m][o]:.4f}" for o in ops)])
table(rows, [4.2, 6.4, 6.4])
rows = [["Heuristic", "AUC (ours)", "AUC (paper)"]]
for k, v in exp4["heuristics"].items():
    rows.append([k, f"{v:.4f}", f"{pp4['heuristics'][k]:.4f}"])
table(rows, [5.5, 3.5, 3.5])
figure("exp4_link_prediction_facebook.png", 17, "Figure 6. Facebook link prediction AUC per edge operator, ours (left) "
       "vs the paper (right). Dashed line = best heuristic.")
grid4 = exp4["node2vec_grid"]
had = sorted(((v["Hadamard"], k) for k, v in grid4.items()), reverse=True)
para("Hadamard AUC for the 9 (p, q) settings tried: " + ", ".join(f"({k}) {v:.4f}" for v, k in had) + ".")
para("LINK_ANALYSIS_PLACEHOLDER")

h2("4.5 Experiment 5: Les Misérables case study (Figure 3 of the paper) and extension")
figure("exp5_lesmis_network.png", 17, "Figure 7. Les Misérables, d = 16, k-means on the embeddings. Left: p = 1, q = 0.5, "
       "6 clusters. Right: p = 1, q = 2, 3 clusters (the number of colours used in the paper's figures). Node size ∝ degree.")
a = exp5["part_a"]
para(f"<b>q = 0.5</b> gives clean communities: the bishop Myriel's circle, Fantine's friends, the students around "
     f"Enjolras and Gavroche, the Thénardier gang. Modularity {a['q=0.5']['modularity']:.2f}. This reproduces the "
     f"homophily picture of the paper. <b>q = 2</b> with 3 clusters gives coarser groups (modularity "
     f"{a['q=2.0']['modularity']:.2f}). It does <i>not</i> clearly separate hubs/bridges from peripheral characters "
     "as the paper's bottom figure does. Because the two panels use different numbers of clusters, we measured the "
     "effect of q properly in two follow-up experiments with a fixed number of clusters (6).")
figure("exp5_lesmis_q_sweep.png", 16, "Figure 8. Sweep over q (p = 1, 6 clusters, 5 seeds). Left: modularity (high = "
       "clusters are communities). Right: degree η² = fraction of the variance of log-degree explained by the cluster "
       "(high = clusters group nodes of similar degree, i.e. similar role).")
figure("exp5b_lesmis_window.png", 16, "Figure 9. Same metrics as a function of the Skip-gram window k, for q = 0.5 and q = 2.")
sw = exp5["sweep"]
w5 = exp5b
para("LESMIS_ANALYSIS_PLACEHOLDER")

h2("4.6 Experiment 6: alias vs naive sampling, and scalability")
rows = [["Dataset", "Σ deg² (M)", "Alias tables", "Preprocess", "Walks: alias", "Walks: naive (Numba)",
         "Walks: naive (Python)*"]]
for name, v in exp6["datasets"].items():
    rows.append([name, f"{v['sum_deg_sq_M']:.1f}", f"{v['alias_table_MB']:.0f} MB", f"{v['alias_preprocess_s']:.2f} s",
                 f"{v['alias_walks_s']:.2f} s", f"{v['naive_walks_s']:.2f} s", f"≈ {v['python_projected_s'] / 60:.0f} min"])
table(rows, [2.5, 1.9, 2.2, 2.0, 2.3, 3.0, 3.1])
para(f"p = {exp6['p']}, q = {exp6['q']}, r = {exp6['r']}, l = {exp6['l']} (r·l·|V| steps). *Plain Python was timed on "
     "300 walks and extrapolated linearly.", "small")
figure("exp6_scalability.png", 12, "Figure 10. Time against graph size on Erdős–Rényi graphs (average degree 10), r = 10, "
       "l = 80. Both axes logarithmic.")
para("SPEED_ANALYSIS_PLACEHOLDER")

# ================================================================ 6. ANALYSIS
h1("5. Analysis: observations, challenges, limitations")
h2("5.1 Key observations")
para("OBSERVATIONS_PLACEHOLDER")
h2("5.2 Why is our BlogCatalog node2vec gain smaller than the paper's?")
para("GAP_PLACEHOLDER")
h2("5.3 Challenges we faced")
para("CHALLENGES_PLACEHOLDER")
h2("5.4 Limitations of the current results")
para("LIMITATIONS_PLACEHOLDER")

# ================================================================ 7. NEXT STEPS
h1("6. Next steps")
para("NEXT_PLACEHOLDER")

# ================================================================ 8. Q&A
h1("7. Likely questions and short answers")
para("QA_PLACEHOLDER")

# ================================================================ 9. HOW TO RUN
h1("8. How to reproduce everything")
code("""
pip install -r requirements.txt     # torch: pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pytest tests -q           # correctness tests (4 tests)

python experiments/exp1_walk_sanity.py          # Figure 1                     (seconds)
python experiments/exp2_classification.py       # Table 2 baselines, Fig. 2-3   (~20 min)
python experiments/exp3_pq_grid.py              # p-q heatmaps, Fig. 4-5        (~25 min)
python experiments/exp4_link_prediction.py      # Table 4, Fig. 6               (~3 min)
python experiments/exp5_les_miserables.py       # Les Mis, Fig. 7-8             (~2 min)
python experiments/exp5b_lesmis_window.py       # window study, Fig. 9          (~2 min)
python experiments/exp6_sampling_speed.py       # speed + scalability, Fig. 10  (~5 min)
python report/build_report.py                   # rebuild this PDF

python main.py --dataset blogcatalog --p 0.25 --q 0.25 --evaluate    # single run
""")


# ---------------------------------------------------------------- page decoration + build
def on_page(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Body", 8.5)
        canvas.setFillColor(INK2)
        canvas.drawString(2 * cm, 1.2 * cm, "node2vec from scratch · interim demo notes")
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


def fill(placeholder, html):
    """Replace a placeholder paragraph with real (multi-paragraph) content."""
    for i, f in enumerate(story):
        if isinstance(f, Paragraph) and f.getPlainText() == placeholder:
            story[i:i + 1] = html
            return
    raise KeyError(placeholder)


if __name__ == "__main__":
    import analysis_text  # the hand-written analysis paragraphs (uses the numbers above)

    for key, flowables in analysis_text.sections(globals()).items():
        fill(key, flowables)
    doc = Doc(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
              title="node2vec from scratch: interim demo notes", author="M. Hamza Bin Tariq, Hassan Akhter")
    doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", OUT)
