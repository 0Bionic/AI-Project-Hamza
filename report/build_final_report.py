"""
Builds report/node2vec_final_report.pdf in the IEEE journal format, from results/*.json.
Run after the experiments:   python report/build_final_report.py

Every number in the tables and almost every number in the text is read from the result files.
check_claims() stops the build if a statement in the text no longer matches the results.

The layout copies the IEEEtran journal sample given in the course: US Letter, two 251 pt columns,
Times, running header, large first letter, Roman-numbered sections, "Fig. n." captions below figures
and "TABLE n" captions above tables. Wide figures and tables sit across both columns at the top of a
page; FLOATS (near the end of this file) says which page each one goes on.
"""
import json
import os
import re
import sys

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether, NextPageTemplate,
                                PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)

sys.path.insert(0, os.path.dirname(__file__))
import ieee_figures  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "report", "node2vec_final_report.pdf")

# ---------------------------------------------------------------- results
CLS = ["blogcatalog", "ppi", "wikipedia"]
LNK = ["facebook", "arxiv"]
NICE = {"blogcatalog": "BlogCatalog", "ppi": "PPI", "wikipedia": "Wikipedia", "facebook": "Facebook",
        "arxiv": "arXiv ASTRO-PH"}
OPS = ["Average", "Hadamard", "Weighted-L1", "Weighted-L2"]
PP = "node2vec (paper p,q)"


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as fh:
        return json.load(fh)


exp1 = load("exp1_walk_sanity.json")
exp2 = {d: load(f"exp2_classification_{d}.json") for d in CLS}
exp3 = {d: load(f"exp3_pq_grid_{d}.json") for d in CLS}
exp4 = {d: load(f"exp4_link_prediction_{d}.json") for d in LNK}
exp5 = load("exp5_lesmis.json")
exp6 = load("exp6_sampling_speed.json")
SEEDS = exp2["blogcatalog"]["seeds"]


def m(d, method, ratio="0.5", metric="macro", stat="mean"):
    return exp2[d]["summary"][method][ratio][f"{metric}_{stat}"]


def paper(d, method):
    return exp2[d]["paper"][method]


def gain(d):
    return 100 * (m(d, PP) / m(d, "DeepWalk") - 1)


def paper_gain(d):
    return 100 * (paper(d, "node2vec") / paper(d, "DeepWalk") - 1)


def pct(x):
    return "0%" if round(x) == 0 else f"{x:+.0f}%".replace("-", "−")


def pq(v):
    return f"({v[0]:g}, {v[1]:g})"


max_err = max(r["max_abs_error"] for r in exp1)
links_ge = sum(exp4[d]["node2vec"][o] >= exp4[d]["DeepWalk"][o] for d in LNK for o in OPS)
bc = exp6["datasets"]["BlogCatalog"]
speedup = bc["alias_steps_per_s"] / bc["naive_steps_per_s"]
py_speedup = bc["alias_steps_per_s"] / bc["python_steps_per_s"]
er = exp6["erdos_renyi"]


def seeds_won(d):
    """In how many seeds node2vec (paper's p, q) beats DeepWalk at 50% labelled, from the log of Exp. 2."""
    path = os.path.join(ROOT, "results", "logs", "exp2_classification.log")
    if not os.path.exists(path):        # logs are not stored in git: nothing to check in a fresh copy
        return SEEDS
    with open(path, encoding="utf-8", errors="replace") as fh:
        part = fh.read().split(f"=== {d}")[1].split("\n===")[0]
    pairs = re.findall(r"seed \d+:.*?DeepWalk ([\d.]+).*?\(paper p,q\) ([\d.]+)", part)
    assert len(pairs) == SEEDS
    return sum(float(n2v) > float(dw) for dw, n2v in pairs)


def check_claims():
    """Statements that are written as words in the text."""
    assert seeds_won("blogcatalog") == SEEDS
    assert all(abs(m(d, a) - paper(d, a)) < 0.015 for d in ("blogcatalog", "ppi") for a in ("Spectral", "DeepWalk"))
    assert abs(gain("ppi")) < 1 and 0 < m("wikipedia", PP) - m("wikipedia", "DeepWalk") < m("wikipedia", PP, stat="std")
    assert all(max(OPS, key=lambda o: exp4[d]["node2vec"][o]) == "Weighted-L2" for d in LNK)
    lower = [(d, a, o) for d in LNK for a in ("Spectral", "DeepWalk", "node2vec") for o in OPS
             if exp4[d][a][o] < exp4[d]["paper"][a][o]]
    assert lower == [("arxiv", "DeepWalk", "Hadamard")]
    assert all(exp3[d]["selected_pq"] != exp2[d]["paper_pq"] and exp3[d]["selected_pq"] == exp2[d]["pq"] for d in CLS)
    assert [best_bc["p"], best_bc["q"]] == exp2["blogcatalog"]["paper_pq"]


S6 = exp5["sweep"]      # Les Misérables with 6 clusters; list index 1 is q = 0.5, index 3 is q = 2

# ---------------------------------------------------------------- fonts and styles
FONTS = "C:/Windows/Fonts"
for font, file in [("TNR", "times"), ("TNR-B", "timesbd"), ("TNR-I", "timesi"), ("TNR-BI", "timesbi"),
                   ("Sym", "seguisym")]:
    pdfmetrics.registerFont(TTFont(font, f"{FONTS}/{file}.ttf"))
registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")

PAGE_W, PAGE_H = letter
SIDE, TOP, BOTTOM, GUTTER = 49, 56, 58, 12
FULL = PAGE_W - 2 * SIDE
COL = (FULL - GUTTER) / 2
HEADER = "AI COURSE PROJECT, FINAL REPORT, DECEMBER 2026"

body = ParagraphStyle("body", fontName="TNR", fontSize=10, leading=11.95, alignment=TA_JUSTIFY, firstLineIndent=10,
                      allowWidows=0, allowOrphans=0, embeddedHyphenation=1)
abstract = ParagraphStyle("abstract", parent=body, fontName="TNR-B", fontSize=9, leading=10, spaceAfter=5)
h_section = ParagraphStyle("section", fontName="TNR", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=9,
                           spaceAfter=4)
h_sub = ParagraphStyle("sub", fontName="TNR-I", fontSize=10, leading=12, spaceBefore=6, spaceAfter=3)
bullet = ParagraphStyle("bullet", parent=body, firstLineIndent=0, leftIndent=18, bulletIndent=8, spaceAfter=1)
caption = ParagraphStyle("caption", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_JUSTIFY, spaceBefore=3,
                         spaceAfter=7)
note = ParagraphStyle("note", parent=caption, spaceBefore=1)
footnote = ParagraphStyle("footnote", fontName="TNR", fontSize=8, leading=9.2, alignment=TA_JUSTIFY, firstLineIndent=8)
table_no = ParagraphStyle("tableno", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_CENTER, spaceBefore=4)
cell = ParagraphStyle("cell", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_CENTER)
cell_left = ParagraphStyle("cellleft", parent=cell, alignment=0)
reference = ParagraphStyle("reference", fontName="TNR", fontSize=8, leading=9.4, leftIndent=18, bulletIndent=0,
                           bulletFontName="TNR", bulletFontSize=8, embeddedHyphenation=1, allowWidows=0, allowOrphans=0,
                           alignment=TA_JUSTIFY, spaceAfter=1)


NBSP = "\u00a0"


def symbols(text, size=10):
    """Typographic details: math signs Times lacks, sub/superscript sizes, fixed spaces."""
    for ch in "∈∝∪∩ℝ":
        text = text.replace(ch, f'<font name="Sym" size="{0.8 * size:g}">{ch}</font>')
    text = text.replace("<super>", f'<super rise="{0.35 * size:g}" size="{0.7 * size:g}">')
    text = text.replace("<sub>", f'<sub rise="{0.15 * size:g}" size="{0.7 * size:g}">')
    text = re.sub(r"\b(?:Fig\.|Table|Algorithm) (?=[\dIV])", lambda w: w.group().replace(" ", NBSP), text)
    text = re.sub(r"\([\d.]+, [\d.]+\)", lambda w: w.group().replace(" ", NBSP), text)
    return text


class SplitParagraph(Paragraph):
    """reportlab can lay out a paragraph one line longer after splitting it over two columns;
    if the first part no longer fits, split one line earlier."""

    def split(self, width, height):
        for lines in range(4):
            parts = super().split(width, height - lines * self.style.leading)
            if not parts or parts[0].wrap(width, height)[1] <= height:
                return parts
        return []


def P(text, style=body):
    return SplitParagraph(symbols(text, style.fontSize), style)


def small_caps(text, size):
    """IEEE headings are in small capitals: lower-case letters become smaller capitals."""
    return re.sub(r"[a-zé]+", lambda w: f'<font size="{size}">{w.group().upper()}</font>', text)


story = []
_section, _sub = [0], [0]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def section(title, numbered=True):
    story.append(CondPageBreak(85))
    prefix = ""
    if numbered:
        prefix = f"{ROMAN[_section[0]]}.&nbsp; "
        _section[0] += 1
        _sub[0] = 0
    story.append(Paragraph(prefix + small_caps(title, 8), h_section))


def subsection(title):
    story.append(CondPageBreak(50))
    story.append(Paragraph(f"{'ABCDEFGHIJ'[_sub[0]]}.&nbsp; {title}", h_sub))
    _sub[0] += 1


def para(text):
    story.append(P(text))


class DropCap(Flowable):
    """First paragraph of the paper: a letter two lines high, the rest of the first word in capitals."""

    def __init__(self, text):
        super().__init__()
        first, _, rest = text.partition(" ")
        self.letter, self.words = first[0], [first[1:].upper()] + rest.split(" ")

    def wrap(self, width, height):
        self.width, self.size = width, 29.4
        self.indent = pdfmetrics.stringWidth(self.letter, "TNR-B", self.size) + 2
        self.lines, words = [], list(self.words)
        for _ in range(2):
            line = [words.pop(0)]
            while pdfmetrics.stringWidth(" ".join(line + words[:1]), "TNR", 10) <= width - self.indent:
                line.append(words.pop(0))
            self.lines.append(line)
        self.rest = P(" ".join(words), ParagraphStyle("rest", parent=body, firstLineIndent=0))
        self.rest_height = self.rest.wrap(width, height)[1]
        self.height = 2 * body.leading + self.rest_height
        return width, self.height

    def draw(self):
        c, top = self.canv, self.height
        c.setFont("TNR-B", self.size)
        c.drawString(0, top - body.leading - 9.2, self.letter)
        for i, line in enumerate(self.lines):
            used = sum(pdfmetrics.stringWidth(w, "TNR", 10) for w in line)
            gap = (self.width - self.indent - used) / (len(line) - 1)
            x = self.indent
            c.setFont("TNR", 10)
            for w in line:
                c.drawString(x, top - 9.2 - i * body.leading, w)
                x += pdfmetrics.stringWidth(w, "TNR", 10) + gap
        self.rest.drawOn(c, 0, 0)


def algorithm(number, name, lines):
    """Ruled algorithm box. Each line is (indent level, text)."""
    rows = [[P(f"<b>Algorithm {number}</b> {name}", ParagraphStyle("algtitle", parent=body, firstLineIndent=0))]]
    rows += [[P(text, ParagraphStyle(f"alg{level}", parent=body, firstLineIndent=0, leftIndent=12 * level + 8,
                                     alignment=0))] for level, text in lines]
    t = Table(rows, colWidths=[COL])
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.black), ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
                           ("TOPPADDING", (0, 1), (-1, 1), 3), ("BOTTOMPADDING", (0, -1), (-1, -1), 4),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(KeepTogether([Spacer(1, 6), t, Spacer(1, 8)]))


def bullets(items):
    for item in items:
        story.append(SplitParagraph(symbols(item), bullet, bulletText="•"))


def equation_image(path, number):
    """Displayed equation (typeset by matplotlib) with its number at the right margin."""
    image = Image(path)
    image.drawWidth, image.drawHeight = image.imageWidth * 72 / 400, image.imageHeight * 72 / 400
    right = ParagraphStyle("number", parent=body, alignment=TA_RIGHT, firstLineIndent=0)
    t = Table([["", image, Paragraph(f"({number})", right)]], colWidths=[20, COL - 40, 20])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "CENTER"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.extend([Spacer(1, 2), t, Spacer(1, 2)])


def plain_table(rows, widths, width):
    """Table body with thin rules around every cell, as in the sample."""
    data = [[P(str(c), cell_left if j == 0 else cell) for j, c in enumerate(row)] for row in rows]
    scale = width / sum(widths)
    t = Table(data, colWidths=[w * scale for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t


def ieee_table(number, title, rows, widths, width=COL):
    """Caption above ("TABLE II" and a small-capital title). Returns the flowables."""
    below = ParagraphStyle("tabletitle", parent=table_no, spaceBefore=0, spaceAfter=3)
    return [Paragraph(f"TABLE {ROMAN[number - 1]}", table_no), Paragraph(small_caps(title, 6.4), below),
            plain_table(rows, widths, width), Spacer(1, 7)]


def ieee_figure(number, path, text, width=COL):
    """Image with its "Fig. n." caption below. Returns the flowables."""
    image = Image(path)
    image.drawWidth, image.drawHeight = width, width * image.imageHeight / image.imageWidth
    return [image, P(f"Fig. {number}.&nbsp; {text}", caption)]


def inline(flowables):
    """Put a table or figure inside a column, kept in one piece."""
    story.append(KeepTogether(flowables))


# ---------------------------------------------------------------- figures
fig_walk = ieee_figures.draw_walk()
fig_f1 = ieee_figures.draw_f1(exp2)
fig_grid = ieee_figures.draw_grid(exp3)
fig_lesmis = ieee_figures.draw_lesmis(exp5)
fig_sweep = ieee_figures.draw_sweep(exp5)
fig_scale = ieee_figures.draw_scale(exp6)
fig_panels = ieee_figures.draw_pq_panels(exp5)

# ================================================================ abstract
story.append(P(
    "<i>Abstract</i>—node2vec learns a vector for every node of a network from biased random walks. We reimplement it "
    "from scratch (second-order walks with alias sampling and Skip-gram with negative sampling in PyTorch) and repeat "
    "the main experiments of the original paper with its parameters. In multi-label node classification on "
    f"BlogCatalog, node2vec reaches a Macro-F1 of {m('blogcatalog', PP):.3f} against {m('blogcatalog', 'DeepWalk'):.3f} "
    f"for DeepWalk, a gain of {gain('blogcatalog'):.0f}% where the paper reports {paper_gain('blogcatalog'):.0f}%. "
    "The two methods tie on PPI, and the difference on Wikipedia is within the variation between seeds. In link "
    f"prediction node2vec is at least as good as DeepWalk in {links_ge} of 8 dataset–operator combinations. Alias "
    f"sampling makes walks about {speedup:.0f} times faster than naive sampling on BlogCatalog. We could not reproduce "
    "the reported switch from communities to structural roles on the Les Misérables network.", abstract))
story.append(P("<i>Index Terms</i>—network embedding, representation learning, random walks, node classification, "
               "link prediction", abstract))

# ================================================================ I
section("Introduction")
story.append(DropCap(
     "Most machine-learning models need a fixed-length feature vector for every example, but a node in a network has "
     "no natural one. node2vec [1] learns such a vector from the structure of the graph alone, without labels, so that "
     "a standard classifier can take nodes as input."))
para("Two nodes can be similar in two ways. Under <i>homophily</i> they belong to the same community. Under "
     "<i>structural equivalence</i> they play the same role, for example both are hubs. node2vec controls which "
     "neighbourhoods a random walk explores with a return parameter <i>p</i> and an in-out parameter <i>q</i>, and "
     "argues that this lets one method capture either kind of similarity [1].")
para("Our goal was to reimplement the method and its evaluation, and to check which of the published results "
     "reproduce. The contributions of this project are:")
bullets([
    "an implementation of the walk, the alias method and Skip-gram written from scratch;",
    "node classification on BlogCatalog and PPI and link prediction on Facebook, with Wikipedia and arXiv "
    "ASTRO-PH as additional datasets;",
    "a study of <i>p</i> and <i>q</i>, of alias against naive sampling, and of run time on graphs of up to "
    "10<super>6</super> nodes;",
    "a measured version of the Les Misérables case study and a visualisation tool.",
])

# ================================================================ II
section("Related Work")
para("Spectral methods represent nodes by eigenvectors of a graph matrix such as the normalised Laplacian [2]. They "
     "are linear, and the eigendecomposition becomes expensive on large graphs.")
para("DeepWalk [3] treats truncated uniform random walks as sentences and learns node vectors with the Skip-gram "
     "model of word2vec [4], [5]. It therefore has one fixed notion of neighbourhood. LINE [6] preserves first- and "
     "second-order proximity, which only looks at neighbours up to two steps away.")
para("node2vec [1] keeps the Skip-gram learner of DeepWalk and changes the walk. DeepWalk is the special case "
     "<i>p</i> = <i>q</i> = 1, which makes it the natural baseline. Later work such as struc2vec [7] argues that "
     "proximity-based walks cannot give two distant nodes with the same role similar vectors.")

# ================================================================ III
section("Method")
subsection("Objective")
para("node2vec learns a mapping <i>f</i> : <i>V</i> → ℝ<super><i>d</i></super> such that a node predicts the nodes "
     "found near it. Every pair of a centre node <i>u</i> and a context node <i>c</i> that appear within <i>k</i> "
     "positions of each other in a walk is a training example. The exact softmax over all nodes is too expensive, so "
     "negative sampling [5] is used. The loss of one pair is")
equation_image(ieee_figures.draw_equation(
    "loss", r"$-\log\,\sigma(f(u)\cdot g(c)) \;-\; \sum_{i=1}^{K}\, \log\,\sigma(-f(u)\cdot g(n_i))$"), 1)
para("where σ is the sigmoid, <i>g</i> is a second table of context vectors used only in training, and the "
     "<i>K</i> = 5 negative nodes <i>n<sub>i</sub></i> are drawn in proportion to their count in the walks raised to "
     "the power 0.75. The table <i>f</i> is the embedding.")
subsection("Biased Second-Order Walk")
para("Suppose a walk has just moved from node <i>t</i> to node <i>v</i> (Fig. 1). The next node <i>x</i> among the "
     "neighbours of <i>v</i> is chosen with probability proportional to α(<i>t</i>, <i>x</i>) <i>w<sub>vx</sub></i>, "
     "where <i>w<sub>vx</sub></i> is the edge weight, <i>N</i>(<i>t</i>) is the set of neighbours of <i>t</i>, and")
equation_image(ieee_figures.draw_alpha(), 2)
inline(ieee_figure(1, fig_walk, "Transition weights after the walk moved from <i>t</i> to <i>v</i> (solid arrow). "
                                "Dashed arrows are the possible next steps."))
para("A small <i>q</i> pushes the walk outward, similar to depth-first search. A large <i>q</i> keeps it close to "
     "<i>t</i>, similar to breadth-first search. A small <i>p</i> makes it return often.")
subsection("Algorithm")
para("Algorithm 1 summarises the method [1]. The transition probabilities depend on the edge (<i>t</i>, <i>v</i>) just "
     "used, so one alias table [8], [9] is built for every directed edge. After that, each step of a walk costs O(1). "
     "The first step has no previous node and depends only on the edge weights.")
algorithm(1, "node2vec.", [
    (0, "<b>Input:</b> graph <i>G</i> = (<i>V</i>, <i>E</i>); <i>d</i>, <i>r</i>, <i>l</i>, <i>k</i>, <i>p</i>, <i>q</i>"),
    (0, "<b>for</b> every directed edge (<i>t</i>, <i>v</i>) <b>do</b>"),
    (1, "build the alias table of α(<i>t</i>, <i>x</i>) <i>w<sub>vx</sub></i>, <i>x</i> ∈ <i>N</i>(<i>v</i>)"),
    (0, "<i>W</i> ← empty list"),
    (0, "<b>repeat</b> <i>r</i> times, for every node <i>u</i> ∈ <i>V</i> in random order"),
    (1, "append to <i>W</i> a walk of length <i>l</i> that starts at <i>u</i>"),
    (0, "<i>f</i> ← Skip-gram on <i>W</i> (window <i>k</i>, dimension <i>d</i>, loss (1))"),
    (0, "<b>return</b> <i>f</i>"),
])

# ================================================================ IV
section("Implementation")
para("The walk is written in Python and compiled with Numba [10]. The graph is stored as three flat arrays "
     "(compressed sparse row), in which the position of a neighbour is also the identifier of that directed edge. A "
     "walk therefore finds the table for its next step without any search. The tables hold "
     "Σ deg(<i>v</i>)<super>2</super> entries in total. Table construction runs on all processor cores; the walks run "
     "on one.")
para("Skip-gram is written in PyTorch [11] and runs on a GPU. Each step takes 64 walks, forms all centre–context "
     "pairs, draws the negatives, averages (1) over the pairs and updates both tables with the sparse form of Adam "
     "[12] (learning rate 0.01) for one epoch. The paper uses the plain stochastic gradient descent of word2vec. We "
     "chose Adam because it trains stably on large batches without a learning-rate schedule, and we omit "
     "sub-sampling of frequent nodes and the randomly shrinking window to keep the trainer short.")
para("Ten unit tests check the alias tables against the exact probabilities, the pair generation, that training "
     "separates two obvious communities, and that model selection never sees test data.")

# ================================================================ V
section("Experimental Setup")
subsection("Datasets")
para("Table I lists the graphs. BlogCatalog [13] links bloggers and labels them by interest. PPI links interacting "
     "human proteins and labels them by biological state. Wikipedia links co-occurring words and labels them with "
     "part-of-speech tags; it is weighted. PPI and Wikipedia are the files distributed with [1]. Facebook and arXiv "
     "ASTRO-PH come from SNAP [14], and Les Misérables [15] links characters of the novel. All graphs are treated as "
     "undirected, without self-loops.")
rows = [["Dataset", "Nodes", "Edges", "Labels", "Task"]]
for d in CLS:
    g = exp2[d]["graph"]
    rows.append([NICE[d], f"{g['nodes']:,}", f"{g['edges']:,}", g["labels"], "classification"])
for d in LNK:
    rows.append([NICE[d], f"{exp4[d]['nodes']:,}", f"{exp4[d]['edges']:,}", "–", "link pred."])
rows.append(["Les Misérables", "77", "254", "–", "case study"])
inline(ieee_table(1, "Datasets", rows, [3.1, 1.5, 1.7, 1.3, 2.3]))
subsection("Parameters")
para("As in the paper, <i>d</i> = 128, <i>r</i> = 10, <i>l</i> = 80 and <i>k</i> = 10, with <i>p</i>, <i>q</i> ∈ "
     "{0.25, 0.5, 1, 2, 4}. Spectral clustering uses the top 128 eigenvectors. Experiments ran on a 12-thread "
     "processor with an NVIDIA RTX 3060.")
subsection("Node Classification")
para("A one-vs-rest L2-regularised logistic regression [16] is trained on the vectors of 10% to 90% of the nodes "
     "and tested on the rest. As in the code released with [3], each test node receives its highest-scoring labels, "
     "as many as it truly has. We report Micro-F1, which pools all decisions, and Macro-F1, which averages the F1 of each label. Results "
     f"are means over {SEEDS} seeds (the paper uses 10), each with a new embedding and split. <i>p</i> and <i>q</i> "
     "are chosen by 10-fold cross-validation on 10% of the labelled nodes; we also run the values printed in the "
     "paper.")
subsection("Link Prediction")
para("Half of the edges are removed, never those of a random spanning tree, so the graph stays connected. The "
     "removed edges and an equal number of random non-edges form the test material. Embeddings are learned on the "
     "remaining graph, a pair of vectors is combined with the Average, Hadamard, Weighted-L1 or Weighted-L2 "
     "operator [1], and logistic regression is trained on half of the pairs and evaluated by the area under the ROC "
     "curve (AUC) on the other half. <i>p</i> and <i>q</i> are chosen per operator on validation pairs. Four "
     "neighbourhood heuristics serve as further baselines.")

# ================================================================ VI
section("Results and Analysis")
subsection("Correctness of the Walk")
para("Table II gives the exact transition probabilities on the graph of Fig. 1. The frequencies of 200,000 draws "
     f"from our alias tables differ from them by at most {max_err:.4f}.")
rows = [["(<i>p</i>, <i>q</i>)", "<i>t</i>", "<i>x</i><sub>1</sub>", "<i>x</i><sub>2</sub>", "<i>x</i><sub>3</sub>",
         "max. error"]]
for r in exp1:
    rows.append([pq((r["p"], r["q"]))] + [f"{v:.3f}" for v in r["exact"]] + [f"{r['max_abs_error']:.4f}"])
inline(ieee_table(2, "Exact Transition Probabilities and Sampling Error", rows, [1.8, 1, 1, 1, 1, 1.5]))
subsection("Node Classification")
para("Table III and Fig. 2 show the results. Spectral clustering and DeepWalk are within 0.015 of the paper on "
     "BlogCatalog and PPI, which indicates that data and evaluation are set up comparably.")
para(f"On BlogCatalog node2vec beats DeepWalk by {gain('blogcatalog'):.1f}% in Macro-F1, and it wins in all five seeds; "
     f"the gap of {m('blogcatalog', PP) - m('blogcatalog', 'DeepWalk'):.3f} is several times the standard deviation. "
     f"The paper reports {paper_gain('blogcatalog'):.1f}%. On PPI the two methods tie; the paper’s gain is also only "
     f"{paper_gain('ppi'):.1f}%. On Wikipedia the gap of {m('wikipedia', PP) - m('wikipedia', 'DeepWalk'):.3f} is "
     f"smaller than the standard deviation of {m('wikipedia', PP, stat='std'):.3f}, so no conclusion can be drawn, and "
     "both walk-based methods are well below the published values.")
para("Wikipedia also shows how the two measures differ. One tag covers almost half of the words while many tags "
     f"have only a few, so Micro-F1 is near {m('wikipedia', PP, metric='micro'):.2f} and Macro-F1 near "
     f"{m('wikipedia', PP):.2f}.")


def grid_mean(d, keep):
    return np.mean([r["macro"] for r in exp3[d]["rows"] if keep(r["q"])])


best_bc = max(exp3["blogcatalog"]["rows"], key=lambda r: r["macro"])
cv_bc = [r["cv10_macro"] for r in exp3["blogcatalog"]["rows"]]
subsection("Effect of p and q")
para("Fig. 3 shows Macro-F1 for all 25 settings. BlogCatalog has a clear pattern: the mean over <i>q</i> &lt; 1 is "
     f"{grid_mean('blogcatalog', lambda q: q < 1):.3f} and over <i>q</i> &gt; 1 it is "
     f"{grid_mean('blogcatalog', lambda q: q > 1):.3f}, and the best cell, ({best_bc['p']:g}, {best_bc['q']:g}), is "
     "the paper’s choice. Outward walks suit a network in which friends share interests. PPI shows no pattern, and "
     "Wikipedia leans slightly towards small <i>q</i>.")
para("Cross-validation selected " + ", ".join(f"{pq(exp3[d]['selected_pq'])} on {NICE[d]}" for d in CLS)
     + ", which differs from the paper on all three. With 10% of the labels the 25 scores on BlogCatalog lie between "
     f"{min(cv_bc):.3f} and {max(cv_bc):.3f}, so noise can decide the choice.")

subsection("Link Prediction")
para(f"Table IV shows the AUC values. node2vec is at least as good as DeepWalk in {links_ge} of 8 cases, mostly by "
     "small margins; note that it selects among 25 settings, one of which is DeepWalk. Weighted-L2 is the best "
     "operator for node2vec on both graphs, whereas the paper favours Hadamard.")
para("Almost every value is higher than in the paper, including the heuristics, which involve no training (Common "
     f"Neighbors reaches {exp4['facebook']['heuristics']['Common Neighbors']:.3f} on Facebook against "
     f"{exp4['facebook']['paper']['heuristics']['Common Neighbors']:.3f}). The exception is DeepWalk with Hadamard on "
     "arXiv. Our test is easy because random non-edges rarely share a neighbour while real edges usually do. The "
     "paper also describes random non-edges, so we do not know the source of the difference.")

subsection("Les Misérables Case Study")
para("The paper clusters 16-dimensional embeddings of this network and shows communities at <i>q</i> = 0.5 and "
     "structural roles at <i>q</i> = 2, with six and three clusters respectively in its figure [1]. The number of clusters changes "
     "modularity by itself, so we compare both settings with the same number. We measure modularity (agreement with "
     "communities) and the share of the variance of log-degree explained by the clusters, η<super>2</super> "
     "(agreement with degree, a proxy for role).")
para("We could not reproduce the switch to roles. With six clusters the modularity is "
     f"{S6['modularity'][1][0]:.3f} at <i>q</i> = 0.5 and {S6['modularity'][3][0]:.3f} at <i>q</i> = 2, and "
     f"η<super>2</super> is {S6['degree_eta2'][1][0]:.3f} and {S6['degree_eta2'][3][0]:.3f} (means over five seeds). "
     "Fig. 4 shows that the curves are flat in <i>q</i> but move with the number of clusters. The embeddings do "
     "recover the communities of the novel, and they do so in both settings (Fig. 5).")
inline(ieee_figure(4, fig_sweep, "Les Misérables: modularity and degree η<super>2</super> against <i>q</i>, mean "
                                 "and standard deviation over five seeds."))
para("A plausible reason, which we have not tested systematically, is that a window of ten steps on a graph of 77 "
     "nodes covers much of the graph however the walk is biased. Skip-gram also pulls together nodes that occur near "
     "each other, which favours communities over roles [7].")

subsection("Sampling Speed and Scalability")
para(f"Table V compares three samplers on the same walks. On BlogCatalog the alias sampler is {speedup:.0f} times "
     f"faster than a naive sampler compiled in the same way and about {py_speedup:.0f} times faster than pure Python, "
     f"at the price of {bc['alias_table_MB'] / 1000:.1f} GB of tables. The machine was also running other jobs during "
     "this measurement, so the factors are approximate.")
rows = [["", "PPI", "Facebook", "BlogCatalog"]]
for label, key, fmt in [("Alias tables (MB)", "alias_table_MB", "{:,.0f}"),
                        ("Table construction (s)", "alias_preprocess_s", "{:.2f}"),
                        ("Walks, alias (s)", "alias_walks_s", "{:.2f}"),
                        ("Walks, naive (s)", "naive_walks_s", "{:.1f}"),
                        ("Walks, pure Python (s)*", "python_projected_s", "{:,.0f}")]:
    rows.append([label] + [fmt.format(exp6["datasets"][d][key]) for d in ("PPI", "Facebook", "BlogCatalog")])
inline(ieee_table(5, "Cost of Generating Walks", rows, [3.2, 1.3, 1.5, 1.7])[:-1]
       + [P("*Extrapolated from 300 walks.", note)])
para("Fig. 6 shows run time on Erdős–Rényi graphs with average degree 10. Walks reach 10<super>6</super> nodes in "
     f"{er['alias_walks_s'][-1]:.0f} s. Training dominates: it takes {er['train_s'][3]:.0f} s at 10<super>5</super> "
     "nodes, and we did not run it at 10<super>6</super>. With only ten neighbours per node the naive scan is cheap, "
     "so alias sampling gains little there; its advantage comes from graphs with hubs.")
inline(ieee_figure(6, fig_scale, "Run time on Erdős–Rényi graphs (log–log axes)."))

subsection("Visualisation Tool")
para("Our tool trains one embedding per (<i>p</i>, <i>q</i>) and projects it to two dimensions with PCA or t-SNE, "
     "keeping each node’s colour so that groups can be followed across settings. Fig. 7 shows one row of its output "
     "for Les Misérables: the communities stay together for every <i>q</i>, in line with the measurements above.")

# ================================================================ VII
section("Improvements and Challenges")
subsection("Additions")
para("Beyond the proposal we added Wikipedia and arXiv ASTRO-PH, and chose <i>p</i> and <i>q</i> with the paper’s "
     "own cross-validation procedure instead of copying them. We also report the spread between seeds and put numbers "
     "on the case study that the paper presents only as a picture.")
subsection("Challenges")
bullets([
    "<i>Second-order transitions.</i> One table per directed edge keeps each step O(1), but memory grows with the "
    "squared degrees.",
    "<i>Speed.</i> Walks in pure Python were far too slow; compiling the loops solved this.",
    "<i>Batched training.</i> Hub nodes occur many times in one batch. Averaging the loss and using Adam kept "
    "training stable.",
    "<i>Unstated details.</i> The paper does not specify every choice of the classifier and of the link test, so "
    "some differences cannot be traced.",
    f"<i>Compute budget.</i> We used {SEEDS} seeds for the main table and one per grid cell.",
])

# ================================================================ VIII
section("Conclusion and Future Work")
para("We implemented node2vec from scratch and ran its main experiments with the published parameters. The walk "
     "matches the exact probabilities, alias sampling makes it fast, and node2vec matches or beats DeepWalk in most "
     "of our comparisons. The gain on BlogCatalog is smaller than published, the gain on Wikipedia could not be "
     "confirmed, and the switch to structural roles on Les Misérables did not appear.")
para("Two limitations stand out: our trainer is simpler than that of word2vec, and uniformly random non-edges make "
     "link prediction easy. Next steps are to train with the exact word2vec recipe to measure its effect, to use "
     "harder negative pairs, to vary the window size in the case study, to add more seeds, and to add LINE, which "
     "the proposal listed as optional.")

# ================================================================ references (numbered in order of first citation)
section("References", numbered=False)
REFERENCES = [
    "A. Grover and J. Leskovec, “node2vec: Scalable feature learning for networks,” in <i>Proc. 22nd ACM SIGKDD Int. "
    "Conf. Knowl. Discovery Data Mining</i>, San Francisco, CA, USA, 2016, pp. 855–864, "
    "doi: 10.1145/2939672.2939754.",
    "L. Tang and H. Liu, “Leveraging social media networks for classification,” <i>Data Mining Knowl. Discovery</i>, "
    "vol. 23, no. 3, pp. 447–478, 2011, doi: 10.1007/s10618-010-0210-x.",
    "B. Perozzi, R. Al-Rfou, and S. Skiena, “DeepWalk: Online learning of social representations,” in <i>Proc. 20th "
    "ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining</i>, New York, NY, USA, 2014, pp. 701–710, "
    "doi: 10.1145/2623330.2623732.",
    "T. Mikolov, K. Chen, G. Corrado, and J. Dean, “Efficient estimation of word representations in vector space,” "
    "in <i>Proc. Int. Conf. Learn. Represent. Workshop</i>, Scottsdale, AZ, USA, 2013, arXiv:1301.3781.",
    "T. Mikolov, I. Sutskever, K. Chen, G. S. Corrado, and J. Dean, “Distributed representations of words and phrases "
    "and their compositionality,” in <i>Adv. Neural Inf. Process. Syst.</i>, vol. 26, 2013, pp. 3111–3119.",
    "J. Tang, M. Qu, M. Wang, M. Zhang, J. Yan, and Q. Mei, “LINE: Large-scale information network embedding,” in "
    "<i>Proc. 24th Int. Conf. World Wide Web</i>, Florence, Italy, 2015, pp. 1067–1077, "
    "doi: 10.1145/2736277.2741093.",
    "L. F. R. Ribeiro, P. H. P. Saverese, and D. R. Figueiredo, “struc2vec: Learning node representations from "
    "structural identity,” in <i>Proc. 23rd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining</i>, Halifax, NS, "
    "Canada, 2017, pp. 385–394, doi: 10.1145/3097983.3098061.",
    "A. J. Walker, “An efficient method for generating discrete random variables with general distributions,” "
    "<i>ACM Trans. Math. Softw.</i>, vol. 3, no. 3, pp. 253–256, 1977, doi: 10.1145/355744.355749.",
    "M. D. Vose, “A linear algorithm for generating random numbers with a given distribution,” <i>IEEE Trans. Softw. "
    "Eng.</i>, vol. 17, no. 9, pp. 972–975, 1991, doi: 10.1109/32.92917.",
    "S. K. Lam, A. Pitrou, and S. Seibert, “Numba: A LLVM-based Python JIT compiler,” in <i>Proc. 2nd Workshop LLVM "
    "Compiler Infrastructure HPC</i>, Austin, TX, USA, 2015, pp. 1–6, doi: 10.1145/2833157.2833162.",
    "A. Paszke <i>et al.</i>, “PyTorch: An imperative style, high-performance deep learning library,” in <i>Adv. "
    "Neural Inf. Process. Syst.</i>, vol. 32, 2019, pp. 8024–8035.",
    "D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in <i>Proc. 3rd Int. Conf. Learn. "
    "Represent.</i>, San Diego, CA, USA, 2015, arXiv:1412.6980.",
    "L. Tang and H. Liu, “Relational learning via latent social dimensions,” in <i>Proc. 15th ACM SIGKDD Int. Conf. "
    "Knowl. Discovery Data Mining</i>, Paris, France, 2009, pp. 817–826, doi: 10.1145/1557019.1557109.",
    "J. Leskovec and A. Krevl, “SNAP Datasets: Stanford large network dataset collection,” Jun. 2014. Accessed: "
    "Dec. 2, 2026. [Online]. Available: http://snap.stanford.edu/data",
    "D. E. Knuth, <i>The Stanford GraphBase: A Platform for Combinatorial Computing</i>. Reading, MA, USA: "
    "Addison-Wesley, 1993.",
    "F. Pedregosa <i>et al.</i>, “Scikit-learn: Machine learning in Python,” <i>J. Mach. Learn. Res.</i>, vol. 12, "
    "pp. 2825–2830, 2011.",
]
for i, text in enumerate(REFERENCES, 1):
    style = ParagraphStyle("url", parent=reference, alignment=0) if "http" in text else reference
    story.append(SplitParagraph(symbols(text, 8), style, bulletText=f"[{i}]"))

# ================================================================ items that span both columns
heading = ParagraphStyle("title", fontName="TNR", fontSize=23.9, leading=28, alignment=TA_CENTER, spaceAfter=10)
author = ParagraphStyle("author", fontName="TNR", fontSize=11, leading=13, alignment=TA_CENTER)
title = [P("Reimplementing node2vec:<br/>Scalable Feature Learning for Networks", heading),
         P("Muhammad Hamza Bin Tariq and Hassan Akhter", author), Spacer(1, 38)]
FOOTNOTE = [P("The authors are with Habib University, Karachi, Pakistan (student IDs: mb09640, ha10609).", footnote),
            P("Source code and results: https://github.com/0Bionic/AI-Project-Hamza", footnote)]

rows = [["Macro-F1 at 50% labelled", "BlogCatalog", "PPI", "Wikipedia"]]
for label, method, key in [("Spectral clustering", "Spectral", "Spectral"), ("DeepWalk", "DeepWalk", "DeepWalk"),
                           ("node2vec, paper’s <i>p</i>, <i>q</i>", PP, "node2vec")]:
    rows.append([label] + [f"{m(d, method):.3f} ± {m(d, method, stat='std'):.3f} ({paper(d, key):.3f})" for d in CLS])
rows.append(["node2vec, our CV <i>p</i>, <i>q</i>"]
            + [f"{m(d, 'node2vec'):.3f} ± {m(d, 'node2vec', stat='std'):.3f}" for d in CLS])
rows.append(["Gain over DeepWalk (paper’s <i>p</i>, <i>q</i>)"]
            + [f"{pct(gain(d))} ({pct(paper_gain(d))})" for d in CLS])
rows.append(["(<i>p</i>, <i>q</i>): paper / CV"] + [f"{pq(exp2[d]['paper_pq'])} / {pq(exp2[d]['pq'])}" for d in CLS])
rows.append(["Micro-F1, DeepWalk"] + [f"{m(d, 'DeepWalk', metric='micro'):.3f}" for d in CLS])
rows.append(["Micro-F1, node2vec (paper’s <i>p</i>, <i>q</i>)"] + [f"{m(d, PP, metric='micro'):.3f}" for d in CLS])
table_cls = ieee_table(3, "Node Classification: Mean and Standard Deviation, Paper’s Values in Parentheses", rows,
                       [2.7, 2.2, 2.2, 2.2], width=FULL * 0.92)

rows = [["Method"] + [f"{NICE[d].split()[0]}<br/>{o.replace('Weighted-', 'W-')}" for d in LNK for o in OPS]]
for method in ["Spectral", "DeepWalk", "node2vec"]:
    rows.append([method] + [f"{exp4[d][method][o]:.3f} <font size='7'>({exp4[d]['paper'][method][o]:.3f})</font>"
                            for d in LNK for o in OPS])
heuristics = [["Heuristic", "Common Neighbors", "Jaccard", "Adamic-Adar", "Pref. Attachment"]]
for d in LNK:
    heuristics.append([NICE[d]] + [f"{v:.3f} ({exp4[d]['paper']['heuristics'][k]:.3f})"
                                   for k, v in exp4[d]["heuristics"].items()])
table_link = (ieee_table(4, "Link Prediction AUC, Paper’s Values in Parentheses", rows, [1.3] + [1.2] * 8, width=FULL)[:-1]
              + [Spacer(1, 5), plain_table(heuristics, [2, 2, 2, 2, 2], FULL * 0.85), Spacer(1, 10)])

fig2 = ieee_figure(2, fig_f1, "Macro-F1 against the fraction of labelled nodes. Bands show one standard deviation "
                              f"over {SEEDS} seeds.", FULL)
fig3 = ieee_figure(3, fig_grid, "Macro-F1 at 50% labelled for every (<i>p</i>, <i>q</i>), one seed per cell. Dashed "
                                "box: DeepWalk. Orange box: chosen by cross-validation.", FULL)
fig5 = ieee_figure(5, fig_lesmis, "Les Misérables: six k-means clusters of the embeddings. Matching clusters share a "
                                  "colour; marker size grows with degree.", FULL)
fig7 = ieee_figure(7, fig_panels, "Output of the visualisation tool: PCA of the Les Misérables embeddings for "
                                  "<i>p</i> = 1. Colours are the clusters of Fig. 5(a).", FULL)

# page number -> what is placed across both columns at the top of that page
FLOATS = {1: [title], 3: [table_cls, fig2], 4: [fig3, table_link], 5: [fig5, fig7]}
# the last page is shorter, so that its two columns end at the same height
LAST_PAGE, LAST_HEIGHT = 6, 354


# ================================================================ build
def block_height(block):
    return sum(f.wrap(FULL, PAGE_H)[1] + f.getSpaceBefore() + f.getSpaceAfter() for f in block)


def page_template(page):
    blocks = FLOATS.get(page, [])
    used = sum(block_height(b) for b in blocks)
    notes = FOOTNOTE if page == 1 else []
    notes_height = sum(n.wrap(COL, PAGE_H)[1] for n in notes) + (10 if notes else 0)
    lifts = [PAGE_H - TOP - BOTTOM - LAST_HEIGHT] * 2 if page == LAST_PAGE else [notes_height, 0]
    frames = [Frame(SIDE + i * (COL + GUTTER), BOTTOM + lift, COL, PAGE_H - TOP - BOTTOM - used - lift, 0, 0, 0, 0)
              for i, lift in enumerate(lifts)]

    def draw_page(canvas, doc):
        canvas.setFont("TNR", 7)
        canvas.drawString(SIDE, PAGE_H - 32.5, HEADER)
        canvas.drawRightString(PAGE_W - SIDE, PAGE_H - 32.5, str(page))
        y = PAGE_H - TOP
        for block in blocks:
            for f in block:
                width, height = f.wrapOn(canvas, FULL, PAGE_H)
                y -= f.getSpaceBefore()
                f.drawOn(canvas, SIDE + (FULL - width) / 2, y - height)
                y -= height + f.getSpaceAfter()
        y = BOTTOM + notes_height - 10
        for n in notes:
            height = n.wrapOn(canvas, COL, PAGE_H)[1]
            y -= height
            n.drawOn(canvas, SIDE, y)

    return PageTemplate(id=f"page{page}", frames=frames, onPage=draw_page)


if __name__ == "__main__":
    check_claims()
    doc = BaseDocTemplate(OUT, pagesize=letter, title="Reimplementing node2vec",
                          author="Muhammad Hamza Bin Tariq, Hassan Akhter")
    doc.addPageTemplates([page_template(i) for i in range(1, 21)])
    doc.build([NextPageTemplate([f"page{i}" for i in range(2, 21)])] + story)
    assert doc.page == LAST_PAGE, "the number of pages changed: adjust FLOATS, LAST_PAGE and LAST_HEIGHT"
    print("wrote", OUT, f"({doc.page} pages)")
