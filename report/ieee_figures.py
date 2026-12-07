"""
Figures for the IEEE report, drawn at their printed size (3.5 in = one column, 7.25 in = both columns)
so the text in them stays readable. They are saved as results/figures/ieee_*.png.

Everything is drawn from results/*.json, except draw_pq_panels(), which trains node2vec on the
77-node Les Misérables graph (about 20 seconds).
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from src.graph import load_les_miserables  # noqa: E402
from src.pipeline import node2vec_embeddings  # noqa: E402

FIG = os.path.join(ROOT, "results", "figures")
COLUMN, FULL = 3.5, 7.25
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
CLUSTER_COLOURS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])
NICE = {"blogcatalog": "BlogCatalog", "ppi": "PPI", "wikipedia": "Wikipedia"}

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "lines.markersize": 3.5, "grid.linewidth": 0.4, "grid.color": "#dddddd", "savefig.dpi": 400,
})


def _save(fig, name):
    path = os.path.join(FIG, f"ieee_{name}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def draw_equation(name, tex, size=10):
    """A displayed equation, cropped to its ink."""
    fig = plt.figure(figsize=(COLUMN, 0.6))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=size)
    path = os.path.join(FIG, f"ieee_eq_{name}.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def draw_alpha():
    """Equation (2): the three cases of alpha."""
    fig = plt.figure(figsize=(COLUMN, 0.75))
    fig.text(0.02, 0.5, r"$\alpha(t, x) =$", va="center", fontsize=10)
    fig.text(0.17, 0.49, "{", va="center", fontsize=40, fontweight="ultralight", family="STIXGeneral")
    for y, value, case in [(0.80, "$1/p$,", "if $x = t$"), (0.50, "$1$,", r"if $x \in N(t)$"), (0.20, "$1/q$,", "otherwise")]:
        fig.text(0.245, y, value, va="center", fontsize=10)
        fig.text(0.36, y, case, va="center", fontsize=10)
    path = os.path.join(FIG, "ieee_eq_alpha.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def draw_walk():
    """The transition rule: the walk moved t -> v and now chooses the next node."""
    fig, ax = plt.subplots(figsize=(COLUMN, 1.7))
    pos = {"t": (0, 0), "v": (1.3, 0), "x1": (0.65, 0.8), "x2": (2.5, 0.6), "x3": (2.5, -0.6)}
    arrow = dict(arrowstyle="-|>", shrinkA=9, shrinkB=9, mutation_scale=9)
    ax.plot(*zip(pos["t"], pos["x1"]), color="#999999", lw=0.8)
    ax.annotate("", pos["v"], pos["t"], arrowprops=dict(color="black", lw=1.8, **arrow))
    ax.annotate("", pos["t"], pos["v"], arrowprops=dict(color=BLUE, lw=0.9, ls="--",
                                                        connectionstyle="arc3,rad=-0.35", **arrow))
    for name in ("x1", "x2", "x3"):
        ax.annotate("", pos[name], pos["v"], arrowprops=dict(color=BLUE, lw=0.9, ls="--", **arrow))
    for text, xy in [(r"$\alpha = 1/p$", (0.65, -0.42)), (r"$\alpha = 1$", (1.28, 0.48)),
                     (r"$\alpha = 1/q$", (1.72, 0.52)), (r"$\alpha = 1/q$", (1.72, -0.55))]:
        ax.text(*xy, text, color=BLUE, ha="center", va="center", fontsize=8)
    labels = {"t": "$t$", "v": "$v$", "x1": "$x_1$", "x2": "$x_2$", "x3": "$x_3$"}
    for name, (x, y) in pos.items():
        ax.scatter(x, y, s=260, color="white", edgecolors="black", linewidths=0.9, zorder=3)
        ax.text(x, y, labels[name], ha="center", va="center", zorder=4, fontsize=9)
    ax.set_xlim(-0.25, 2.75)
    ax.set_ylim(-0.82, 1.02)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return _save(fig, "walk")


def draw_f1(exp2):
    """Macro-F1 against the share of labelled nodes, one panel per dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.1))
    styles = [("Spectral", "Spectral", AQUA, "s", "-"), ("DeepWalk", "DeepWalk", BLUE, "o", "-"),
              ("node2vec (paper p,q)", "node2vec (paper's p, q)", ORANGE, "^", "-"),
              ("node2vec", "node2vec (our CV p, q)", MAGENTA, "v", "--")]
    for ax, (d, res) in zip(axes, exp2.items()):
        for key, label, colour, marker, line in styles:
            ratios = [float(r) for r in res["summary"][key]]
            mean = np.array([v["macro_mean"] for v in res["summary"][key].values()])
            std = np.array([v["macro_std"] for v in res["summary"][key].values()])
            ax.plot(ratios, mean, color=colour, marker=marker, ls=line, label=label)
            ax.fill_between(ratios, mean - std, mean + std, color=colour, alpha=0.15, lw=0)
        ax.set_title(NICE[d])
        ax.set_xlabel("fraction of labelled nodes")
        ax.grid(True)
    axes[0].set_ylabel("Macro-F1")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.91, bottom=0.30, wspace=0.28)
    return _save(fig, "f1")


def draw_grid(exp3):
    """Macro-F1 for every (p, q), one heatmap per dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2))
    for ax, (d, res) in zip(axes, exp3.items()):
        grid, mat = res["grid"], np.array(res["macro"])
        ax.imshow(mat, cmap=BLUES, origin="lower")
        for i in range(len(grid)):
            for j in range(len(grid)):
                dark = mat[i, j] > mat.min() + 0.55 * (mat.max() - mat.min())
                ax.text(j, i, f"{mat[i, j]:.3f}"[1:], ha="center", va="center", fontsize=6.5,
                        color="white" if dark else "black")
        for (p, q), colour, line in [((1, 1), "black", "--"), (res["selected_pq"], ORANGE, "-")]:
            ax.add_patch(plt.Rectangle((grid.index(q) - 0.46, grid.index(p) - 0.46), 0.92, 0.92, fill=False,
                                       edgecolor=colour, lw=1.3, ls=line))
        ticks = [f"{g:g}" for g in grid]
        ax.set_xticks(range(len(grid)), ticks)
        ax.set_yticks(range(len(grid)), ticks)
        ax.tick_params(length=0)
        ax.set_xlabel("$q$")
        ax.set_title(NICE[d])
    axes[0].set_ylabel("$p$")
    fig.subplots_adjust(left=0.045, right=0.995, top=0.91, bottom=0.17, wspace=0.2)
    return _save(fig, "grid")


def _lesmis():
    graph = load_les_miserables(weighted=False)
    return graph, graph.to_networkx()


def draw_lesmis(exp5):
    """Les Misérables coloured by embedding cluster, at q = 0.5 and q = 2."""
    graph, G = _lesmis()
    pos = nx.spring_layout(G, seed=3, k=0.35)
    shown = ["Valjean", "Marius", "Fantine", "Myriel", "Gavroche"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6))
    for ax, (key, title) in zip(axes, [("q=0.5", "(a) p = 1, q = 0.5"), ("q=2.0", "(b) p = 1, q = 2")]):
        clusters = exp5["part_a"][key]["clusters"]
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#bbbbbb", width=0.4)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[8 + 2.5 * d for d in graph.degrees],
                               node_color=[CLUSTER_COLOURS[clusters[n]] for n in graph.node_names],
                               edgecolors="white", linewidths=0.5)
        nx.draw_networkx_labels(G, pos, labels={n: n for n in shown}, ax=ax, font_size=7.5,
                                font_family="Times New Roman", verticalalignment="bottom",
                                bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=0.3))
        ax.set_title(title)
        ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0, wspace=0.05)
    return _save(fig, "lesmis")


def draw_sweep(exp5):
    """Modularity and degree eta^2 against q, with 3 and with 6 clusters."""
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.7), sharex=True)
    for ax, key, label in [(axes[0], "modularity", "modularity"), (axes[1], "degree_eta2", r"degree $\eta^2$")]:
        for sweep, name, colour, marker in [(exp5["sweep"], "6 clusters", BLUE, "o"),
                                            (exp5["sweep_k3"], "3 clusters", ORANGE, "s")]:
            mean, std = np.array(sweep[key]).T
            ax.errorbar(sweep["q"], mean, yerr=std, color=colour, marker=marker, capsize=2, label=name)
        ax.set_ylim(0, 0.7)
        ax.set_ylabel(label)
        ax.grid(True)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(exp5["sweep"]["q"], [f"{q:g}" for q in exp5["sweep"]["q"]])
    axes[1].set_xlabel("$q$   ($p$ = 1)")
    axes[0].legend(ncol=2, loc="upper center")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.98, bottom=0.14, hspace=0.1)
    return _save(fig, "sweep")


def draw_scale(exp6):
    """Run time of each phase on Erdős–Rényi graphs."""
    er = exp6["erdos_renyi"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.4))
    for key, label, colour, marker in [("preprocess_s", "alias tables", YELLOW, "s"),
                                       ("alias_walks_s", "alias walks", BLUE, "o"),
                                       ("naive_walks_s", "naive walks", ORANGE, "^"),
                                       ("train_s", "Skip-gram training", "black", "D")]:
        points = [(n, t) for n, t in zip(er["n"], er[key]) if t is not None]
        ax.plot(*zip(*points), color=colour, marker=marker, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 2e3)
    ax.set_xlabel("number of nodes")
    ax.set_ylabel("seconds")
    ax.grid(True)
    ax.legend()
    fig.subplots_adjust(left=0.14, right=0.98, top=0.98, bottom=0.16)
    return _save(fig, "scale")


def draw_pq_panels(exp5):
    """What the visualisation tool shows: PCA of the embeddings for several q (same colours in every panel)."""
    graph, _ = _lesmis()
    colours = [CLUSTER_COLOURS[exp5["part_a"]["q=0.5"]["clusters"][n]] for n in graph.node_names]
    qs = [0.25, 0.5, 1, 2, 4]
    fig, axes = plt.subplots(1, len(qs), figsize=(FULL, 1.5))
    for ax, q in zip(axes, qs):
        emb, _, _ = node2vec_embeddings(graph, p=1, q=q, dim=16, epochs=20, seed=0, verbose=False)
        xy = PCA(n_components=2, random_state=0).fit_transform(emb)
        ax.scatter(xy[:, 0], xy[:, 1], s=3 + 1.2 * graph.degrees, c=colours, edgecolors="white", linewidths=0.3)
        ax.set_title(f"q = {q:g}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.02, wspace=0.08)
    return _save(fig, "pq_panels")
