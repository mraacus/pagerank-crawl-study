import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
import os, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from pagerank import (build_transition_matrix, pagerank_power,
                      pagerank_closed_form, load_edge_list)
from crawl_strategy import (top_k_crawl_targets, DEMO_GRAPH, DEMO_PR)

FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

STYLE = {
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "figure.dpi": 150,
}
plt.rcParams.update(STYLE)

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f"]

# ─────────────────────────────────────────────────────────────────────────────
# Helper: build a small 4-node benchmark graph  (Yahoo/Amazon/Microsoft example)
# ─────────────────────────────────────────────────────────────────────────────

def small_graph():
    """
    6-node directed web graph for illustrative purposes.
    Nodes: 0=Yahoo, 1=Amazon, 2=Microsoft, 3=Google, 4=Wikipedia, 5=SpamSite
    """
    edges = [
        (0, 1), (0, 2),          # Yahoo -> Amazon, Microsoft
        (1, 0), (1, 3),          # Amazon -> Yahoo, Google
        (2, 1),                  # Microsoft -> Amazon
        (3, 0), (3, 2), (3, 4),  # Google -> Yahoo, Microsoft, Wikipedia
        (4, 3), (4, 0),          # Wikipedia -> Google, Yahoo
        (5, 5),                  # SpamSite self-loop (spider trap)
    ]
    nodes = list(range(6))
    return edges, nodes


LABELS = {0: "Yahoo", 1: "Amazon", 2: "Microsoft",
          3: "Google", 4: "Wikipedia", 5: "SpamSite"}

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Network topology
# ─────────────────────────────────────────────────────────────────────────────

def fig_network():
    edges, nodes = small_graph()
    G = nx.DiGraph()
    G.add_edges_from(edges)

    pos = nx.spring_layout(G, seed=42, k=2.0)
    node_labels = {n: LABELS[n] for n in nodes}

    M, dm = build_transition_matrix(edges, nodes)
    R, _ = pagerank_power(M, dm, p=0.15)
    node_sizes = [R[n] * 20_000 + 500 for n in nodes]
    node_colors = [PALETTE[i % len(PALETTE)] for i in nodes]

    fig, ax = plt.subplots(figsize=(8, 5))
    nx.draw_networkx_edges(G, pos, ax=ax, arrowsize=18, edge_color="#999999",
                           connectionstyle="arc3,rad=0.12", width=1.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color=node_colors, alpha=0.9)
    nx.draw_networkx_labels(G, pos, labels=node_labels, ax=ax,
                            font_size=9, font_weight="bold")
    # annotate PR
    for n in nodes:
        x, y = pos[n]
        ax.text(x, y - 0.13, f"PR={R[n]:.3f}", ha="center",
                fontsize=7.5, color="#333333")

    ax.set_title("Figure 1 — Illustrative 6-Node Web Graph\n"
                 "(node size ∝ PageRank, p = 0.15)", pad=12)
    ax.axis("off")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig1_network.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: PageRank vs teleportation probability p
# ─────────────────────────────────────────────────────────────────────────────

def fig_pr_vs_p():
    edges, nodes = small_graph()
    M, dm = build_transition_matrix(edges, nodes)
    N = len(nodes)

    p_values = np.linspace(0.01, 0.99, 80)
    ranks = np.zeros((N, len(p_values)))

    for j, p in enumerate(p_values):
        R, _ = pagerank_power(M, dm, p=p, tol=1e-12)
        ranks[:, j] = R

    fig, ax = plt.subplots(figsize=(8, 5))
    for n in range(N):
        ax.plot(p_values, ranks[n], color=PALETTE[n % len(PALETTE)],
                lw=2, label=LABELS[n])

    ax.axvline(0.15, color="gray", ls="--", lw=1, label="p = 0.15 (default)")
    ax.set_xlabel("Teleportation probability p")
    ax.set_ylabel("PageRank score")
    ax.set_title("Figure 2 — PageRank vs Teleportation Probability p")
    ax.legend(fontsize=9, ncol=2)
    ax.set_xlim(0, 1)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_pr_vs_p.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: Convergence of power iteration for different p
# ─────────────────────────────────────────────────────────────────────────────

def fig_convergence():
    edges, nodes = small_graph()
    M, dm = build_transition_matrix(edges, nodes)

    p_list = [0.05, 0.15, 0.30, 0.50, 0.85]
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, p in enumerate(p_list):
        _, errors = pagerank_power(M, dm, p=p, tol=1e-14, max_iter=150)
        ax.semilogy(range(1, len(errors) + 1), errors,
                    color=PALETTE[i], lw=2, label=f"p = {p}")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("L1 error  ||R_t − R_{t-1}||₁")
    ax.set_title("Figure 3 — Power Iteration Convergence for Different p")
    ax.legend(fontsize=10)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig3_convergence.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4: Closed-form vs Power Iteration comparison
# ─────────────────────────────────────────────────────────────────────────────

def fig_closed_vs_power():
    edges, nodes = small_graph()
    M, dm = build_transition_matrix(edges, nodes)

    p_list = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.85]
    max_errs = []

    for p in p_list:
        R_power, _ = pagerank_power(M, dm, p=p, tol=1e-14)
        R_closed = pagerank_closed_form(M, p=p)
        max_errs.append(np.max(np.abs(R_power - R_closed)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: scatter for p = 0.15
    R_pow, _ = pagerank_power(M, dm, p=0.15, tol=1e-14)
    R_cl = pagerank_closed_form(M, p=0.15)
    ax1.scatter(R_cl, R_pow, s=90, color=PALETTE[0], zorder=5)
    lims = [min(R_cl.min(), R_pow.min()) * 0.9,
            max(R_cl.max(), R_pow.max()) * 1.1]
    ax1.plot(lims, lims, "k--", lw=1, label="y = x")
    for n in range(len(nodes)):
        ax1.annotate(LABELS[n], (R_cl[n], R_pow[n]),
                     textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax1.set_xlabel("Closed-form PageRank")
    ax1.set_ylabel("Power-iteration PageRank")
    ax1.set_title("(a) Closed-form vs Power Iteration  (p=0.15)")
    ax1.legend()

    # Right: max absolute error across p values
    ax2.semilogy(p_list, max_errs, "o-", color=PALETTE[1], lw=2, ms=7)
    ax2.set_xlabel("Teleportation probability p")
    ax2.set_ylabel("Max absolute error")
    ax2.set_title("(b) Max |closed − power| vs p")
    ax2.grid(True, which="both", ls=":", alpha=0.4)

    fig.suptitle("Figure 4 — Validation: Closed-Form vs Power Iteration", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig4_closed_vs_power.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5: Synthetic large-graph PageRank distribution (log–log)
# ─────────────────────────────────────────────────────────────────────────────

def fig_large_graph():
    """
    Generate a synthetic power-law web graph (Barabási–Albert) to approximate
    the statistics seen in web-Google.txt.  Replace with real data if available.
    """
    rng = np.random.default_rng(0)
    N = 5_000
    m = 3   # BA model parameter

    G = nx.barabasi_albert_graph(N, m, seed=0)
    DG = nx.DiGraph()
    for u, v in G.edges():
        if rng.random() < 0.6:
            DG.add_edge(u, v)
        else:
            DG.add_edge(v, u)

    edges = list(DG.edges())
    node_list = list(range(N))
    M, dm = build_transition_matrix(edges, node_list)

    t0 = time.time()
    R, errors = pagerank_power(M, dm, p=0.15, tol=1e-10)
    elapsed = time.time() - t0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: log–log rank–score plot
    sorted_R = np.sort(R)[::-1]
    ax1.loglog(np.arange(1, N + 1), sorted_R, color=PALETTE[0], lw=1.5)
    ax1.set_xlabel("Page rank (descending)")
    ax1.set_ylabel("PageRank score")
    ax1.set_title(f"(a) Rank–Score Distribution  (N={N:,})\n"
                  f"Converged in {len(errors)} iters, {elapsed:.2f}s")
    ax1.grid(True, which="both", ls=":", alpha=0.4)

    # Right: histogram of log10(PR)
    log_R = np.log10(R + 1e-12)
    ax2.hist(log_R, bins=50, color=PALETTE[1], edgecolor="white", alpha=0.85)
    ax2.set_xlabel("log₁₀(PageRank)")
    ax2.set_ylabel("Number of pages")
    ax2.set_title("(b) PageRank Score Distribution")
    ax2.grid(True, ls=":", alpha=0.4)

    fig.suptitle(f"Figure 5 — PageRank on Synthetic Scale-Free Web Graph (N={N:,} nodes)",
                 y=1.01)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig5_large_graph.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    # Return top-10 nodes for the table in the report
    top10 = np.argsort(R)[::-1][:10]
    return [(node_list[i], R[i]) for i in top10]


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6: AI Crawl Priority Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def fig_crawl_priority():
    candidates = top_k_crawl_targets(DEMO_GRAPH, DEMO_PR, k=10,
                                     allowed_only=False)

    urls_short = [c.url.replace("https://", "").replace("http://", "")[:40]
                  for c in candidates]
    pr_vals = [c.pagerank for c in candidates]
    q_vals = [c.quality_score for c in candidates]
    colors = ["#2ca02c" if c.crawl_allowed else "#d62728" for c in candidates]

    x = np.arange(len(candidates))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars1 = ax.bar(x - width / 2, pr_vals, width, label="PageRank",
                   color=PALETTE[0], alpha=0.85)
    bars2 = ax.bar(x + width / 2, q_vals, width, label="Quality score",
                   color=PALETTE[1], alpha=0.85)

    # Colour borders by allow/block
    for bar, col in zip(list(bars1) + list(bars2), colors * 2):
        bar.set_edgecolor(col)
        bar.set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels(urls_short, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("Figure 6 — AI Crawl Priority Scores\n"
                 "(green border = allowed, red border = blocked by heuristic)")
    ax.legend()
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig6_crawl_priority.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7: Effect of damping on spider traps
# ─────────────────────────────────────────────────────────────────────────────

def fig_spider_trap():
    """
    Show how taxation (p > 0) rescues PageRank from a spider trap.
    Spider trap: nodes {3,4} form a closed loop.
    """
    # 5 nodes: 0,1,2 normal; 3,4 form a spider trap
    edges = [(0, 1), (1, 0), (1, 2), (2, 0),
             (2, 3),          # entry into trap
             (3, 4), (4, 3)]  # trap loop
    nodes = list(range(5))
    labels = {0: "A", 1: "B", 2: "C", 3: "Trap1", 4: "Trap2"}
    M, dm = build_transition_matrix(edges, nodes)

    p_vals = np.linspace(0.01, 0.99, 100)
    trap_mass = []
    for p in p_vals:
        R, _ = pagerank_power(M, dm, p=p, tol=1e-13)
        trap_mass.append(R[3] + R[4])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Graph
    G = nx.DiGraph(); G.add_edges_from(edges)
    pos = nx.spring_layout(G, seed=7, k=2.5)
    node_col = [PALETTE[0] if n < 3 else PALETTE[3] for n in nodes]
    nx.draw_networkx(G, pos, ax=ax1, labels=labels, node_color=node_col,
                     node_size=900, font_size=9, font_weight="bold",
                     arrowsize=18, edge_color="#888888",
                     connectionstyle="arc3,rad=0.12")
    ax1.set_title("(a) Graph with Spider Trap (nodes Trap1, Trap2)")
    ax1.axis("off")

    # Trap mass vs p
    ax2.plot(p_vals, trap_mass, color=PALETTE[3], lw=2.5)
    ax2.axhline(0.4, color="gray", ls="--", lw=1, label="40% mass")
    ax2.set_xlabel("Teleportation probability p")
    ax2.set_ylabel("Total PageRank mass in trap")
    ax2.set_title("(b) Trap Mass vs p\n(higher p = less mass absorbed by trap)")
    ax2.legend(); ax2.grid(True, ls=":", alpha=0.4)

    fig.suptitle("Figure 7 — Spider Trap and the Role of Teleportation", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig7_spider_trap.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating figures …")
    fig_network()
    fig_pr_vs_p()
    fig_convergence()
    fig_closed_vs_power()
    top10 = fig_large_graph()
    fig_crawl_priority()
    fig_spider_trap()
    print("\nTop-10 nodes by PageRank (synthetic graph):")
    for rank, (node, score) in enumerate(top10, 1):
        print(f"  {rank:2d}. Node {node:5d}  PR = {score:.6f}")
    print("\nAll figures written to", FIG_DIR)
