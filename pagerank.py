import numpy as np
import scipy.sparse as sp
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# Graph Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_edge_list(filepath, comment="#", max_edges=None):
    """Load a directed graph from a tab/space-separated edge-list file."""
    edges = []
    nodes = set()
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(comment):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            src, dst = int(parts[0]), int(parts[1])
            if src == dst:          # skip self-loops
                continue
            edges.append((src, dst))
            nodes.update([src, dst])
            if max_edges and len(edges) >= max_edges:
                break
    return edges, sorted(nodes)


# ─────────────────────────────────────────────────────────────────────────────
# Transition Matrix Construction
# ─────────────────────────────────────────────────────────────────────────────

def build_transition_matrix(edges, node_list):
    """
    Build the column-stochastic transition matrix M.
    M[i, j] = 1 / out_degree(j)  if there is an edge j -> i
             = 0                  otherwise
    Dangling nodes (out_degree = 0) are handled by treating them as linked
    to all pages uniformly (standard dangling-node fix).
    """
    N = len(node_list)
    idx = {n: i for i, n in enumerate(node_list)}

    out_deg = defaultdict(int)
    valid_edges = []
    for src, dst in edges:
        if src in idx and dst in idx:
            out_deg[src] += 1
            valid_edges.append((src, dst))

    rows, cols, data = [], [], []
    for src, dst in valid_edges:
        rows.append(idx[dst])           # row = destination node
        cols.append(idx[src])           # col = source node
        data.append(1.0 / out_deg[src])

    M = sp.csc_matrix((data, (rows, cols)), shape=(N, N))

    # Dangling-node vector: 1/N for every dangling node column
    dangling_mask = np.array(
        [1.0 / N if out_deg.get(n, 0) == 0 else 0.0 for n in node_list]
    )
    return M, dangling_mask


# ─────────────────────────────────────────────────────────────────────────────
# Power Iteration PageRank
# ─────────────────────────────────────────────────────────────────────────────

def pagerank_power(M, dangling_mask, p=0.15, max_iter=200, tol=1e-10):
    """
    Power-iteration PageRank.

    Update rule (with dangling-node fix):
        R_{t+1} = (1-p) * (M * R_t + dangling_term) + (p/N) * 1

    Parameters
    ----------
    M            : column-stochastic sparse matrix (N x N)
    dangling_mask: 1-D array, dangling_mask[j] = 1/N if j is dangling, else 0
    p            : teleportation probability  (default 0.15)
    max_iter     : maximum iterations
    tol          : L1 convergence tolerance

    Returns
    -------
    R      : PageRank vector (sums to 1)
    errors : L1 error at each iteration
    """
    N = M.shape[0]
    R = np.full(N, 1.0 / N)
    errors = []

    for _ in range(max_iter):
        dangling_sum = float(dangling_mask @ R)   # scalar
        R_new = (1 - p) * (M.dot(R) + dangling_sum * np.ones(N)) + (p / N) * np.ones(N)

        err = np.linalg.norm(R_new - R, 1)
        errors.append(err)
        R = R_new
        if err < tol:
            break

    return R, errors


# ─────────────────────────────────────────────────────────────────────────────
# Closed-Form PageRank  R = (I − (1−p)·M)^{−1} · (p/N) · 1
# ─────────────────────────────────────────────────────────────────────────────

def pagerank_closed_form(M, p=0.15):
    """
    Closed-form PageRank by solving the linear system:
        (I − (1−p)·M) R = (p/N) · 1

    Only feasible for small N (≤ ~5 000).
    Returns R normalised to sum to 1.
    """
    N = M.shape[0]
    if N > 5_000:
        raise ValueError(
            f"Matrix is {N}×{N}. Closed-form is only practical for N ≤ 5 000."
        )
    M_dense = M.toarray() if sp.issparse(M) else np.asarray(M)
    A = np.eye(N) - (1.0 - p) * M_dense
    b = (p / N) * np.ones(N)
    R = np.linalg.solve(A, b)
    R = np.abs(R)          # numerical artefacts can give tiny negatives
    R /= R.sum()
    return R


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def compute_pagerank(filepath, p=0.15, max_edges=None, method="power"):
    """
    End-to-end PageRank computation from an edge-list file.

    Returns (R, node_list, errors)  where errors is [] for closed-form.
    """
    edges, node_list = load_edge_list(filepath, max_edges=max_edges)
    M, dangling_mask = build_transition_matrix(edges, node_list)

    if method == "closed":
        R = pagerank_closed_form(M, p=p)
        return R, node_list, []
    else:
        R, errors = pagerank_power(M, dangling_mask, p=p)
        return R, node_list, errors
