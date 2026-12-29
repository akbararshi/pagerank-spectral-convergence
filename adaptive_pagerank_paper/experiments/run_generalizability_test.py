import io
import csv
import urllib.request
import importlib.util
import numpy as np
import networkx as nx
from scipy.stats import spearmanr, kendalltau
import os
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
import adaptive_pagerank as apr

bench_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "64-match_football_benchmarks.py")
spec = importlib.util.spec_from_file_location("bench64", bench_path)
bench64 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench64)


def load_c_elegans_sparse():
    """Loads the real OpenWorm C. elegans hermaphrodite chemical-synapse connectome."""
    url = "https://raw.githubusercontent.com/openworm/CElegansNeuroML/refs/heads/master/herm_full_edgelist.csv"
    raw = urllib.request.urlopen(url, timeout=12).read().decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    G = nx.DiGraph()
    for row in reader:
        # Clean whitespace from keys/values
        clean = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
        u = clean.get("Neuron 1") or clean.get("Source") or clean.get("Pre")
        v = clean.get("Neuron 2") or clean.get("Target") or clean.get("Post")
        syn_type = clean.get("Type", "").lower()
        w_str = clean.get("Nbr") or clean.get("Weight") or clean.get("Synapses") or "1"
        # Filter to directed chemical synapses (exclude gap junctions 'EJ' if labeled)
        if u and v and u != v and "ej" not in syn_type:
            try:
                w = float(w_str)
            except ValueError:
                w = 1.0
            G.add_edge(u, v, weight=G[u][v]["weight"] + w if G.has_edge(u, v) else w)

    lcc = max(nx.strongly_connected_components(G), key=len)
    sub = G.subgraph(lcc).copy()
    nodes = list(sub.nodes())
    A = nx.to_numpy_array(sub, nodelist=nodes, weight="weight")
    return nodes, A, "C. elegans Chemical Connectome (OpenWorm / Cook et al., Sparse Biological)"

def load_c_elegans_dense_core(url, dense_top_k=20):
    raw = urllib.request.urlopen(url, timeout=15).read().decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    G = nx.DiGraph()
    for row in reader:
        clean = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
        u = clean.get("Source") or clean.get("Neuron 1") or clean.get("Pre")
        v = clean.get("Target") or clean.get("Neuron 2") or clean.get("Post")
        syn_type = clean.get("Type", "").lower()
        w_str = clean.get("Weight") or clean.get("Nbr") or clean.get("Synapses") or "1"
        if u and v and u != v and "ej" not in syn_type:
            try:
                w = float(w_str)
            except ValueError:
                w = 1.0
            G.add_edge(u, v, weight=G[u][v]["weight"] + w if G.has_edge(u, v) else w)

    core = [n for n, _ in sorted(G.degree(weight="weight"), key=lambda x: x[1], reverse=True)[:dense_top_k]]
    sub = G.subgraph(core).copy()
    nodes = list(sub.nodes())
    A = nx.to_numpy_array(sub, nodelist=nodes, weight="weight")
    return nodes, A, f"C. elegans Top-{dense_top_k} Synaptic Core (Dense Asymmetric Biological)"



def weighted_closeness(A):
    n = A.shape[0]
    G = nx.DiGraph()
    for i in range(n):
        G.add_node(i)
        for j in range(n):
            if i != j and A[i, j] > 0:
                G.add_edge(i, j, distance=1.0 / float(A[i, j]))
    cc = nx.closeness_centrality(G, distance="distance")
    return np.array([cc[i] for i in range(n)], dtype=float)

def weighted_leaderrank(A, tol=1e-9, max_iter=500):
    n = A.shape[0]
    A_ext = np.zeros((n + 1, n + 1), dtype=float)
    A_ext[:n, :n] = A
    mean_w = float(np.mean(A[A > 0])) if np.any(A > 0) else 1.0
    A_ext[:n, n] = mean_w
    A_ext[n, :n] = mean_w
    out_deg = A_ext.sum(axis=1)
    P = np.array([A_ext[i] / out_deg[i] if out_deg[i] > 0 else np.full(n + 1, 1.0 / (n + 1)) for i in range(n + 1)])
    v = np.full(n + 1, 1.0 / (n + 1))
    for _ in range(max_iter):
        v_next = v @ P
        if np.linalg.norm(v_next - v, 1) < tol:
            v = v_next
            break
        v = v_next
    return v[:n] + (v[n] / n)

def run_benchmark(nodes, A, label):
    n = len(nodes)
    rho = np.count_nonzero(A) / (n * (n - 1))
    gt = bench64.floyd_warshall_node_deletion(A)

    base, _ = bench64.compute_all_8_methods(A)
    fn = getattr(apr, "density_adaptive_pagerank", None) or getattr(apr, "adaptive_pagerank", None)
    res = fn(A)
    prop_scores, alpha_adap = res if isinstance(res, tuple) else (res, None)
    pi_star, _ = bench64.standard_pagerank(A, damping_coeff=0.65)

    methods = [
        ("Static PageRank (alpha=0.85)", base["Static PageRank (alpha=0.85)"]),
        ("Lowered Static PageRank (alpha=0.60)", base["Lowered Static PageRank (alpha=0.60)"]),
        ("Eigenvector Centrality", base["Eigenvector Centrality"]),
        ("Katz Centrality", base["Katz Centrality"]),
        ("Weighted Betweenness", base["Weighted Betweenness"]),
        ("Weighted Closeness", weighted_closeness(A)),
        ("Weighted LeaderRank", weighted_leaderrank(A)),
        ("Static (0.85) + Outbound Volume", next(v for k, v in base.items() if "Static" in k and "Volume" in k)),
        ("Linear Adaptive + Outbound Volume", next(v for k, v in base.items() if "Linear" in k)),
        ("Density-Adaptive (No Volume)", next(v for k, v in base.items() if "No Volume" in k)),
        ("Raw Outbound Volume", A.sum(axis=1)),
        ("Density-Adaptive PageRank (Proposed)", prop_scores),
    ]

    top1_gt = int(np.argmax(gt))
    top3_gt = set(np.argsort(gt)[-3:])
    ideal = np.argsort(gt)[::-1][:3]
    idcg = sum((2.0 ** gt[idx] - 1.0) / np.log2(r + 2) for r, idx in enumerate(ideal))

    alpha_str = f"{alpha_adap:.3f}" if isinstance(alpha_adap, (int, float, np.floating)) else "N/A"
    sep = "-" * 102
    print(f"\n=== {label} ===")
    print(f"Nodes (N) = {n} | Directed Edges = {np.count_nonzero(A)} | Density (rho) = {rho:.3f} | Adaptive alpha = {alpha_str}")
    print(f"Ground-Truth Top-3 Hubs: {[nodes[i] for i in ideal]}")
    print(sep)
    print(f"{'Method':<38} | {'Top-1':>5} | {'P@3':>6} | {'NDCG@3':>6} | {'Spearman':>8} | {'Kendall':>7} | {'Top-3 Predicted'}")
    print(sep)

    md_lines = [
        f"## {label}",
        f"- **Nodes (N):** {n} | **Directed Edges:** {np.count_nonzero(A)} | **Density ($\\rho$):** {rho:.3f} | **Adaptive $\\alpha$:** {alpha_str}",
        f"- **Ground-Truth Top-3 Hubs:** {', '.join(nodes[i] for i in ideal)}\n",
        "| Method | Top-1 | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\\tau$) | Top-3 Predicted |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for idx, (name, s) in enumerate(methods):
        s = np.asarray(s, dtype=float)
        order = np.argsort(s)[::-1][:3]
        t1 = "Yes" if int(np.argmax(s)) == top1_gt else "No"
        p3 = 100.0 * len(set(order) & top3_gt) / 3.0
        dcg = sum((2.0 ** gt[i] - 1.0) / np.log2(r + 2) for r, i in enumerate(order))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        rs, _ = spearmanr(s, gt)
        kt, _ = kendalltau(s, gt)
        top3_str = ", ".join(nodes[i] for i in order)

        if "Proposed" in name:
            print(sep)
            md_lines.append(f"| **{name}** | **{t1}** | **{p3:.1f}** | **{ndcg:.3f}** | **{rs:.3f}** | **{kt:.3f}** | **{top3_str}** |")
        else:
            md_lines.append(f"| {name} | {t1} | {p3:.1f} | {ndcg:.3f} | {rs:.3f} | {kt:.3f} | {top3_str} |")
        print(f"{name:<38} | {t1:>5} | {p3:5.1f}% | {ndcg:6.3f} | {rs:8.3f} | {kt:7.3f} | {top3_str}")
        if idx == 7:
            print(sep)
    print(sep)
    return "\n".join(md_lines)


if __name__ == "__main__":
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = os.path.join(root_dir, "output")
    os.makedirs(out_dir, exist_ok=True)

    n1, A1, l1 = load_c_elegans_sparse()
    md1 = run_benchmark(n1, A1, l1)

    n2, A2, l2 = load_c_elegans_dense_core("https://raw.githubusercontent.com/openworm/CElegansNeuroML/refs/heads/master/herm_full_edgelist.csv")
    md2 = run_benchmark(n2, A2, l2)

    out_path = os.path.join(out_dir, "generalizability_tests.md")
    with open(out_path, "w") as f:
        f.write(md1 + "\n\n" + md2 + "\n")
    print(f"\nSaved cross-domain results to {out_path}")



