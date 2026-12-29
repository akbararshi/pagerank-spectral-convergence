import os
import time
import importlib.util
import numpy as np
import networkx as nx
from scipy.stats import spearmanr, kendalltau, wilcoxon
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

os.makedirs(os.path.join(ROOT_DIR, "output"), exist_ok=True)
bench64_path = os.path.join(BASE_DIR, "64-match_football_benchmarks.py")
spec = importlib.util.spec_from_file_location("bench64", bench64_path)
bench64 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench64)


def load_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    matrices, gts = [], []
    for k in sorted(data.keys()):
        arr = data[k]
        if arr.ndim == 3 and arr.shape[1] == arr.shape[2]:
            matrices = list(arr)
        elif arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            matrices.append(arr)
        elif arr.ndim == 1 and arr.dtype == object and len(arr) > 0 and isinstance(arr[0], np.ndarray) and arr[0].ndim == 2:
            matrices = list(arr)
        elif arr.ndim == 2 and arr.shape[1] != arr.shape[0] and arr.shape[1] == 11:
            gts = list(arr)
        elif arr.ndim == 1 and arr.dtype != object and len(arr) == 11 and k.startswith(("gt", "y", "target", "eff")):
            gts.append(arr)
    if not gts:
        gts = [bench64.floyd_warshall_node_deletion(A) for A in matrices]
    return matrices, gts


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

def evaluate_all(npz_path):
    matrices, gts = load_npz(npz_path)
    keys = [
        "Static PageRank (alpha=0.85)",
        "Lowered Static PageRank (alpha=0.60)",
        "Eigenvector Centrality",
        "Katz Centrality",
        "Weighted Betweenness",
        "Weighted Closeness",
        "Weighted LeaderRank",
        "Raw Outbound Volume",
        "Static (0.85) + Outbound Volume",
        "Linear Adaptive + Outbound Volume",
        "Density-Adaptive (No Volume)",
        "Density-Adaptive PageRank (Proposed)",
    ]
    agg = {k: {"top1": [], "p3": [], "ndcg3": [], "sp": [], "kt": []} for k in keys}

    for A, gt in zip(matrices, gts):
        base, _ = bench64.compute_all_8_methods(A)
        scores = {
            "Static PageRank (alpha=0.85)": base["Static PageRank (alpha=0.85)"],
            "Lowered Static PageRank (alpha=0.60)": base["Lowered Static PageRank (alpha=0.60)"],
            "Eigenvector Centrality": base["Eigenvector Centrality"],
            "Katz Centrality": base["Katz Centrality"],
            "Weighted Betweenness": base["Weighted Betweenness"],
            "Weighted Closeness": weighted_closeness(A),
            "Weighted LeaderRank": weighted_leaderrank(A),
            "Raw Outbound Volume": A.sum(axis=1),
            "Static (0.85) + Outbound Volume": next(v for k, v in base.items() if "Static" in k and "Volume" in k),
            "Linear Adaptive + Outbound Volume": next(v for k, v in base.items() if "Linear" in k),
            "Density-Adaptive (No Volume)": next(v for k, v in base.items() if "No Volume" in k),
            "Density-Adaptive PageRank (Proposed)": next(v for k, v in base.items() if "Proposed" in k),
        }


        top1_gt, top3_gt = int(np.argmax(gt)), set(np.argsort(gt)[-3:])
        ideal = np.argsort(gt)[::-1][:3]
        idcg = sum((2.0 ** gt[idx] - 1.0) / np.log2(r + 2) for r, idx in enumerate(ideal))

        for m in keys:
            s = np.asarray(scores[m], dtype=float)
            order = np.argsort(s)[::-1][:3]
            dcg = sum((2.0 ** gt[idx] - 1.0) / np.log2(r + 2) for r, idx in enumerate(order))
            rs, _ = spearmanr(s, gt)
            kt, _ = kendalltau(s, gt)

            agg[m]["top1"].append(100.0 if int(np.argmax(s)) == top1_gt else 0.0)
            agg[m]["p3"].append(100.0 * len(set(np.argsort(s)[-3:]) & top3_gt) / 3.0)
            agg[m]["ndcg3"].append(dcg / idcg if idcg > 0 else 0.0)
            agg[m]["sp"].append(0.0 if np.isnan(rs) else float(rs))
            agg[m]["kt"].append(0.0 if np.isnan(kt) else float(kt))

    return keys, agg

def format_table_and_md(title, keys, agg):
    base_sp = np.array(agg["Static PageRank (alpha=0.85)"]["sp"])
    sep = "-" * 114
    pretty = [
        f"\n{title}",
        sep,
        f"{'Centrality Method':<38} | {'Top-1':>6} | {'P@3':>6} | {'NDCG@3':>6} | {'Spearman (r_s)':>15} | {'Kendall (tau)':>15} | {'Wilcoxon p':>10}",
        sep,
    ]
    md = [
        f"## {title}\n",
        "| Centrality Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\\tau$) | Wilcoxon $p$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for idx, m in enumerate(keys):
        sp = np.array(agg[m]["sp"])
        kt = np.array(agg[m]["kt"])
        t1, p3, nd = float(np.mean(agg[m]["top1"])), float(np.mean(agg[m]["p3"])), float(np.mean(agg[m]["ndcg3"]))
        sp_mean, sp_std = float(np.mean(sp)), float(np.std(sp))
        kt_mean, kt_std = float(np.mean(kt)), float(np.std(kt))

        if idx == 0:
            p_plain = "1.0000"
        else:
            _, pv = wilcoxon(sp - base_sp)
            p_plain = "< 0.0001" if pv < 1e-4 else f"{pv:.4f}"

        sp_plain = f"{sp_mean:.3f} +/- {sp_std:.3f}"
        kt_plain = f"{kt_mean:.3f} +/- {kt_std:.3f}"
        if "Proposed" in m:
            pretty.append(sep)
            pretty.append(f"{m:<38} | {t1:5.1f}% | {p3:5.1f}% | {nd:6.3f} | {sp_plain:>15} | {kt_plain:>15} | {p_plain:>10}")
            md.append(f"| **{m}** | **{t1:.1f}** | **{p3:.1f}** | **{nd:.3f}** | **{sp_plain}** | **{kt_plain}** | **{p_plain}** |")
        else:
            pretty.append(f"{m:<38} | {t1:5.1f}% | {p3:5.1f}% | {nd:6.3f} | {sp_plain:>15} | {kt_plain:>15} | {p_plain:>10}")
            md.append(f"| {m} | {t1:.1f} | {p3:.1f} | {nd:.3f} | {sp_plain} | {kt_plain} | {p_plain} |")
            if idx == 7:
                pretty.append(sep)

    pretty.append(sep)
    return "\n".join(pretty), "\n".join(md)


if __name__ == "__main__":
    t0 = time.time()
    out_dir = os.path.join(ROOT_DIR, "output")

    k1, a1 = evaluate_all(os.path.join(out_dir, "cached_wc2022_graphs.npz"))
    k2, a2 = evaluate_all(os.path.join(out_dir, "cached_barcelona_graphs.npz"))



    p1, m1 = format_table_and_md("Table II: 2022 FIFA World Cup (64 Matches, 128 Team Graphs)", k1, a1)
    p2, m2 = format_table_and_md("Table III: 2010/2011 FC Barcelona (33 High-Density Matches)", k2, a2)

    with open(os.path.join(out_dir, "final_tables.md"), "w") as f:
        f.write(m1 + "\n\n" + m2 + "\n")


    print(p1)
    print(p2)
    print(f"\nCompleted in {time.time() - t0:.2f}s -> Saved output/final_tables.md")
