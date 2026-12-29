import os
import sys
import importlib.util
import numpy as np
from scipy.stats import spearmanr, kendalltau, wilcoxon

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

import adaptive_pagerank as apr

def load_module_from_candidates(mod_name, filenames):
    for fname in filenames:
        for base in [os.path.join(ROOT_DIR, "experiments"), ROOT_DIR]:
            path = os.path.join(base, fname)
            if os.path.exists(path):
                spec = importlib.util.spec_from_file_location(mod_name, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError(f"Could not locate any of {filenames}")

bench64 = load_module_from_candidates("bench64", ["football_64_benchmarks.py", "64-match_football_benchmarks.py"])
gen_mod = load_module_from_candidates("gen_mod", ["run_generalizability_test.py"])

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

def graph_density(A):
    n = A.shape[0]
    return np.count_nonzero(A) / (n * (n - 1)) if n > 1 else 0.0

def sigmoid_damping(rho, a_min=0.50, a_max=0.85, rho_0=0.50, k=12.0):
    return float(a_min + (a_max - a_min) / (1.0 + np.exp(k * (rho - rho_0))))

def tune_alpha_high_density(matrices, gts):
    best_a, best_rs = 0.85, -1.0
    for a in np.round(np.arange(0.50, 0.86, 0.01), 2):
        rs_vals = []
        for A, gt in zip(matrices, gts):
            pi, _ = bench64.standard_pagerank(A, damping_coeff=float(a))
            rs_vals.append(spearmanr(A.sum(axis=1) * pi, gt)[0])
        mean_rs = float(np.nanmean(rs_vals))
        if mean_rs > best_rs:
            best_rs, best_a = mean_rs, float(a)
    return best_a

def evaluate_dataset(test_A, test_gt, alpha_star, label, node_names=None):
    fn_prop = getattr(apr, "density_adaptive_pagerank", None) or getattr(apr, "adaptive_pagerank", None)
    tuned_name = f"Tuned Static (alpha*={alpha_star:.2f}, High-Fit) + Vol"
    methods = [
        tuned_name,
        "Density-Adaptive PageRank (Proposed)",
    ]
    agg = {m: {"top1": [], "p3": [], "ndcg3": [], "sp": [], "kt": [], "top3_names": []} for m in methods}
    densities, adaptive_alphas = [], []

    for A, gt in zip(test_A, test_gt):
        rho = graph_density(A)
        densities.append(rho)
        adaptive_alphas.append(sigmoid_damping(rho))

        d_out = A.sum(axis=1)
        pi_tuned, _ = bench64.standard_pagerank(A, damping_coeff=alpha_star)
        res = fn_prop(A)
        c_prop = res[0] if isinstance(res, tuple) else res

        scores = {
            tuned_name: d_out * pi_tuned,
            "Density-Adaptive PageRank (Proposed)": c_prop,
        }

        top1_gt = int(np.argmax(gt))
        top3_gt = set(np.argsort(gt)[-3:])
        ideal = np.argsort(gt)[::-1][:3]
        idcg = sum((2.0 ** gt[idx] - 1.0) / np.log2(r + 2) for r, idx in enumerate(ideal))

        for m, s in scores.items():
            s = np.asarray(s, dtype=float)
            order = np.argsort(s)[::-1][:3]
            dcg = sum((2.0 ** gt[idx] - 1.0) / np.log2(r + 2) for r, idx in enumerate(order))
            agg[m]["top1"].append(100.0 if int(np.argmax(s)) == top1_gt else 0.0)
            agg[m]["p3"].append(100.0 * len(set(order) & top3_gt) / 3.0)
            agg[m]["ndcg3"].append(dcg / idcg if idcg > 0 else 0.0)
            agg[m]["sp"].append(float(spearmanr(s, gt)[0]))
            agg[m]["kt"].append(float(kendalltau(s, gt)[0]))
            if node_names is not None:
                agg[m]["top3_names"] = [node_names[idx] for idx in order]

    sep = "-" * 108
    print(f"\n=== Evaluation: {label} (N={len(test_A)}) ===")
    md_lines = [f"### {label} ($N={len(test_A)}$)"]

    if len(test_A) == 1:
        info = f"Density $\\rho = {densities[0]:.4f}$ | Adaptive Damping $\\alpha(\\rho) = {adaptive_alphas[0]:.4f}$"
        print(f"Density rho = {densities[0]:.4f} | Adaptive Damping alpha(rho) = {adaptive_alphas[0]:.4f}")
        md_lines.append(f"- {info}\n")
        md_lines.append("| Method | Top-1 | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\\tau$) | Top-3 Predicted |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    else:
        info = (
            f"Density $\\rho = {np.mean(densities):.3f} \\pm {np.std(densities):.3f}$ "
            f"(range $[{np.min(densities):.3f}, {np.max(densities):.3f}]$) | "
            f"Adaptive Damping $\\alpha(\\rho) = {np.mean(adaptive_alphas):.3f} \\pm {np.std(adaptive_alphas):.3f}$ "
            f"(range $[{np.min(adaptive_alphas):.3f}, {np.max(adaptive_alphas):.3f}]$)"
        )
        print(f"Density rho = {np.mean(densities):.3f} +/- {np.std(densities):.3f} (range [{np.min(densities):.3f}, {np.max(densities):.3f}])")
        print(f"Adaptive Damping alpha(rho) = {np.mean(adaptive_alphas):.3f} +/- {np.std(adaptive_alphas):.3f} (range [{np.min(adaptive_alphas):.3f}, {np.max(adaptive_alphas):.3f}])")
        md_lines.append(f"- {info}\n")
        md_lines.append("| Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\\tau$) |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    print(sep)
    print(f"{'Method':<48} | {'Top-1':>6} | {'P@3':>6} | {'NDCG@3':>6} | {'Spearman':>15} | {'Kendall':>15}")
    print(sep)

    for m in methods:
        t1 = np.mean(agg[m]["top1"])
        p3 = np.mean(agg[m]["p3"])
        nd = np.mean(agg[m]["ndcg3"])
        sp = np.array(agg[m]["sp"])
        kt = np.array(agg[m]["kt"])
        is_prop = "Proposed" in m

        if len(test_A) == 1:
            t1_str = "Yes" if t1 == 100.0 else "No"
            top3_str = ", ".join(agg[m]["top3_names"])
            print(f"{m:<48} | {t1_str:>6} | {p3:5.1f}% | {nd:6.3f} | {sp[0]:>15.3f} | {kt[0]:>15.3f} | Top-3: {top3_str}")
            if is_prop:
                md_lines.append(f"| **{m}** | **{t1_str}** | **{p3:.1f}** | **{nd:.3f}** | **{sp[0]:.3f}** | **{kt[0]:.3f}** | **{top3_str}** |")
            else:
                md_lines.append(f"| {m} | {t1_str} | {p3:.1f} | {nd:.3f} | {sp[0]:.3f} | {kt[0]:.3f} | {top3_str} |")
        else:
            sp_s = f"{np.mean(sp):.3f} +/- {np.std(sp):.3f}"
            kt_s = f"{np.mean(kt):.3f} +/- {np.std(kt):.3f}"
            print(f"{m:<48} | {t1:5.1f}% | {p3:5.1f}% | {nd:6.3f} | {sp_s:>15} | {kt_s:>15}")
            if is_prop:
                md_lines.append(f"| **{m}** | **{t1:.1f}** | **{p3:.1f}** | **{nd:.3f}** | **{sp_s}** | **{kt_s}** |")
            else:
                md_lines.append(f"| {m} | {t1:.1f} | {p3:.1f} | {nd:.3f} | {sp_s} | {kt_s} |")

    print(sep)
    if len(test_A) > 1:
        diff = np.array(agg["Density-Adaptive PageRank (Proposed)"]["sp"]) - np.array(agg[tuned_name]["sp"])
        if np.allclose(diff, 0.0):
            p_str = "Wilcoxon $p$ (Proposed vs. Tuned Static): `1.0000` (identical)"
            print("Wilcoxon p (Proposed vs. Tuned Static): 1.0000 (identical)")
        else:
            _, p_val = wilcoxon(diff)
            p_str = f"Wilcoxon $p$ (Proposed vs. Tuned Static): `{p_val:.4f}`"
            print(f"Wilcoxon p (Proposed vs. Tuned Static): {p_val:.4e}")
        md_lines.append(f"\n- {p_str}")

    return "\n".join(md_lines)

if __name__ == "__main__":
    out_dir = os.path.join(ROOT_DIR, "output")
    os.makedirs(out_dir, exist_ok=True)

    wc_m, wc_gt = load_npz(os.path.join(out_dir, "cached_wc2022_graphs.npz"))
    bc_m, bc_gt = load_npz(os.path.join(out_dir, "cached_barcelona_graphs.npz"))

    all_m = wc_m + bc_m
    all_gt = wc_gt + bc_gt

    high_idx = [i for i, A in enumerate(all_m) if graph_density(A) > 0.60]
    high_A = [all_m[i] for i in high_idx]
    high_gt = [all_gt[i] for i in high_idx]

    alpha_high = tune_alpha_high_density(high_A, high_gt)
    print(f"Calibrated alpha* on High-Density Football Regime (rho > 0.60, N={len(high_A)}): {alpha_high:.2f}")

    # 1. In-Sample: Evaluate on the 21 High-Density Football Graphs
    md_high = evaluate_dataset(high_A, high_gt, alpha_high, "High-Density Football Graphs (rho > 0.60, In-Sample)")

    # 2. Out-of-Domain Transfer: Evaluate on Sparse Full C. elegans Connectome (N=419, rho=0.036)
    nodes_sparse, A_sparse, label_sparse = gen_mod.load_c_elegans_sparse()
    gt_sparse = bench64.floyd_warshall_node_deletion(A_sparse)
    md_sparse = evaluate_dataset([A_sparse], [gt_sparse], alpha_high, label_sparse, node_names=nodes_sparse)

    md_report = "\n\n".join([
        "# Calibrated Static vs. Density-Adaptive PageRank Results",
        f"- **Calibrated $\\alpha^*$ on High-Density Football Regime ($\\rho > 0.60$, $N={len(high_A)}$):** `{alpha_high:.2f}`",
        md_high,
        md_sparse,
    ]) + "\n"

    out_path = os.path.join(out_dir, "adaptive_vs._tuned_results.md")
    with open(out_path, "w") as f:
        f.write(md_report)
    print(f"\nSaved results to {out_path}")
