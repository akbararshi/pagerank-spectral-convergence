import importlib.util
import numpy as np
from scipy.stats import wilcoxon
from scipy.stats import spearmanr
import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

import adaptive_pagerank as apr

bench_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "64-match_football_benchmarks.py")
spec = importlib.util.spec_from_file_location("bench64", bench_path)
bench64 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench64)


def load_matrices(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    for k in sorted(data.keys()):
        arr = data[k]
        if arr.ndim == 3 and arr.shape[1] == arr.shape[2]:
            return list(arr)
        if arr.ndim == 1 and arr.dtype == object and len(arr) > 0 and isinstance(arr[0], np.ndarray) and arr[0].ndim == 2:
            return list(arr)
    return [data[k] for k in sorted(data.keys()) if data[k].ndim == 2 and data[k].shape[0] == data[k].shape[1]]

def eval_linear_adaptive(A):
    n = A.shape[0]
    rho = np.count_nonzero(A) / (n * (n - 1))
    alpha_lin = max(0.50, min(0.85, 0.85 - 0.35 * rho))
    pi, _ = bench64.standard_pagerank(A, damping_coeff=alpha_lin)
    D = A.sum(axis=1)
    c = D * pi
    return c / np.sum(c), alpha_lin

def eval_sigmoid_adaptive(A):
    fn = getattr(apr, "density_adaptive_pagerank", None) or getattr(apr, "adaptive_pagerank", None)
    res = fn(A)
    c, alpha_sig = res if isinstance(res, tuple) else (res, None)
    c = np.asarray(c, dtype=float)
    return c / np.sum(c), float(alpha_sig)

def run_regime_stability(graphs, regime_name, n_trials=20, seed=42):
    rng = np.random.default_rng(seed)
    lin_dalpha, sig_dalpha = [], []
    lin_drift, sig_drift = [], []
    lin_top3_flip, sig_top3_flip = [], []
    lin_any_flip, sig_any_flip = [], []
    lin_rs, sig_rs = [], []


    for A in graphs:
        n = A.shape[0]
        c_lin0, a_lin0 = eval_linear_adaptive(A)
        c_sig0, a_sig0 = eval_sigmoid_adaptive(A)
        top3_lin0 = list(np.argsort(c_lin0)[::-1][:3])
        top3_sig0 = list(np.argsort(c_sig0)[::-1][:3])
        rank_lin0 = list(np.argsort(c_lin0)[::-1])
        rank_sig0 = list(np.argsort(c_sig0)[::-1])

        pos_edges = [(i, j) for i in range(n) for j in range(n) if i != j and A[i, j] > 0]
        zero_edges = [(i, j) for i in range(n) for j in range(n) if i != j and A[i, j] == 0]

        for _ in range(n_trials):
            A_pert = A.copy()
            # Toggle 2 minimal-weight edges near the noise threshold (tau_noise = 2.0)
            if len(pos_edges) > 15 and rng.random() < 0.5:
                # Drop 2 lowest-weight active edges
                sorted_pos = sorted(pos_edges, key=lambda e: A[e[0], e[1]])
                candidates = sorted_pos[:min(6, len(sorted_pos))]
                chosen = rng.choice(len(candidates), size=2, replace=False)
                for idx in chosen:
                    u, v = candidates[idx]
                    A_pert[u, v] = 0.0
            elif len(zero_edges) >= 2:
                # Add 2 minimal-threshold edges (weight = 2.0)
                chosen = rng.choice(len(zero_edges), size=2, replace=False)
                for idx in chosen:
                    u, v = zero_edges[idx]
                    A_pert[u, v] = 2.0

            c_lin1, a_lin1 = eval_linear_adaptive(A_pert)
            c_sig1, a_sig1 = eval_sigmoid_adaptive(A_pert)

            lin_dalpha.append(abs(a_lin1 - a_lin0))
            sig_dalpha.append(abs(a_sig1 - a_sig0))
            lin_drift.append(float(np.linalg.norm(c_lin1 - c_lin0, 1)))
            sig_drift.append(float(np.linalg.norm(c_sig1 - c_sig0, 1)))
            lin_top3_flip.append(100.0 if list(np.argsort(c_lin1)[::-1][:3]) != top3_lin0 else 0.0)
            sig_top3_flip.append(100.0 if list(np.argsort(c_sig1)[::-1][:3]) != top3_sig0 else 0.0)
            lin_any_flip.append(100.0 if list(np.argsort(c_lin1)[::-1]) != rank_lin0 else 0.0)
            sig_any_flip.append(100.0 if list(np.argsort(c_sig1)[::-1]) != rank_sig0 else 0.0)
            lin_rs.append(float(spearmanr(c_lin1, c_lin0)[0]))
            sig_rs.append(float(spearmanr(c_sig1, c_sig0)[0]))


    _, p_alpha = wilcoxon(np.array(lin_dalpha) - np.array(sig_dalpha))
    _, p_drift = wilcoxon(np.array(lin_drift) - np.array(sig_drift))
    _, p_rs = wilcoxon(np.array(sig_rs) - np.array(lin_rs))


    lines = [
        f"### {regime_name}",
        f"- **Mean |Delta alpha|:** Linear = `{np.mean(lin_dalpha):.5f}` vs. Sigmoid = `{np.mean(sig_dalpha):.5f}`",
        f"- **Mean L1 Score Drift:** Linear = `{np.mean(lin_drift):.5f}` vs. Sigmoid = `{np.mean(sig_drift):.5f}`",
        f"- **Top-3 Order Flip Rate:** Linear = `{np.mean(lin_top3_flip):5.2f}%` vs. Sigmoid = `{np.mean(sig_top3_flip):5.2f}%`",
        f"- **Full-Squad Rank Flip Rate:** Linear = `{np.mean(lin_any_flip):5.2f}%` vs. Sigmoid = `{np.mean(sig_any_flip):5.2f}%`",
        f"- **Mean Perturbed Spearman:** Linear = `{np.mean(lin_rs):.5f}` vs. Sigmoid = `{np.mean(sig_rs):.5f}`",
    ]
    out_block = "\n".join(lines)
    print("\n" + out_block)
    return out_block


if __name__ == "__main__":
    all_graphs = load_matrices(os.path.join(ROOT_DIR, "output", "cached_wc2022_graphs.npz")) + load_matrices(os.path.join(ROOT_DIR, "output", "cached_barcelona_graphs.npz"))
    
    sparse_mod = [A for A in all_graphs if (np.count_nonzero(A) / (A.shape[0] * (A.shape[0] - 1))) < 0.35]
    mid_dense = [A for A in all_graphs if 0.35 <= (np.count_nonzero(A) / (A.shape[0] * (A.shape[0] - 1))) <= 0.60]
    ultra_dense = [A for A in all_graphs if (np.count_nonzero(A) / (A.shape[0] * (A.shape[0] - 1))) > 0.60]

    md_blocks = [
        "# Boundary Stability & Perturbation Results\n",
        run_regime_stability(sparse_mod, "Low-Density Boundary Regime (rho < 0.35)"),
        run_regime_stability(mid_dense, "Moderate-Density Transition Regime (0.35 <= rho <= 0.60)"),
        run_regime_stability(ultra_dense, "High-Density Boundary Regime (rho > 0.60)"),
    ]

    out_dir = os.path.join(ROOT_DIR, "output")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "perturbation_results.md")
    with open(out_path, "w") as f:
        f.write("\n\n".join(md_blocks) + "\n")
    print(f"\nSaved perturbation results to {out_path}")
