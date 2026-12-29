import json
import os
import time
import numpy as np
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from adaptive_pagerank import adaptive_pagerank
from standard_pagerank import standard_pagerank


def generate_weighted_directed_graph(n, target_density, rng, weight_low=1.0, weight_high=10.0):
    """
    Generates a synthetic weighted directed graph without self-loops with
    exact edge density rho = |E| / (N * (N - 1)) so small networks (e.g., N = 10)
    never degenerate into empty graphs.
    """
    max_edges = n * (n - 1)
    num_edges = max(1, int(round(target_density * max_edges)))

    off_diag_rows, off_diag_cols = np.where(~np.eye(n, dtype=bool))
    chosen_indices = rng.choice(max_edges, size=num_edges, replace=False)

    A = np.zeros((n, n), dtype=float)
    A[off_diag_rows[chosen_indices], off_diag_cols[chosen_indices]] = rng.uniform(
        weight_low, weight_high, size=num_edges
    )
    return A


def run_scalability_benchmark(
    node_sizes=(10, 50, 250, 1000, 2500, 5000),
    regimes=(("sparse", 0.05), ("dense", 0.65)),
    num_seeds=10,
    max_loops=200,
    vector_delta=1e-6,
    output_path=os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "output", "convergence_scalability_tests.json")
):
    """
    Benchmarks Standard PageRank (alpha = 0.85) vs. Density-Adaptive PageRank
    across network sizes (N = 10 to 5,000) and edge density regimes, saving
    clean terminal-aligned summary statistics to JSON.
    """
    # Warm up NumPy BLAS routines so the first timed trial is not skewed
    warmup_graph = generate_weighted_directed_graph(50, 0.50, np.random.default_rng(0))
    _ = standard_pagerank(
        warmup_graph, damping_coeff=0.85, max_loops=max_loops, vector_delta=vector_delta, return_metrics=True
    )
    _ = adaptive_pagerank(
        warmup_graph, max_loops=max_loops, vector_delta=vector_delta, return_metrics=True
    )

    summary_results = []

    for regime_name, target_density in regimes:
        for n in node_sizes:
            std_iters, adp_iters = [], []
            std_times_ms, adp_times_ms = [], []
            observed_densities, adaptive_alphas = [], []

            for seed in range(num_seeds):
                seed_offset = 0 if regime_name == "sparse" else 50000
                rng = np.random.default_rng(1000 * n + seed + seed_offset)
                A = generate_weighted_directed_graph(n, target_density, rng)
                obs_density = float(np.count_nonzero(A) / (n * (n - 1)))

                # 1. Standard PageRank (alpha = 0.85)
                t0 = time.perf_counter()
                _, _, s_iter = standard_pagerank(
                    A,
                    damping_coeff=0.85,
                    max_loops=max_loops,
                    vector_delta=vector_delta,
                    return_metrics=True,
                )
                s_ms = (time.perf_counter() - t0) * 1000.0

                # 2. Density-Adaptive PageRank
                t1 = time.perf_counter()
                _, adp_alpha, a_iter = adaptive_pagerank(
                    A,
                    max_loops=max_loops,
                    vector_delta=vector_delta,
                    return_metrics=True,
                )
                a_ms = (time.perf_counter() - t1) * 1000.0

                std_iters.append(s_iter)
                adp_iters.append(a_iter)
                std_times_ms.append(s_ms)
                adp_times_ms.append(a_ms)
                observed_densities.append(obs_density)
                adaptive_alphas.append(float(adp_alpha))

            mean_std_iter = float(np.mean(std_iters))
            mean_adp_iter = float(np.mean(adp_iters))
            iter_reduction_pct = float(((mean_std_iter - mean_adp_iter) / mean_std_iter) * 100.0)

            cell_summary = {
                "summary_line": (
                    f"[{regime_name.upper():6s} | N={n:4d}] "
                    f"rho={np.mean(observed_densities):.3f} | "
                    f"alpha={np.mean(adaptive_alphas):.3f} | "
                    f"Iter: Std={mean_std_iter:.1f} vs Adp={mean_adp_iter:.1f} ({iter_reduction_pct:+.1f}%) | "
                    f"Time: Std={np.mean(std_times_ms):.2f}ms vs Adp={np.mean(adp_times_ms):.2f}ms"
                ),
                "regime": regime_name,
                "n": int(n),
                "rho": round(float(np.mean(observed_densities)), 3),
                "alpha": round(float(np.mean(adaptive_alphas)), 3),
                "iter_std": round(mean_std_iter, 1),
                "iter_adp": round(mean_adp_iter, 1),
                "iter_reduction": f"{iter_reduction_pct:+.1f}%",
                "time_std_ms": round(float(np.mean(std_times_ms)), 2),
                "time_adp_ms": round(float(np.mean(adp_times_ms)), 2),
            }
            summary_results.append(cell_summary)
            print(cell_summary["summary_line"])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        "metadata": {
            "node_sizes": list(node_sizes),
            "regimes": [{"name": name, "target_density": d} for name, d in regimes],
            "num_seeds": num_seeds,
            "max_loops": max_loops,
            "vector_delta": vector_delta,
        },
        "summary": summary_results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved scalability results to {output_path}")

    from export_readable_tables import export_scalability_markdown
    md_path = os.path.join(os.path.dirname(output_path), "convergence_scalability_tests.md")
    export_scalability_markdown(output_path, md_path)



if __name__ == "__main__":
    run_scalability_benchmark()
