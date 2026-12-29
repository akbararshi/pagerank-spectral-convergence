import json
import os
import warnings
import numpy as np
import networkx as nx
from scipy.stats import spearmanr, kendalltau, wilcoxon
from statsbombpy import sb
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from adaptive_pagerank import adaptive_pagerank
from standard_pagerank import standard_pagerank

warnings.filterwarnings("ignore")

def extract_team_passing_matrices(match_id, min_rate=2.0):
    """
    Extracts Starting-XI (N = 11) thresholded weighted directed passing matrices A
    following the exact Section IV formulation: A_norm = (P_raw / T) * 90,
    retaining links with A_norm >= 2.0, where T is total active match duration.
    """
    events = sb.events(match_id=match_id)

    # Exclude penalty shootouts (period == 5) when computing active play duration T
    reg_events = events[events["period"] <= 4] if "period" in events.columns else events
    has_extra_time = (reg_events["period"] > 2).any() if "period" in reg_events.columns else False
    match_duration_T = float(reg_events["minute"].max()) if not reg_events.empty else 90.0
    match_duration_T = max(match_duration_T, 120.0 if has_extra_time else 90.0)

    # Extract Starting XI (N = 11) per team from Starting XI tactical lineup events
    starting_xi = {}
    xi_events = reg_events[reg_events["type"] == "Starting XI"]
    for _, row in xi_events.iterrows():
        tname = row["team"]
        lineup = row.get("tactics", {}).get("lineup", [])
        starting_xi[tname] = sorted([p["player"]["name"] for p in lineup])

    # Filter successful open-play passes between Starting XI players (periods 1-4)
    passes = reg_events[
        (reg_events["type"] == "Pass")
        & (reg_events["pass_outcome"].isna())
        & (reg_events["pass_recipient"].notna())
    ]

    team_graphs = {}
    for team_name, team_passes in passes.groupby("team"):
        active_players = starting_xi.get(team_name, [])
        n = len(active_players)
        if n != 11:
            continue

        idx_map = {p: i for i, p in enumerate(active_players)}
        P_raw = np.zeros((n, n), dtype=float)

        for _, row in team_passes.iterrows():
            u, v = row["player"], row["pass_recipient"]
            if u in idx_map and v in idx_map and u != v:
                P_raw[idx_map[u], idx_map[v]] += 1.0

        # Exact Section IV formula: A_norm = (A_ij / T) * 90, keep A_norm >= 2.0
        A_norm = (P_raw / match_duration_T) * 90.0
        A = np.where(A_norm >= min_rate, P_raw, 0.0)

        if np.count_nonzero(A) > 0:
            rho = float(np.count_nonzero(A) / (n * (n - 1)))
            team_graphs[team_name] = {
                "players": active_players,
                "A": A,
                "density": rho,
                "match_duration_T": match_duration_T,
            }

    return team_graphs



def floyd_warshall_node_deletion(A):
    """
    Ground-truth structural criticality: single node-deletion global efficiency drop
    Delta E_i = (E(G) - E(G \\ {i})) / E(G) with shortest-path cost d_ij = 1 / A_ij.
    """
    def global_efficiency(M):
        size = M.shape[0]
        if size <= 1:
            return 0.0
        dist = np.full((size, size), np.inf)
        np.fill_diagonal(dist, 0.0)
        nz = M > 0
        dist[nz] = 1.0 / M[nz]

        for k in range(size):
            dist = np.minimum(dist, dist[:, np.newaxis, k] + dist[k, np.newaxis, :])

        mask = (~np.eye(size, dtype=bool)) & (dist < np.inf) & (dist > 0)
        if not np.any(mask):
            return 0.0
        return float(np.sum(1.0 / dist[mask]) / (size * (size - 1)))

    base_eff = global_efficiency(A)
    if base_eff <= 0:
        return np.zeros(A.shape[0], dtype=float)

    n = A.shape[0]
    drops = np.zeros(n, dtype=float)
    for idx in range(n):
        sub = np.delete(np.delete(A, idx, axis=0), idx, axis=1)
        drops[idx] = max(0.0, (base_eff - global_efficiency(sub)) / base_eff)
    return drops


def compute_ndcg_at_k(pred_scores, true_relevance, k=3):
    """
    Computes Normalized Discounted Cumulative Gain at rank k (NDCG@k)
    against continuous ground-truth node-deletion efficiency drops Delta E_i.
    """
    k_eff = min(k, len(true_relevance))
    pred_order = np.argsort(-pred_scores)[:k_eff]
    ideal_order = np.argsort(-true_relevance)[:k_eff]

    discounts = np.log2(np.arange(2, k_eff + 2))
    dcg = float(np.sum(true_relevance[pred_order] / discounts))
    idcg = float(np.sum(true_relevance[ideal_order] / discounts))
    return (dcg / idcg) if idcg > 0 else 0.0


def compute_all_8_methods(A):
    """
    Computes centrality score vectors for all 8 baselines, ablations, and the
    proposed Density-Adaptive PageRank on identical filtered adjacency matrix A.
    """
    n = A.shape[0]
    out_degree = np.sum(A, axis=1)
    rho = np.count_nonzero(A) / (n * (n - 1)) if n > 1 else 0.0

    # 1. Static PageRank (alpha = 0.85)
    v_static_85, _ = standard_pagerank(A, damping_coeff=0.85)
    v_static_85 = np.array(v_static_85, dtype=float)

    # 2. Lowered Static PageRank (alpha = 0.60)
    v_static_60, _ = standard_pagerank(A, damping_coeff=0.60)
    v_static_60 = np.array(v_static_60, dtype=float)

    # 3. Eigenvector Centrality (dominant left eigenvector via power iteration)
    eig_vals = np.linalg.eigvals(A.T)
    lambda_max = float(np.max(np.abs(eig_vals)))
    v_eig = np.ones(n, dtype=float) / n
    if lambda_max > 0:
        for _ in range(500):
            v_next = A.T @ v_eig
            norm = np.linalg.norm(v_next, 1)
            if norm == 0:
                break
            v_next /= norm
            if np.linalg.norm(v_next - v_eig, 1) < 1e-6:
                v_eig = v_next
                break
            v_eig = v_next

    # 4. Katz Centrality (beta = 0.85 / lambda_max < 1 / lambda_max)
    beta = 0.85 / lambda_max if lambda_max > 0 else 0.01
    v_katz = np.linalg.solve(np.eye(n) - beta * A.T, np.ones(n))

    # 5. Weighted Betweenness Centrality (edge length = 1 / A_ij)
    G = nx.DiGraph()
    for i in range(n):
        G.add_node(i)
        for j in range(n):
            if A[i, j] > 0:
                G.add_edge(i, j, distance=1.0 / A[i, j])
    bc_dict = nx.betweenness_centrality(G, weight="distance", normalized=True)
    v_betweenness = np.array([bc_dict[i] for i in range(n)], dtype=float)

    # 6. Ablation: Static PageRank (alpha = 0.85) + Outbound Volume Weighting (D_ii)
    w_static_vol = v_static_85 * out_degree
    w_static_vol = w_static_vol / np.sum(w_static_vol) if np.sum(w_static_vol) > 0 else v_static_85

    # 7. Ablation: Linear Adaptive Damping (alpha_lin = 0.85 - 0.35 * rho) + Outbound Weighting
    alpha_lin = max(0.50, min(0.85, 0.85 - 0.35 * rho))
    v_lin, _ = standard_pagerank(A, damping_coeff=alpha_lin)
    w_lin_vol = np.array(v_lin, dtype=float) * out_degree
    w_lin_vol = w_lin_vol / np.sum(w_lin_vol) if np.sum(w_lin_vol) > 0 else np.array(v_lin, dtype=float)

     # 7b. Ablation: Sigmoid Adaptive Damping ONLY (without outbound volume weighting)
    _, alpha_sig = adaptive_pagerank(A)
    v_sig, _ = standard_pagerank(A, damping_coeff=alpha_sig)
    v_sig = np.array(v_sig, dtype=float)



    # 8. Proposed: Density-Adaptive PageRank (Sigmoid alpha(rho) + Outbound Weighting)
    w_proposed, alpha_sig = adaptive_pagerank(A)
    w_proposed = np.array(w_proposed, dtype=float)

    return {
        "Static PageRank (alpha=0.85)": v_static_85,
        "Lowered Static PageRank (alpha=0.60)": v_static_60,
        "Eigenvector Centrality": v_eig,
        "Katz Centrality": v_katz,
        "Weighted Betweenness": v_betweenness,
        "Static (0.85) + Volume (Ablation)": w_static_vol,
        "Linear Adaptive + Volume (Ablation)": w_lin_vol,
        "Density-Adaptive (No Volume)": v_sig,
        "Density-Adaptive PageRank (Proposed)": w_proposed,
    }, float(alpha_sig)


def evaluate_64_match_corpus(
    competition_id=43,
    season_id=106,
    density_split=0.35,
    output_path=os.path.join(ROOT_DIR, "output", "64-match_football_results.json"),
    cache_path=os.path.join(ROOT_DIR, "output", "cached_wc2022_graphs.npz"),
):

    """
    Runs Section V-A aggregate evaluation across all 64 matches (128 team-graphs)
    of the 2022 FIFA World Cup and formats Section V-A results cleanly into
    'output/64-match_football_results.json' (while caching raw matrices in .npz
    for fast Section V-D sensitivity sweeps).
    """
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    match_ids = sorted(matches["match_id"].tolist())
    print(f"Loaded {len(match_ids)} matches from StatsBomb (comp={competition_id}, season={season_id}).")

    method_names = [
        "Static PageRank (alpha=0.85)",
        "Lowered Static PageRank (alpha=0.60)",
        "Eigenvector Centrality",
        "Katz Centrality",
        "Weighted Betweenness",
        "Static (0.85) + Volume (Ablation)",
        "Linear Adaptive + Volume (Ablation)",
        "Density-Adaptive (No Volume)",
        "Density-Adaptive PageRank (Proposed)",
    ]

    records = []
    cached_graphs = {}

    for idx, mid in enumerate(match_ids, start=1):
        team_graphs = extract_team_passing_matrices(mid)
        for team_name, gdata in team_graphs.items():
            A = gdata["A"]
            gt_drops = floyd_warshall_node_deletion(A)
            if np.max(gt_drops) <= 0:
                continue

            graph_key = f"{mid}__{team_name}"
            cached_graphs[f"{graph_key}__A"] = A
            cached_graphs[f"{graph_key}__gt"] = gt_drops

            gt_order = np.argsort(-gt_drops)
            gt_top1 = int(gt_order[0])
            gt_top3 = set(gt_order[:3].tolist())

            scores_dict, alpha_sig = compute_all_8_methods(A)
            metrics_per_method = {}

            for mname, scores in scores_dict.items():
                pred_order = np.argsort(-scores)
                top1_hit = 1.0 if int(pred_order[0]) == gt_top1 else 0.0
                p_at_3 = len(set(pred_order[:3].tolist()) & gt_top3) / 3.0
                ndcg_3 = compute_ndcg_at_k(scores, gt_drops, k=3)
                sp_rho, _ = spearmanr(scores, gt_drops)
                kd_tau, _ = kendalltau(scores, gt_drops)

                metrics_per_method[mname] = {
                    "top1": top1_hit,
                    "p3": float(p_at_3),
                    "ndcg3": float(ndcg_3),
                    "spearman": float(0.0 if np.isnan(sp_rho) else sp_rho),
                    "kendall": float(0.0 if np.isnan(kd_tau) else kd_tau),
                }

            records.append({
                "match_id": int(mid),
                "team": team_name,
                "num_players": int(A.shape[0]),
                "density": gdata["density"],
                "regime": "dense" if gdata["density"] >= density_split else "sparse",
                "adaptive_alpha": alpha_sig,
                "metrics": metrics_per_method,
            })

        if idx % 16 == 0 or idx == len(match_ids):
            print(f"Processed {idx}/{len(match_ids)} matches ({len(records)} team-graphs)...")

    def summarize_subset(subset):
        baseline_sp = np.array([r["metrics"]["Static PageRank (alpha=0.85)"]["spearman"] for r in subset])
        summary = {}
        for mname in method_names:
            t1 = np.array([r["metrics"][mname]["top1"] for r in subset])
            p3 = np.array([r["metrics"][mname]["p3"] for r in subset])
            nd3 = np.array([r["metrics"][mname]["ndcg3"] for r in subset])
            sp = np.array([r["metrics"][mname]["spearman"] for r in subset])
            kd = np.array([r["metrics"][mname]["kendall"] for r in subset])

            if mname == "Static PageRank (alpha=0.85)" or np.allclose(sp, baseline_sp):
                p_val = 1.0
            else:
                try:
                    _, p_val = wilcoxon(sp, baseline_sp, zero_method="wilcox")
                except ValueError:
                    p_val = 1.0

            sp_mean, sp_std = float(np.mean(sp)), float(np.std(sp, ddof=1))
            kd_mean, kd_std = float(np.mean(kd)), float(np.std(kd, ddof=1))

            summary[mname] = {
                "summary_line": (
                    f"Top-1: {np.mean(t1)*100:5.1f}% | P@3: {np.mean(p3)*100:5.1f}% | "
                    f"NDCG@3: {np.mean(nd3):.3f} | Spearman: {sp_mean:.3f} ± {sp_std:.3f} | "
                    f"Kendall: {kd_mean:.3f} | p={p_val:.4f}"
                ),
                "top1_pct": round(float(np.mean(t1) * 100.0), 1),
                "p_at_3_pct": round(float(np.mean(p3) * 100.0), 1),
                "ndcg_at_3": round(float(np.mean(nd3)), 3),
                "spearman": f"{sp_mean:.3f} ± {sp_std:.3f}",
                "kendall": f"{kd_mean:.3f} ± {kd_std:.3f}",
                "wilcoxon_p_vs_static85": round(float(p_val), 5),
            }
        return summary

    sparse_subset = [r for r in records if r["regime"] == "sparse"]
    dense_subset = [r for r in records if r["regime"] == "dense"]
    densities = [r["density"] for r in records]
    alphas = [r["adaptive_alpha"] for r in records]

    overall_summary = summarize_subset(records)
    sparse_summary = summarize_subset(sparse_subset)
    dense_summary = summarize_subset(dense_subset)

    print("\n=== SECTION V-A: OVERALL 64-MATCH CORPUS SUMMARY ===")
    for mname, vals in overall_summary.items():
        print(f"{mname:38s} | {vals['summary_line']}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(cache_path, **cached_graphs)

    payload = {
        "section_5A_metadata": {
            "dataset": "2022 FIFA World Cup (StatsBomb Open Data)",
            "total_matches": len(match_ids),
            "total_team_graphs": len(records),
            "sparse_graphs_count": len(sparse_subset),
            "dense_graphs_count": len(dense_subset),
            "density_split_threshold": density_split,
            "observed_density_range": [round(min(densities), 3), round(max(densities), 3)],
            "observed_density_mean_std": f"{np.mean(densities):.3f} ± {np.std(densities, ddof=1):.3f}",
            "adaptive_alpha_range": [round(min(alphas), 3), round(max(alphas), 3)],
        },
        "table_1_overall_corpus_results": overall_summary,
        "table_2_sparse_regime_results": sparse_summary,
        "table_2_dense_regime_results": dense_summary,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved clean Section V-A results to {output_path}")
    print(f"Cached raw matrices for fast Section V-D sensitivity sweeps at {cache_path}")

    from export_readable_tables import export_football_markdown
    md_path = os.path.join(ROOT_DIR, "output", "64-match_football_results.md")
    export_football_markdown(output_path, md_path, "2022 FIFA World Cup Corpus (64 Matches)")




if __name__ == "__main__":
    evaluate_64_match_corpus()
