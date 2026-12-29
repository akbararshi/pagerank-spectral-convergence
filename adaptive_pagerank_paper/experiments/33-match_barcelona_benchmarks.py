import importlib.util
import json
import os
import warnings
import numpy as np
from scipy.stats import spearmanr, kendalltau, wilcoxon
from statsbombpy import sb
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

bench_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "64-match_football_benchmarks.py")
spec = importlib.util.spec_from_file_location("wc_benchmarks", bench_path)
wc_benchmarks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wc_benchmarks)


extract_team_passing_matrices = wc_benchmarks.extract_team_passing_matrices
floyd_warshall_node_deletion = wc_benchmarks.floyd_warshall_node_deletion
compute_ndcg_at_k = wc_benchmarks.compute_ndcg_at_k
compute_all_8_methods = wc_benchmarks.compute_all_8_methods

warnings.filterwarnings("ignore")


def evaluate_guardiola_barcelona_season(
    competition_id=11,
    season_name="2010/2011",
    output_path=os.path.join(ROOT_DIR, "output", "33-match_barcelona_results.json"),
    cache_path=os.path.join(ROOT_DIR, "output", "cached_barcelona_graphs.npz"),
):

    """
    Evaluates all 10 centrality and ablation methods on Pep Guardiola's FC Barcelona
    La Liga season (StatsBomb Open Data, competition_id=11) using the exact same
    per-90 filtering, Floyd-Warshall ground truth, and statistical metrics as the
    64-match World Cup benchmark.
    """
    comps = sb.competitions()
    target_season = comps[
        (comps["competition_id"] == competition_id)
        & (comps["season_name"] == season_name)
    ]
    if target_season.empty:
        raise ValueError(f"Season '{season_name}' not found under competition_id={competition_id}.")

    season_id = int(target_season.iloc[0]["season_id"])
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    match_ids = sorted(matches["match_id"].tolist())
    print(f"Loaded {len(match_ids)} FC Barcelona matches for {season_name} (season_id={season_id}).")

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
        if "Barcelona" not in team_graphs:
            continue

        gdata = team_graphs["Barcelona"]
        A = gdata["A"]
        gt_drops = floyd_warshall_node_deletion(A)
        if np.max(gt_drops) <= 0:
            continue

        cached_graphs[f"{mid}__Barcelona__A"] = A
        cached_graphs[f"{mid}__Barcelona__gt"] = gt_drops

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
            "team": "Barcelona",
            "num_players": int(A.shape[0]),
            "density": gdata["density"],
            "adaptive_alpha": alpha_sig,
            "metrics": metrics_per_method,
        })

        if idx % 10 == 0 or idx == len(match_ids):
            print(f"Processed {idx}/{len(match_ids)} Barcelona matches...")

    baseline_sp = np.array([r["metrics"]["Static PageRank (alpha=0.85)"]["spearman"] for r in records])
    summary = {}

    print(f"\n=== GUARDIOLA FC BARCELONA ({season_name}, N={len(records)} MATCHES) SUMMARY ===")
    for mname in method_names:
        t1 = np.array([r["metrics"][mname]["top1"] for r in records])
        p3 = np.array([r["metrics"][mname]["p3"] for r in records])
        nd3 = np.array([r["metrics"][mname]["ndcg3"] for r in records])
        sp = np.array([r["metrics"][mname]["spearman"] for r in records])
        kd = np.array([r["metrics"][mname]["kendall"] for r in records])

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
        print(f"{mname:38s} | {summary[mname]['summary_line']}")

    densities = [r["density"] for r in records]
    alphas = [r["adaptive_alpha"] for r in records]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(cache_path, **cached_graphs)

    payload = {
        "dataset_metadata": {
            "dataset": f"FC Barcelona La Liga {season_name} (StatsBomb Open Data)",
            "competition_id": competition_id,
            "season_id": season_id,
            "total_team_graphs": len(records),
            "observed_density_range": [round(min(densities), 3), round(max(densities), 3)],
            "observed_density_mean_std": f"{np.mean(densities):.3f} ± {np.std(densities, ddof=1):.3f}",
            "adaptive_alpha_range": [round(min(alphas), 3), round(max(alphas), 3)],
        },
        "barcelona_dense_corpus_results": summary,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved clean Barcelona dense-season results to {output_path}")
    
    from export_readable_tables import export_football_markdown
    md_path = os.path.join(ROOT_DIR, "output", "33-match_barcelona_results.md")
    export_football_markdown(output_path, md_path, "Guardiola FC Barcelona Season (N=33 Matches)")



if __name__ == "__main__":
    evaluate_guardiola_barcelona_season()