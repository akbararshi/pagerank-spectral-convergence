import json
import os


def export_football_markdown(json_path, md_path, title):
    if not os.path.exists(json_path):
        return
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    meta = data.get("section_5A_metadata") or data.get("dataset_metadata", {})
    table_dict = data.get("table_1_overall_corpus_results") or data.get("barcelona_dense_corpus_results", {})

    lines = [
        f"# {title}\n",
        f"- **Total Team-Graphs:** `{meta.get('total_team_graphs')}`",
        f"- **Observed Density Range:** `{meta.get('observed_density_range')}` (Mean ± SD: `{meta.get('observed_density_mean_std')}`)",
        f"- **Adaptive α Range:** `{meta.get('adaptive_alpha_range')}`\n",
        "| Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ρ | Kendall τ | Wilcoxon p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for method, v in table_dict.items():
        p_str = "< 0.0001" if v["wilcoxon_p_vs_static85"] < 0.0001 else f"{v['wilcoxon_p_vs_static85']:.4f}"
        lines.append(
            f"| {method} | {v['top1_pct']:.1f}% | {v['p_at_3_pct']:.1f}% | "
            f"{v['ndcg_at_3']:.3f} | {v['spearman']} | {v['kendall']} | {p_str} |"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved readable Markdown table to {md_path}")


def export_scalability_markdown(
    json_path="output/convergence_scalability_tests.json",
    md_path="output/convergence_scalability_tests.md",
):
    if not os.path.exists(json_path):
        return
    with open(json_path, "r", encoding="utf-8") as f:
        scale = json.load(f)

    lines = [
        "# Synthetic Convergence & Runtime Scalability Results\n",
        "| Regime | Nodes (N) | Density (ρ) | Adaptive α | Std Iter | Adp Iter | Iter Change | Std Time (ms) | Adp Time (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in scale["summary"]:
        lines.append(
            f"| {row['regime'].capitalize()} | {row['n']} | {row['rho']:.3f} | {row['alpha']:.3f} | "
            f"{row['iter_std']:.1f} | {row['iter_adp']:.1f} | {row['iter_reduction']} | "
            f"{row['time_std_ms']:.2f} | {row['time_adp_ms']:.2f} |"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved readable Markdown table to {md_path}")
