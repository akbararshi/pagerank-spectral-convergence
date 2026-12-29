import os
import time
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
os.makedirs(os.path.join(ROOT_DIR, "output"), exist_ok=True)


bench_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "64-match_football_benchmarks.py")
spec = importlib.util.spec_from_file_location("bench64", bench_path)
bench64 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench64)


def load_cached_graphs(npz_path):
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

def evaluate_grid(matrices, gts, rho0_vals, k_vals, alpha_min=0.50, alpha_max=0.85):
    sp_grid = np.zeros((len(rho0_vals), len(k_vals)))
    top1_grid = np.zeros((len(rho0_vals), len(k_vals)))
    iter_grid = np.zeros((len(rho0_vals), len(k_vals)))

    rhos = [float(np.count_nonzero(A > 0)) / (A.shape[0] * (A.shape[0] - 1)) for A in matrices]
    out_vols = [A.sum(axis=1) for A in matrices]
    gt_top1 = [int(np.argmax(gt)) for gt in gts]

    for i, r0 in enumerate(rho0_vals):
        for j, kv in enumerate(k_vals):
            sps, t1s, its = [], [], []
            for A, gt, rho, vol, g1 in zip(matrices, gts, rhos, out_vols, gt_top1):
                alpha = alpha_min + (alpha_max - alpha_min) / (1.0 + np.exp(kv * (rho - r0)))
                v, it_count = bench64.standard_pagerank(A, damping_coeff=float(alpha))
                scores = np.array(v, dtype=float) * vol

                rs, _ = spearmanr(scores, gt)
                sps.append(0.0 if np.isnan(rs) else float(rs))
                t1s.append(100.0 if int(np.argmax(scores)) == g1 else 0.0)
                its.append(it_count)

            sp_grid[i, j] = np.mean(sps)
            top1_grid[i, j] = np.mean(t1s)
            iter_grid[i, j] = np.mean(its)

    return sp_grid, top1_grid, iter_grid

def format_grid_markdown(title, rho0_vals, k_vals, sp_grid, top1_grid):
    lines = [
        f"## {title}",
        f"- **Spearman ($r_s$) Range Across All 25 Configs:** `[{np.min(sp_grid):.4f}, {np.max(sp_grid):.4f}]` (spread = `{np.max(sp_grid) - np.min(sp_grid):.4f}`)",
        f"- **Top-1 Accuracy Range Across All 25 Configs:** `[{np.min(top1_grid):.1f}%, {np.max(top1_grid):.1f}%]`\n",
        "### Mean Spearman ($r_s$) / Top-1 (%) Across $(\\rho_0, k)$",
        "| $\\rho_0 \\backslash k$ | " + " | ".join(f"$k = {kv}$" for kv in k_vals) + " |",
        "| :---: | " + " | ".join(":---:" for _ in k_vals) + " |",
    ]
    for i, r0 in enumerate(rho0_vals):
        row_cells = []
        for j, kv in enumerate(k_vals):
            cell = f"{sp_grid[i, j]:.3f} ({top1_grid[i, j]:.1f}%)"
            if np.isclose(r0, 0.50) and kv == 12:
                cell = f"**{cell}**"
            row_cells.append(cell)
        lines.append(f"| **{r0:.2f}** | " + " | ".join(row_cells) + " |")
    return "\n".join(lines) + "\n\n"

if __name__ == "__main__":
    t0 = time.time()
    wc_A, wc_gt = load_cached_graphs(os.path.join(ROOT_DIR,"output/cached_wc2022_graphs.npz"))
    barca_A, barca_gt = load_cached_graphs(os.path.join(ROOT_DIR,"output/cached_barcelona_graphs.npz"))

    rho0_vals = [0.40, 0.45, 0.50, 0.55, 0.60]
    k_vals = [8, 10, 12, 14, 16]

    wc_sp, wc_t1, _ = evaluate_grid(wc_A, wc_gt, rho0_vals, k_vals)
    b_sp, b_t1, _ = evaluate_grid(barca_A, barca_gt, rho0_vals, k_vals)

    # Asymptote bounds sweep: alpha_min and alpha_max
    amin_vals = [0.40, 0.45, 0.50, 0.55, 0.60]
    amax_vals = [0.75, 0.80, 0.85, 0.90, 0.95]

    bounds_lines = [
        "## Asymptote Bounds Sensitivity ($\\alpha_{\\min}$ and $\\alpha_{\\max}$ at $\\rho_0 = 0.50, k = 12$)\n",
        "| Varied Bound | Value | World Cup $r_s$ | World Cup Top-1 (%) | Barcelona $r_s$ | Barcelona Top-1 (%) | Barcelona Mean Iters |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    wc_amin_rs, b_amin_rs, b_amin_it = [], [], []
    for amin in amin_vals:
        w_s, w_t, _ = evaluate_grid(wc_A, wc_gt, [0.50], [12], alpha_min=amin, alpha_max=0.85)
        b_s, b_t, b_i = evaluate_grid(barca_A, barca_gt, [0.50], [12], alpha_min=amin, alpha_max=0.85)
        wc_amin_rs.append(w_s[0, 0])
        b_amin_rs.append(b_s[0, 0])
        b_amin_it.append(b_i[0, 0])
        val_str = f"**{amin:.2f} (Default)**" if np.isclose(amin, 0.50) else f"{amin:.2f}"
        bounds_lines.append(
            f"| $\\alpha_{{\\min}}$ ($\\alpha_{{\\max}}=0.85$) | {val_str} | {w_s[0,0]:.4f} | {w_t[0,0]:.1f}% | {b_s[0,0]:.4f} | {b_t[0,0]:.1f}% | {b_i[0,0]:.1f} |"
        )

    wc_amax_rs, b_amax_rs = [], []
    for amax in amax_vals:
        w_s, w_t, _ = evaluate_grid(wc_A, wc_gt, [0.50], [12], alpha_min=0.50, alpha_max=amax)
        b_s, b_t, b_i = evaluate_grid(barca_A, barca_gt, [0.50], [12], alpha_min=0.50, alpha_max=amax)
        wc_amax_rs.append(w_s[0, 0])
        b_amax_rs.append(b_s[0, 0])
        val_str = f"**{amax:.2f} (Default)**" if np.isclose(amax, 0.85) else f"{amax:.2f}"
        bounds_lines.append(
            f"| $\\alpha_{{\\max}}$ ($\\alpha_{{\\min}}=0.50$) | {val_str} | {w_s[0,0]:.4f} | {w_t[0,0]:.1f}% | {b_s[0,0]:.4f} | {b_t[0,0]:.1f}% | {b_i[0,0]:.1f} |"
        )

    md_report = (
        "# Hyperparameter Sensitivity Sweep ($\\rho_0, k, \\alpha_{\\min}, \\alpha_{\\max}$)\n\n"
        + format_grid_markdown("1. 2022 FIFA World Cup (128 Team Graphs)", rho0_vals, k_vals, wc_sp, wc_t1)
        + format_grid_markdown("2. 2010/11 FC Barcelona (33 Matches)", rho0_vals, k_vals, b_sp, b_t1)
        + "\n".join(bounds_lines) + "\n"
    )

    md_path = os.path.join(ROOT_DIR,"output", "parameter_sensitivity.md")
    with open(md_path, "w") as f:
        f.write(md_report)

    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})

    # Figure 1: 2-panel (rho_0, k) Sensitivity Heatmap (Vertical Single-Column)
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 4.4), dpi=300)
    for ax, title, grid, vmin, vmax in [
        (axes[0], "2022 World Cup (128 Graphs)", wc_sp, 0.875, 0.895),
        (axes[1], "2010/11 FC Barcelona (33 Matches)", b_sp, 0.895, 0.915),
    ]:
        im = ax.imshow(grid, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(k_vals)))
        ax.set_xticklabels(k_vals, fontsize=8)
        ax.set_yticks(range(len(rho0_vals)))
        ax.set_yticklabels([f"{r:.2f}" for r in rho0_vals], fontsize=8)
        ax.set_xlabel(r"Transition Steepness ($k$)", fontsize=8.5)
        ax.set_ylabel(r"Inflection Density ($\rho_0$)", fontsize=8.5)
        ax.set_title(title, fontsize=9)

        for i in range(len(rho0_vals)):
            for j in range(len(k_vals)):
                is_default = (np.isclose(rho0_vals[i], 0.50) and k_vals[j] == 12)
                ax.text(
                    j, i, f"{grid[i, j]:.3f}",
                    ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if is_default else "normal",
                    color="white" if grid[i, j] > (vmin + vmax) / 2 else "black",
                )
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label(r"Spearman ($r_s$)", fontsize=8)

        fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(ROOT_DIR, "output", "parameter_sensitivity_heatmap.pdf"), format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close("all")

    # Figure 2: 2-panel Asymptote Bounds (alpha_min & alpha_max) Sensitivity Plot
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 4.4), dpi=300)

    ax1 = axes[0]
    ax1.plot(amin_vals, b_amin_rs, "-o", markersize=4.5, linewidth=1.6, color="#1f77b4", label=r"FC Barcelona ($r_s$)")
    ax1.plot(amin_vals, wc_amin_rs, "--s", markersize=4.5, linewidth=1.6, color="#2ca02c", label=r"2022 World Cup ($r_s$)")
    ax1.axvline(0.50, linestyle=":", color="gray", linewidth=1.1, label=r"Canonical ($\alpha_{\min}=0.50, \alpha_{\max}=0.85$)")
    ax1.set_xticks(amin_vals)
    ax1.set_xlabel(r"Lower Asymptote ($\alpha_{\min}$, $\alpha_{\max}=0.85$)", fontsize=8.5)
    ax1.set_ylabel(r"Mean Spearman ($r_s$)", fontsize=8.5)
    ax1.set_ylim(0.875, 0.920)
    ax1.set_title(r"Lower Bound $\alpha_{\min}$ Sensitivity", fontsize=9)
    ax1.tick_params(labelsize=8)
    ax1.grid(True, linestyle=":", alpha=0.4)

    ax2 = axes[1]
    ax2.plot(amax_vals, b_amax_rs, "-o", markersize=4.5, linewidth=1.6, color="#1f77b4")
    ax2.plot(amax_vals, wc_amax_rs, "--s", markersize=4.5, linewidth=1.6, color="#2ca02c")
    ax2.axvline(0.85, linestyle=":", color="gray", linewidth=1.1)
    ax2.set_xticks(amax_vals)
    ax2.set_xlabel(r"Upper Asymptote ($\alpha_{\max}$, $\alpha_{\min}=0.50$)", fontsize=8.5)
    ax2.set_ylabel(r"Mean Spearman ($r_s$)", fontsize=8.5)
    ax2.set_ylim(0.875, 0.920)
    ax2.set_title(r"Upper Bound $\alpha_{\max}$ Sensitivity", fontsize=9)
    ax2.tick_params(labelsize=8)
    ax2.grid(True, linestyle=":", alpha=0.4)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=7.5,
        frameon=True,
        borderpad=0.35,
        columnspacing=0.8,
        handlelength=1.6,
    )

    fig.tight_layout(rect=[0, 0.11, 1, 1], pad=0.6)
    fig.savefig(os.path.join(ROOT_DIR, "output", "asymptote_bounds_sensitivity.pdf"), format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close("all")

    print("Done! Saved both PDFs to output/")

    md_out = []
    md_out.append("# Sigmoid Parameter Sensitivity Analysis\n")
    md_out.append("## 1. 2022 World Cup (128 Graphs)\n")
    md_out.append(format_grid_markdown("2022 World Cup (128 Graphs)", rho0_vals, k_vals, wc_sp, wc_t1))

    md_out.append("\n## 2. 2010/11 FC Barcelona (33 Matches)\n")
    md_out.append(format_grid_markdown("2010/11 FC Barcelona (33 Matches)", rho0_vals, k_vals, b_sp, b_t1))



    md_out.append("\n## 3. Lower Asymptote ($\\alpha_{\\min}$) Sweep ($\\alpha_{\\max}=0.85, \\rho_0=0.50, k=12$)\n")
    md_out.append("| $\\alpha_{\\min}$ | World Cup $r_s$ | Barcelona $r_s$ |")
    md_out.append("| :---: | :---: | :---: |")
    for val, w_r, b_r in zip(amin_vals, wc_amin_rs, b_amin_rs):
        tag = " **(Default)**" if np.isclose(val, 0.50) else ""
        md_out.append(f"| {val:.2f}{tag} | {w_r:.4f} | {b_r:.4f} |")

    md_out.append("\n## 4. Upper Asymptote ($\\alpha_{\\max}$) Sweep ($\\alpha_{\\min}=0.50, \\rho_0=0.50, k=12$)\n")
    md_out.append("| $\\alpha_{\\max}$ | World Cup $r_s$ | Barcelona $r_s$ |")
    md_out.append("| :---: | :---: | :---: |")
    for val, w_r, b_r in zip(amax_vals, wc_amax_rs, b_amax_rs):
        tag = " **(Default)**" if np.isclose(val, 0.85) else ""
        md_out.append(f"| {val:.2f}{tag} | {w_r:.4f} | {b_r:.4f} |")

    report_text = "\n".join(md_out) + "\n"
    md_path = os.path.join(ROOT_DIR, "output", "parameter_sensitivity.md")
    with open(md_path, "w") as f:
        f.write(report_text)

    print(report_text)
    print("Saved Markdown report and PDF plots to output/parameter_sensitivity.md")

    


   

