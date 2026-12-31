import os
import numpy as np
import matplotlib.pyplot as plt
import json

def convergence_scalability_curves():
    """
    Generates convergence and runtime scalability curves for
    Standard PageRank vs. Density-Adaptive PageRank from JSON results.
    Saves the figure as 'output/convergence_scalability_curves.pdf'.
    """
    os.makedirs("output", exist_ok=True)

    with open("output/convergence_scalability_tests.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data["summary"]
    regimes = [("sparse", "Sparse ($\\rho = 0.05$)"), ("dense", "Dense ($\\rho = 0.65$)")]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

    fig, axes = plt.subplots(2, 1, figsize=(3.8, 5.4), dpi=300)

    styles = {
        ("sparse", "adp"): {"color": "#1f77b4", "ls": "-",  "marker": "s", "markersize": 4.5, "label": r"Adaptive $\alpha(\rho)$ - Sparse"},
        ("sparse", "std"): {"color": "#ff7f0e", "ls": "--", "marker": "o", "markersize": 3.5, "label": r"Standard ($\alpha=0.85$) - Sparse"},
        ("dense",  "std"): {"color": "#d62728", "ls": "--", "marker": "^", "markersize": 4.0, "label": r"Standard ($\alpha=0.85$) - Dense"},
        ("dense",  "adp"): {"color": "#2ca02c", "ls": "-",  "marker": "D", "markersize": 4.0, "label": r"Adaptive $\alpha(\rho)$ - Dense"},
    }

    for regime_key, _ in regimes:
        rows = sorted([r for r in summary if r["regime"] == regime_key], key=lambda x: x["n"])
        n_vals = [r["n"] for r in rows]

        # Panel (a): Iterations to Convergence
        axes[0].plot(n_vals, [r["iter_adp"] for r in rows], linewidth=1.6, **styles[(regime_key, "adp")])
        axes[0].plot(n_vals, [r["iter_std"] for r in rows], linewidth=1.4, **styles[(regime_key, "std")])

        # Panel (b): Wall-Clock Runtime (ms)
        axes[1].plot(n_vals, [r["time_adp_ms"] for r in rows], linewidth=1.6, **styles[(regime_key, "adp")])
        axes[1].plot(n_vals, [r["time_std_ms"] for r in rows], linewidth=1.4, **styles[(regime_key, "std")])

    # Configure Panel (a): Iterations
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"Number of Nodes ($N$)", fontsize=8.5)
    axes[0].set_ylabel("Mean Iterations to Convergence", fontsize=8.5)
    axes[0].set_title("(a) Power-Iteration Convergence Speed", fontsize=9)
    axes[0].tick_params(labelsize=8)
    axes[0].grid(True, which="both", linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", fontsize=6.5, frameon=True, borderpad=0.3, labelspacing=0.25)

    # Configure Panel (b): Runtime
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"Number of Nodes ($N$)", fontsize=8.5)
    axes[1].set_ylabel("Mean Wall-Clock Runtime (ms)", fontsize=8.5)
    axes[1].set_title("(b) Computational Runtime Scaling", fontsize=9)
    axes[1].tick_params(labelsize=8)
    axes[1].grid(True, which="both", linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left", fontsize=6.5, frameon=True, borderpad=0.3, labelspacing=0.25)

    fig.tight_layout(pad=0.7)


    plt.tight_layout()
    plt.savefig("output/convergence_scalability_curves.pdf", bbox_inches="tight")
    plt.savefig("output/convergence_scalability_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved output/convergence_scalability_curves.pdf")


def generate_sigmoid():
    """
    Generates a sigmoid curve for the adaptive damping factor as a function of graph density.
    Saves the plot as a PDF in the 'output' directory.
    """
    os.makedirs("output", exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

    def alpha_sigmoid(rho, k, rho_0=0.50, a_min=0.50, a_max=0.85):
        return a_min + (a_max - a_min) / (1.0 + np.exp(k * (rho - rho_0)))

    rho = np.linspace(0, 1, 500)

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)

    # Subtle shaded active transition band [0.25, 0.75]
    ax.axvspan(0.25, 0.75, color="#1f77b4", alpha=0.07, label=r"Active Band $[\rho_0 \pm \Delta\rho]$ (90% Shift)")
    ax.axvline(0.50, color="#7f7f7f", linestyle=":", linewidth=1.0)

    # Curves in the exact classic palette (orange, blue, red)
    ax.plot(rho, alpha_sigmoid(rho, k=4),  linestyle="--", color="#ff7f0e", linewidth=1.5, label=r"Under-Steep ($k = 4$)")
    ax.plot(rho, alpha_sigmoid(rho, k=12), linestyle="-",  color="#1f77b4", linewidth=2.2, label=r"Analytical Default ($k = 12$)")
    ax.plot(rho, alpha_sigmoid(rho, k=30), linestyle="-.", color="#d62728", linewidth=1.5, label=r"Near-Step ($k = 30$)")

    

    ax.set_xlim(0, 1)
    ax.set_ylim(0.47, 0.89)
    ax.set_xlabel(r"Normalized Edge Density ($\rho$)")
    ax.set_ylabel(r"Adaptive Damping Factor $\alpha(\rho)$")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)

    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95
    )

    plt.tight_layout()
    pdf_path = os.path.join("output", "sigmoid_curve.pdf")
    plt.savefig("output/sigmoid_curve.png", bbox_inches="tight")


    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")

    print(f"Saved {pdf_path}!")

def plot_sigmoid_vs_linear_damping(out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)

    # Parameters matching Section IV
    alpha_min = 0.50
    alpha_max = 0.85
    rho_0 = 0.50
    k = 12.0

    rho = np.linspace(0.0, 1.0, 500)

    # 1. Proposed Sigmoid Governor
    alpha_sig = alpha_min + (alpha_max - alpha_min) / (1.0 + np.exp(k * (rho - rho_0)))

    # 2. Linear Adaptive Baseline
    alpha_lin = alpha_max - (alpha_max - alpha_min) * rho

    # 3. Static Canonical Baseline
    alpha_stat = np.full_like(rho, alpha_max)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
    })

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=300)

    # Shaded empirical dataset regions (Mean +/- 1 SD)
    ax.axvspan(0.413 - 0.106, 0.413 + 0.106, color="#2b7bba", alpha=0.11,
               label=r"2022 World Cup ($\bar{\rho} = 0.413 \pm 0.106$)")
    ax.axvspan(0.604 - 0.056, 0.604 + 0.056, color="#d95f02", alpha=0.13,
               label=r"2010/11 FC Barcelona ($\bar{\rho} = 0.604 \pm 0.056$)")

    # Vertical inflection reference line
    ax.axvline(0.50, linestyle=":", color="#555555", linewidth=1.0)

    # Plot damping curves
    ax.plot(rho, alpha_stat, linestyle=":", color="gray", linewidth=1.4,
            label=r"Static PageRank ($\alpha = 0.85$)")
    ax.plot(rho, alpha_lin, linestyle="--", color="#ff7f0e", linewidth=1.8,
            label=r"Linear Adaptive $\alpha_{\mathrm{lin}}(\rho)$")
    ax.plot(rho, alpha_sig, linestyle="-", color="#1f77b4", linewidth=2.2,
            label=r"Proposed Sigmoid $\alpha(\rho)$ ($\rho_0=0.50, k=12$)")

    # Compact annotations matching reference style
    ax.scatter([0.50], [0.675], color="#2ca02c", edgecolor="black", linewidth=0.6, zorder=5, s=32)
    ax.annotate(r"Inflection ($0.50, 0.675$)",
                xy=(0.50, 0.675), xytext=(0.57, 0.72),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#222222"),
                fontsize=8)

    ax.annotate("Premature damping decay\nin sparse regime",
                xy=(0.18, 0.787), xytext=(0.03, 0.685),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#b35806"),
                fontsize=8, color="#7f3b08")

    ax.set_xlabel(r"Normalized Edge Density ($\rho$)")
    ax.set_ylabel(r"Adaptive Damping Factor $\alpha(\rho)$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.475, 0.885)
    ax.tick_params(direction="in", top=True, right=True)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, borderpad=0.35, labelspacing=0.3)

    plt.tight_layout()
    out_base = os.path.join(out_dir, "sigmoid_vs._linear_damping")
    plt.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.pdf and {out_base}.png")


if __name__ == "__main__":
    convergence_scalability_curves()
    generate_sigmoid()
    plot_sigmoid_vs_linear_damping()

