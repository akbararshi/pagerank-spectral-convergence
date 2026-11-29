import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("output", exist_ok=True)

# Classic clean IEEE / MATLAB styling matching your reference plot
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

# Clean, minimal team markers & labels positioned with plenty of breathing room
teams = [
    ("Morocco (0.15, 0.84)",   0.1545, (0.04, 0.78)),
    ("Argentina (0.42, 0.75)", 0.4182, (0.53, 0.75)),
    ("Barcelona (0.64, 0.56)", 0.6364, (0.68, 0.61)),
]

for label_txt, r_val, text_pos in teams:
    a_val = alpha_sigmoid(r_val, k=12)
    ax.scatter(r_val, a_val, color="#2ca02c", edgecolor="black", linewidth=0.7, zorder=5, s=42)
    ax.annotate(
        label_txt,
        xy=(r_val, a_val),
        xytext=text_pos,
        fontsize=8.5,
        color="#222222",
        arrowprops=dict(arrowstyle="->", lw=0.8, color="#444444")
    )

ax.set_xlim(0, 1)
ax.set_ylim(0.47, 0.89)
ax.set_xlabel(r"Normalized Edge Density ($\rho$)")
ax.set_ylabel(r"Adaptive Damping Factor $\alpha(\rho)$")
ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)

# Clean lower-left legend matching your reference figure
ax.legend(
    loc="lower left",
    frameon=True,
    facecolor="white",
    edgecolor="#cccccc",
    framealpha=0.95
)

plt.tight_layout()
pdf_path = os.path.join("output", "sigmoid_curve.pdf")


plt.savefig(pdf_path, format="pdf", bbox_inches="tight")

print(f"Saved {pdf_path}!")


