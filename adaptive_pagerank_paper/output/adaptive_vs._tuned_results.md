# Calibrated Static vs. Density-Adaptive PageRank Results

- **Calibrated $\alpha^*$ on High-Density Football Regime ($\rho > 0.60$, $N=21$):** `0.50`

### High-Density Football Graphs (rho > 0.60, In-Sample) ($N=21$)
- Density $\rho = 0.640 \pm 0.027$ (range $[0.609, 0.700]$) | Adaptive Damping $\alpha(\rho) = 0.557 \pm 0.014$ (range $[0.529, 0.574]$)

| Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\tau$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Tuned Static (alpha*=0.50, High-Fit) + Vol | 85.7 | 87.3 | 0.975 | 0.911 +/- 0.037 | 0.808 +/- 0.059 |
| **Density-Adaptive PageRank (Proposed)** | **85.7** | **87.3** | **0.973** | **0.907 +/- 0.039** | **0.802 +/- 0.063** |

- Wilcoxon $p$ (Proposed vs. Tuned Static): `0.1797`

### C. elegans Chemical Connectome (OpenWorm / Cook et al., Sparse Biological) ($N=1$)
- Density $\rho = 0.0359$ | Adaptive Damping $\alpha(\rho) = 0.8487$

| Method | Top-1 | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\tau$) | Top-3 Predicted |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Tuned Static (alpha*=0.50, High-Fit) + Vol | Yes | 66.7 | 0.894 | 0.715 | 0.549 | AVAR, AVAL, RIAR |
| **Density-Adaptive PageRank (Proposed)** | **Yes** | **66.7** | **0.941** | **0.785** | **0.623** | **AVAR, AVAL, PVCR** |
