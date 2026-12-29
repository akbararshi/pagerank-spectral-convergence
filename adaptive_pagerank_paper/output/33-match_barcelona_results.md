# Guardiola FC Barcelona Season (N=33 Matches)

- **Total Team-Graphs:** `33`
- **Observed Density Range:** `[0.482, 0.7]` (Mean ± SD: `0.604 ± 0.056`)
- **Adaptive α Range:** `[0.529, 0.694]`

| Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ρ | Kendall τ | Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static PageRank (alpha=0.85) | 84.8% | 80.8% | 0.952 | 0.862 ± 0.074 | 0.738 ± 0.102 | 1.0000 |
| Lowered Static PageRank (alpha=0.60) | 84.8% | 80.8% | 0.954 | 0.874 ± 0.069 | 0.755 ± 0.089 | 0.0553 |
| Eigenvector Centrality | 87.9% | 74.7% | 0.937 | 0.847 ± 0.063 | 0.714 ± 0.087 | 0.0184 |
| Katz Centrality | 87.9% | 77.8% | 0.953 | 0.860 ± 0.065 | 0.730 ± 0.089 | 0.2958 |
| Weighted Betweenness | 78.8% | 77.8% | 0.929 | 0.783 ± 0.158 | 0.689 ± 0.166 | 0.0218 |
| Static (0.85) + Volume (Ablation) | 78.8% | 86.9% | 0.967 | 0.900 ± 0.055 | 0.797 ± 0.073 | 0.0001 |
| Linear Adaptive + Volume (Ablation) | 81.8% | 85.9% | 0.969 | 0.908 ± 0.051 | 0.806 ± 0.069 | 0.0003 |
| Density-Adaptive (No Volume) | 87.9% | 80.8% | 0.956 | 0.876 ± 0.069 | 0.758 ± 0.088 | 0.0396 |
| Density-Adaptive PageRank (Proposed) | 81.8% | 85.9% | 0.969 | 0.907 ± 0.051 | 0.805 ± 0.069 | 0.0003 |
