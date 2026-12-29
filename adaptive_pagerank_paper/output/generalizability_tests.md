## C. elegans Chemical Connectome (OpenWorm / Cook et al., Sparse Biological)
- **Nodes (N):** 419 | **Directed Edges:** 6283 | **Density ($\rho$):** 0.036 | **Adaptive $\alpha$:** 0.849
- **Ground-Truth Top-3 Hubs:** AVAR, AVAL, DD01

| Method | Top-1 | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\tau$) | Top-3 Predicted |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Static PageRank (alpha=0.85) | No | 0.0 | 0.051 | 0.328 | 0.248 | vBWML3, vBWMR3, dBWML3 |
| Lowered Static PageRank (alpha=0.60) | Yes | 66.7 | 0.800 | 0.405 | 0.298 | AVAR, AVAL, vBWMR3 |
| Eigenvector Centrality | Yes | 66.7 | 0.925 | 0.631 | 0.465 | AVAR, PVCR, AVAL |
| Katz Centrality | Yes | 66.7 | 0.941 | 0.712 | 0.536 | AVAR, AVAL, PVCR |
| Weighted Betweenness | No | 66.7 | 0.913 | 0.665 | 0.524 | AVAL, AVAR, PVCR |
| Weighted Closeness | No | 0.0 | 0.125 | 0.737 | 0.565 | vBWMR4, vBWML4, dBWML10 |
| Weighted LeaderRank | No | 33.3 | 0.298 | 0.574 | 0.423 | vBWML3, vBWMR3, AVAR |
| Static (0.85) + Outbound Volume | Yes | 66.7 | 0.941 | 0.784 | 0.623 | AVAR, AVAL, PVCR |
| Linear Adaptive + Outbound Volume | Yes | 66.7 | 0.941 | 0.789 | 0.627 | AVAR, AVAL, PVCR |
| Density-Adaptive (No Volume) | No | 0.0 | 0.051 | 0.329 | 0.249 | vBWML3, vBWMR3, dBWML3 |
| Raw Outbound Volume | Yes | 66.7 | 0.894 | 0.553 | 0.426 | AVAR, AVAL, RIAR |
| **Density-Adaptive PageRank (Proposed)** | **Yes** | **66.7** | **0.941** | **0.785** | **0.623** | **AVAR, AVAL, PVCR** |

## C. elegans Top-20 Synaptic Core (Dense Asymmetric Biological)
- **Nodes (N):** 20 | **Directed Edges:** 148 | **Density ($\rho$):** 0.389 | **Adaptive $\alpha$:** 0.777
- **Ground-Truth Top-3 Hubs:** PVCR, AVAR, AVAL

| Method | Top-1 | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\tau$) | Top-3 Predicted |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Static PageRank (alpha=0.85) | No | 100.0 | 0.928 | 0.698 | 0.593 | AVAR, PVCR, AVAL |
| Lowered Static PageRank (alpha=0.60) | No | 100.0 | 0.898 | 0.737 | 0.616 | AVAR, AVAL, PVCR |
| Eigenvector Centrality | Yes | 66.7 | 0.986 | 0.542 | 0.410 | PVCR, PVCL, AVAR |
| Katz Centrality | Yes | 66.7 | 0.986 | 0.671 | 0.547 | PVCR, PVCL, AVAR |
| Weighted Betweenness | Yes | 66.7 | 0.943 | 0.877 | 0.746 | PVCR, AVAL, AVER |
| Weighted Closeness | No | 66.7 | 0.922 | 0.546 | 0.410 | AVAR, PVCR, PVCL |
| Weighted LeaderRank | Yes | 100.0 | 1.000 | 0.684 | 0.581 | PVCR, AVAR, AVAL |
| Static (0.85) + Outbound Volume | Yes | 66.7 | 0.993 | 0.769 | 0.638 | PVCR, AVAR, PVCL |
| Linear Adaptive + Outbound Volume | Yes | 100.0 | 1.000 | 0.815 | 0.684 | PVCR, AVAR, AVAL |
| Density-Adaptive (No Volume) | No | 100.0 | 0.928 | 0.701 | 0.604 | AVAR, PVCR, AVAL |
| Raw Outbound Volume | Yes | 33.3 | 0.805 | 0.717 | 0.547 | PVCR, PVCL, RIAR |
| **Density-Adaptive PageRank (Proposed)** | **Yes** | **66.7** | **0.993** | **0.807** | **0.661** | **PVCR, AVAR, PVCL** |
