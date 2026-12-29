# 2022 FIFA World Cup Corpus (64 Matches)

- **Total Team-Graphs:** `128`
- **Observed Density Range:** `[0.091, 0.618]` (Mean ± SD: `0.413 ± 0.106`)
- **Adaptive α Range:** `[0.568, 0.847]`

| Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ρ | Kendall τ | Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static PageRank (alpha=0.85) | 54.7% | 71.9% | 0.849 | 0.777 ± 0.168 | 0.651 ± 0.163 | 1.0000 |
| Lowered Static PageRank (alpha=0.60) | 57.8% | 72.7% | 0.870 | 0.777 ± 0.152 | 0.651 ± 0.152 | 0.8244 |
| Eigenvector Centrality | 68.0% | 76.6% | 0.888 | 0.822 ± 0.125 | 0.700 ± 0.137 | 0.0040 |
| Katz Centrality | 68.0% | 76.8% | 0.893 | 0.830 ± 0.113 | 0.707 ± 0.128 | 0.0004 |
| Weighted Betweenness | 73.4% | 80.5% | 0.943 | 0.871 ± 0.095 | 0.778 ± 0.121 | < 0.0001 |
| Static (0.85) + Volume (Ablation) | 70.3% | 83.1% | 0.939 | 0.886 ± 0.057 | 0.771 ± 0.085 | < 0.0001 |
| Linear Adaptive + Volume (Ablation) | 71.1% | 83.3% | 0.942 | 0.889 ± 0.053 | 0.775 ± 0.083 | < 0.0001 |
| Density-Adaptive (No Volume) | 54.7% | 71.9% | 0.849 | 0.775 ± 0.164 | 0.650 ± 0.160 | 0.1885 |
| Density-Adaptive PageRank (Proposed) | 71.1% | 83.3% | 0.943 | 0.888 ± 0.056 | 0.774 ± 0.085 | < 0.0001 |
