## Table II: 2022 FIFA World Cup (64 Matches, 128 Team Graphs)

| Centrality Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\tau$) | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static PageRank (alpha=0.85) | 54.7 | 71.9 | 0.847 | 0.777 +/- 0.168 | 0.651 +/- 0.163 | 1.0000 |
| Lowered Static PageRank (alpha=0.60) | 57.8 | 72.7 | 0.869 | 0.777 +/- 0.151 | 0.651 +/- 0.151 | 0.8243 |
| Eigenvector Centrality | 68.0 | 76.6 | 0.886 | 0.822 +/- 0.125 | 0.700 +/- 0.136 | 0.0040 |
| Katz Centrality | 68.0 | 76.8 | 0.891 | 0.830 +/- 0.113 | 0.707 +/- 0.128 | 0.0004 |
| Weighted Betweenness | 73.4 | 81.5 | 0.944 | 0.871 +/- 0.095 | 0.778 +/- 0.120 | < 0.0001 |
| Weighted Closeness | 48.4 | 72.9 | 0.840 | 0.799 +/- 0.152 | 0.669 +/- 0.149 | 0.0812 |
| Weighted LeaderRank | 62.5 | 76.8 | 0.897 | 0.817 +/- 0.121 | 0.692 +/- 0.132 | < 0.0001 |
| Raw Outbound Volume | 72.7 | 78.1 | 0.909 | 0.866 +/- 0.081 | 0.754 +/- 0.104 | < 0.0001 |
| Static (0.85) + Outbound Volume | 70.3 | 83.1 | 0.938 | 0.886 +/- 0.056 | 0.771 +/- 0.085 | < 0.0001 |
| Linear Adaptive + Outbound Volume | 71.1 | 83.3 | 0.941 | 0.889 +/- 0.053 | 0.775 +/- 0.083 | < 0.0001 |
| Density-Adaptive (No Volume) | 54.7 | 71.9 | 0.848 | 0.775 +/- 0.163 | 0.650 +/- 0.159 | 0.1885 |
| **Density-Adaptive PageRank (Proposed)** | **71.1** | **83.3** | **0.941** | **0.888 +/- 0.056** | **0.774 +/- 0.084** | **< 0.0001** |

## Table III: 2010/2011 FC Barcelona (33 High-Density Matches)

| Centrality Method | Top-1 (%) | P@3 (%) | NDCG@3 | Spearman ($r_s$) | Kendall ($\tau$) | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static PageRank (alpha=0.85) | 84.8 | 80.8 | 0.952 | 0.862 +/- 0.073 | 0.738 +/- 0.100 | 1.0000 |
| Lowered Static PageRank (alpha=0.60) | 84.8 | 80.8 | 0.954 | 0.874 +/- 0.068 | 0.755 +/- 0.088 | 0.0553 |
| Eigenvector Centrality | 87.9 | 74.7 | 0.937 | 0.847 +/- 0.062 | 0.714 +/- 0.086 | 0.0184 |
| Katz Centrality | 87.9 | 77.8 | 0.953 | 0.860 +/- 0.064 | 0.730 +/- 0.088 | 0.2958 |
| Weighted Betweenness | 78.8 | 74.7 | 0.913 | 0.783 +/- 0.155 | 0.689 +/- 0.164 | 0.0218 |
| Weighted Closeness | 78.8 | 81.8 | 0.946 | 0.859 +/- 0.068 | 0.731 +/- 0.091 | 0.8734 |
| Weighted LeaderRank | 84.8 | 81.8 | 0.960 | 0.864 +/- 0.071 | 0.739 +/- 0.094 | 0.3901 |
| Raw Outbound Volume | 78.8 | 81.8 | 0.955 | 0.891 +/- 0.054 | 0.779 +/- 0.072 | 0.0778 |
| Static (0.85) + Outbound Volume | 78.8 | 86.9 | 0.967 | 0.900 +/- 0.054 | 0.797 +/- 0.072 | 0.0001 |
| Linear Adaptive + Outbound Volume | 81.8 | 85.9 | 0.969 | 0.908 +/- 0.050 | 0.806 +/- 0.068 | 0.0003 |
| Density-Adaptive (No Volume) | 87.9 | 80.8 | 0.956 | 0.876 +/- 0.068 | 0.758 +/- 0.087 | 0.0397 |
| **Density-Adaptive PageRank (Proposed)** | **81.8** | **85.9** | **0.969** | **0.907 +/- 0.050** | **0.805 +/- 0.068** | **0.0003** |
