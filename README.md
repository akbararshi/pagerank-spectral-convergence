# Density-Adaptive PageRank

Official implementation and reproducability suite for **Density-Adaptive PageRank**. A low-overhead centrality ranking framework that dynamically scales the random-walk damping parameter using a sigmoid function of edge density, and then scales score by outbound volume. Experiments across 161 football graphs and the C. elegans connectome show that Density-Adaptive PageRank consistently proves to be a highly accurate centrality ranking method that can automatically adapts to different density regimes and requires extremely minimal manual tuning.

## Overview

Canonical PageRank applies a fixed teleportation constant (\(\alpha = 0.85\)) and normalizes outbound edge weights into row-stochastic transition probabilities, which causes two structural distortions in weighted directed networks:
1. **Cyclic Trapping in Dense Networks:** High damping factors amplify recurrent passing/signaling triangles in dense graphs (\(\rho > 0.50\)).
2. **Scale Invariance:** Row normalization discards node outbound interaction volume (\(D_{ii}\)).

Our framework resolves both issues zero-shot without ground-truth supervision:
\[\alpha(\rho) = \alpha_{\min} + \frac{\alpha_{\max} - \alpha_{\min}}{1 + \exp\big(k(\rho - \rho_0)\big)}, \qquad \mathbf{c} = \mathbf{d}_{\mathrm{out}} \odot \boldsymbol{\pi}\big(\alpha(\rho)\big)\]
with default hyperparameters \(\alpha_{\min} = 0.50\), \(\alpha_{\max} = 0.85\), \(\rho_0 = 0.50\), and \(k = 12\).

---

## Repository Structure

```text
adaptive_pagerank_paper/
├── adaptive_pagerank.py              # Core Density-Adaptive PageRank implementation
├── standard_pagerank.py              # Canonical weighted PageRank baseline
├── generate_plots.py                 # Generates multiple publication figures (.pdf)
├── reproduce.py                      # One-command master pipeline for all tables & figures
├── experiments/
│   ├── 64-match_football_benchmarks.py    # 2022 FIFA World Cup corpus extraction & benchmarks (prototype)
│   ├── 33-match_barcelona_benchmarks.py   # 2010/11 FC Barcelona corpus extraction & benchmarks (prototype)
│   ├── final_football_tables.py           # Final baseline & ablation tables for both football datasets. Includes additional baselines. (Tables II & III)
│   ├── run_generalizability_test.py       # Cross-domain C. elegans connectome validation (Tables IV & V)
│   ├── run_perturbation_test.py           # Edge-perturbation boundary stability tests (Table VI)
│   ├── adaptive_vs._tuned_damping.py      # High-density calibration vs. sparse transfer (Table VII)
│   ├── parameter_sensitivity.py           # Sigmoid parameter sensitivity tests
│   └── run_scalability_benchmarks.py      # Convergence & O(|E|) runtime scalability benchmarks
└── output/                           # Generated tables, metrics, cached graphs, and figures
    ├── *.md                          # Formatted Markdown result tables (Tables II–VII)
    ├── *.json                        # Raw unrounded evaluation metrics
    ├── *.npz                         # Cached adjacency matrices & node-deletion ground truths
    └── *.pdf                         # Publication-ready vector figures
```

---

## Installation

Clone the repository and install the required Python dependencies (`Python >= 3.9`):

```bash
git clone https://github.com<your-username>/<your-repo-name>.git
pip install -r requirements.txt
```


---

## Reproducing All Paper Results

To regenerate every Markdown table, raw metric log, and publication figure in `output/` in a single command:

```bash
python reproduce.py
```

By default, `reproduce.py` uses the pre-cached network matrices in `output/*.npz` (`~20–30 seconds` total runtime). If `cached_*.npz` files are absent, the benchmark scripts automatically fetch raw match event logs from [StatsBomb Open Data](https://github.com/hudl/open-data) and connectome edge lists from [OpenWorm](https://raw.githubusercontent.com/openworm/CElegansNeuroML/refs/heads/master/herm_full_edgelist.csv).

### Running Individual Experiments

You can also run any experiment standalone from the repository root:

```bash
PYTHONPATH=. python experiments/final_football_tables.py
PYTHONPATH=. python experiments/run_generalizability_test.py
PYTHONPATH=. python experiments/run_perturbation_test.py
PYTHONPATH=. python experiments/adaptive_vs._tuned_damping.py
PYTHONPATH=. python experiments/parameter_sensitivity.py
PYTHONPATH=. python experiments/run_scalability_benchmarks.py
python generate_plots.py
```

---

## Quick Usage

```python
import numpy as np
from adaptive_pagerank import adaptive_pagerank

# Weighted directed adjacency matrix A (A[i, j] = edge weight from i to j)
A = np.array([
    [0.0, 5.0, 2.0, 0.0],
    [4.0, 0.0, 6.0, 1.0],
    [3.0, 5.0, 0.0, 2.0],
    [0.0, 1.0, 1.0, 0.0],
])

scores, alpha_used, rho = adaptive_pagerank(A)
print(f"Density: {rho:.3f} | Adaptive alpha: {alpha_used:.3f} | Centrality: {scores}")
```

---

> **Note on Reproducibility:** Minor numerical differences (typically in the third decimal place) or variations in wall-clock runtime may occur across different operating systems, BLAS/NumPy linear algebra backends, and random seeds in stochastic perturbation/synthetic benchmarks. All qualitative trends, rankings, and statistical conclusions remain invariant.





