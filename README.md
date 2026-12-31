# Density-Adaptive PageRank

Official implementation and reproducability suite for **Density-Adaptive PageRank**. A low-overhead centrality ranking framework that dynamically scales the random-walk damping parameter using a sigmoid function of edge density, and then scales score by outbound volume. Experiments across 161 football graphs and the C. elegans connectome show that Density-Adaptive PageRank consistently proves to be a highly accurate centrality ranking method that automatically adapts to different density regimes and requires extremely minimal manual tuning. 

## Overview

Standard PageRank applies a fixed teleportation constant ($\alpha=0.85$) and normalizes outbound edge weights into row-stochastic transition probabilities, which causes two structural distortions in weighted directed networks:
1. **Cyclic Trapping in Dense Networks:** High damping factors amplify recurrent passing/signaling triangles in dense graphs.
2. **Scale Invariance:** Row normalization discards node outbound interaction volume.

Our framework works in two steps that are equally important for optimal ranking performance:
- **Computing the adaptive damping parameter and running the random-walk simulation**
- **Scaling each random-walk score by the node's outbound volume**


We use the following sigmoid equation to compute the adaptive damping parameter for our random-walk simulation:

$\alpha(\rho; \theta)$ = $\alpha_\text{min} + \frac{\alpha_\text{max}-\alpha_\text{min}}{1+e^{k(\rho-\rho_0)}}$

The analytically derived parameters for the equation are:
$\alpha_\text{min}=0.50$,
$\alpha_\text{max}=0.85$,
$k=12$,
$\rho_0=0.50$.

<img width="1925" height="1235" alt="sigmoid_curve" src="https://github.com/user-attachments/assets/6b3b8a8a-35fc-4e6d-a00b-1a64bd7119d3" />


After the random-walk score is calculated, we scale each node's score by its outbound volume using the following formula:

$w_i = v_iD_{ii}$

where $v_i$ represents the score calculated by the random walk, $D_{ii}$ represents the outbound volume of node i, and $w_i$ represents the unnormalized weighted score.

Then we re-normalize the score using the formula:

$\tilde{w_i}$ = $\frac{w_i}{\sum_{j=1}^{N}w_j}$

where $\tilde{w_i}$ is the final normalized weighted score, and $\sum_{j=1}^{N}w_j$ is the sum of the score of all the nodes.

**NOTE:** you may occasionally have to add a manual noise threshold when passing your adjacency matrix through the algorithm, depending on the domain. This is the only manual tuning required throughout the process.

---

## Key Results Summary

Comparison of Spearman rank correlation ($r_s$) against node-deletion efficiency structural benchmark across all three evaluation corpora (full tables available in `output/`):

| Dataset | Topology Regime | Static PageRank ($\alpha = 0.85$) | Density-Adaptive PageRank (Proposed) |
| :--- | :--- | :---: | :---: |
| **2022 FIFA World Cup** (128 graphs) | Mixed density ($\bar{\rho} = 0.413$) | $0.777 \pm 0.168$ | **$0.888 \pm 0.056$** |
| **2010/11 FC Barcelona** (33 graphs) | High density ($\bar{\rho} = 0.604$) | $0.862 \pm 0.073$ | **$0.907 \pm 0.050$** |
| **C. elegans Connectome** ($N = 419$) | Sparse ($\rho = 0.036$) | $0.328$ | **$0.785$** |

Convergence iterations and wall-clock runtime across sparse ($\rho=0.05$) and dense ($\rho=0.650$) graphs from $N=10$ to $N=5,000$:

<img width="1115" height="1595" alt="convergence_scalability_curves" src="https://github.com/user-attachments/assets/f1fdd33c-fb4c-4334-a3c0-fcac2081b185" />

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
│   ├── final_football_tables.py           # Final baseline & ablation tables for both football datasets. (Table II & III)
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
git clone https://github.com/akbararshi/pagerank-spectral-convergence.git
cd pagerank-spectral-convergence/adaptive_pagerank_paper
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

scores, alpha_used = adaptive_pagerank(A)
print(f"Adaptive alpha: {alpha_used:.3f} | Centrality: {scores}")
```

---
> **Note on Application:** The framework computes a global edge density valuable tailored to small-to-mid scale graphs rather than extremely large graphs with several areas of varying densities
> 
> **Note on Reproducibility:** Minor numerical differences (typically in the third decimal place) or variations in wall-clock runtime may occur across different operating systems, BLAS/NumPy linear algebra backends, and random seeds in stochastic perturbation/synthetic benchmarks. All qualitative trends, rankings, and statistical conclusions remain invariant.





