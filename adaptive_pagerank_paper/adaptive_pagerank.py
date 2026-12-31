import numpy as np


def adaptive_pagerank(adjacency_matrix, max_loops=500, vector_delta=1e-6, return_metrics=False):
    """
    General Density-Adaptive PageRank. Dynamically scales the damping factor
    downward based on graph density to prevent cyclic trapping, followed by
    post-iteration outbound volume weighting.
    """
    A = np.array(adjacency_matrix, dtype=float)
    np.fill_diagonal(A, 0.0)
    n = A.shape[0]
    active_lanes = np.count_nonzero(A)

    graph_density = active_lanes / (n * (n - 1)) if n > 1 else 0.0
    damping_coeff = 0.50 + (0.35 / (1.0 + np.exp(12.0 * (graph_density - 0.50))))

    out_degree = np.sum(A, axis=1)
    transition_matrix = np.zeros_like(A, dtype=float)
    for i in range(n):
        if out_degree[i] > 0:
            transition_matrix[i, :] = A[i, :] / out_degree[i]
        else:
            transition_matrix[i, :] = np.ones(n) / n

    v = np.ones(n) / n
    teleport = (1.0 - damping_coeff) / n
    iterations = 0
    for step in range(1, max_loops + 1):
        v_next = damping_coeff * np.dot(v, transition_matrix) + teleport
        iterations = step
        if np.linalg.norm(v_next - v, 1) < vector_delta:
            v = v_next
            break
        v = v_next

    weighted_scores = v * out_degree
    total_weight = np.sum(weighted_scores)
    w = weighted_scores / total_weight if total_weight > 0 else v

    if return_metrics:
        return w.tolist(), damping_coeff, iterations
    return w.tolist(), damping_coeff


