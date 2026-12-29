import numpy as np


def standard_pagerank(adjacency_matrix, damping_coeff=0.85, max_loops=500, vector_delta=1e-6, return_metrics=False):
    """
    Canonical static PageRank baseline (Brin & Page, 1998) implemented with
    identical vectorized matrix operations and dangling-node handling as
    adaptive_pagerank for fair convergence and runtime benchmarking.
    """
    A = np.array(adjacency_matrix, dtype=float)
    n = A.shape[0]

    A = np.array(adjacency_matrix, dtype=float)
    np.fill_diagonal(A, 0.0)


    # Row-stochastic transition matrix P with uniform dangling-node fallback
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

    if return_metrics:
        return v.tolist(), damping_coeff, iterations
    return v.tolist(), damping_coeff
