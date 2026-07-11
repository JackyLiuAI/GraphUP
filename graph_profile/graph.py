from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def symmetric_normalize(matrix: sp.spmatrix) -> sp.csr_matrix:
    matrix = matrix.tocsr().astype(np.float32)
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(degree)
    nonzero = degree > 0
    inv_sqrt[nonzero] = degree[nonzero] ** -0.5
    scale = sp.diags(inv_sqrt)
    return (scale @ matrix @ scale).tocsr()


def build_semantic_anchor(
    semantic: np.ndarray,
    topk: int,
    temperature: float,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    features = semantic[1:]
    search = NearestNeighbors(n_neighbors=topk + 1, metric="cosine", algorithm="brute")
    search.fit(features)
    distances, indices = search.kneighbors(features)
    indices = indices[:, 1:] + 1
    similarities = 1.0 - distances[:, 1:]
    weights = np.exp(similarities / temperature)
    weights /= weights.sum(axis=1, keepdims=True).clip(min=1e-12)

    num_items = semantic.shape[0] - 1
    rows = np.repeat(np.arange(1, num_items + 1), topk)
    cols = indices.reshape(-1)
    values = weights.reshape(-1).astype(np.float32)
    anchor = sp.coo_matrix(
        (values, (rows, cols)), shape=(num_items + 1, num_items + 1)
    ).tocsr()
    anchor = anchor.maximum(anchor.T)
    anchor[0] = 0
    anchor[:, 0] = 0
    padded_indices = np.zeros((num_items + 1, topk), dtype=np.int64)
    padded_weights = np.zeros((num_items + 1, topk), dtype=np.float32)
    padded_indices[1:] = indices
    padded_weights[1:] = weights
    return symmetric_normalize(anchor), padded_indices, padded_weights


def build_behavior_residual(
    sequences: list[list[int]], num_items: int, window: int = 3
) -> sp.csr_matrix:
    edge_counts: dict[tuple[int, int], float] = {}
    for sequence in sequences:
        for left in range(len(sequence)):
            for right in range(left + 1, min(len(sequence), left + window + 1)):
                i, j = sequence[left], sequence[right]
                decay = 1.0 / (right - left)
                edge_counts[i, j] = edge_counts.get((i, j), 0.0) + decay
                edge_counts[j, i] = edge_counts.get((j, i), 0.0) + decay
    if not edge_counts:
        return sp.csr_matrix((num_items + 1, num_items + 1), dtype=np.float32)
    rows, cols, values = zip(*[(i, j, v) for (i, j), v in edge_counts.items()])
    graph = sp.coo_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)),
        shape=(num_items + 1, num_items + 1),
    )
    return symmetric_normalize(graph)


def combine_graphs(
    anchor: sp.csr_matrix, behavior: sp.csr_matrix, anchor_mix: float
) -> sp.csr_matrix:
    return symmetric_normalize(anchor_mix * anchor + (1.0 - anchor_mix) * behavior)


def update_behavior_residual(
    previous: sp.csr_matrix,
    recent_sequences: list[list[int]],
    num_items: int,
    window: int,
    momentum: float = 0.95,
) -> sp.csr_matrix:
    """EMA update for behavior only; the semantic anchor never invokes the MLLM again."""
    current = build_behavior_residual(recent_sequences, num_items=num_items, window=window)
    return symmetric_normalize(momentum * previous + (1.0 - momentum) * current)


def save_anchor_assets(
    path: str | Path,
    graph: sp.csr_matrix,
    neighbors: np.ndarray,
    weights: np.ndarray,
) -> None:
    path = Path(path)
    sp.save_npz(path, graph)
    np.savez(path.with_suffix(".neighbors.npz"), neighbors=neighbors, weights=weights)
