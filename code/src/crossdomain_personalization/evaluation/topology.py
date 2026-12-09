from __future__ import annotations

import numpy as np


def cosine_similarity_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Representations must form a finite two-dimensional matrix.")
    normalized = matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)
    return normalized @ normalized.T


def neighborhood_recall(reference: np.ndarray, projected: np.ndarray, k: int = 5) -> float:
    if k < 1 or reference.shape[0] <= k or projected.shape[0] != reference.shape[0]:
        raise ValueError("k must be smaller than the number of aligned domains.")
    first = cosine_similarity_matrix(reference)
    second = cosine_similarity_matrix(projected)
    np.fill_diagonal(first, -np.inf)
    np.fill_diagonal(second, -np.inf)
    first_neighbors = np.argpartition(first, -k, axis=1)[:, -k:]
    second_neighbors = np.argpartition(second, -k, axis=1)[:, -k:]
    overlaps = [len(set(left) & set(right)) / k for left, right in zip(first_neighbors, second_neighbors)]
    return float(np.mean(overlaps))


def attention_relation_error(reference_relations: np.ndarray, attention_relations: np.ndarray) -> float:
    if reference_relations.shape != attention_relations.shape:
        raise ValueError("Relation matrices must have the same shape.")
    return float(np.square(reference_relations - attention_relations).sum() / reference_relations.size)

