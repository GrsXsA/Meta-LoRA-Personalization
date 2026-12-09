from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def normalized_domain_means(embeddings: Mapping[str, np.ndarray], sample_size: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    means = {}
    for domain, values in embeddings.items():
        matrix = np.asarray(values, dtype=float)
        if matrix.shape[0] < sample_size:
            raise ValueError(f"Domain {domain} has fewer than {sample_size} held-out interactions.")
        indices = rng.choice(matrix.shape[0], size=sample_size, replace=False)
        mean = matrix[indices].mean(axis=0)
        means[domain] = mean / max(np.linalg.norm(mean), 1e-12)
    return means


def target_source_proximity(target: np.ndarray, sources: Mapping[str, np.ndarray]) -> tuple[float, str]:
    if not sources:
        raise ValueError("At least one source-domain representation is required.")
    values = {name: float(np.dot(target, representation)) for name, representation in sources.items()}
    nearest = max(values, key=values.get)
    return values[nearest], nearest

