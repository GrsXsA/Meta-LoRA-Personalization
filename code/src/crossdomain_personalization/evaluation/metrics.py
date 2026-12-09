from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def win_rate(outcomes: Sequence[str | float]) -> float:
    mapping = {"win": 1.0, "tie": 0.5, "loss": 0.0}
    values = [mapping[item.lower()] if isinstance(item, str) else float(item) for item in outcomes]
    if not values or any(value not in (0.0, 0.5, 1.0) for value in values):
        raise ValueError("Outcomes must be wins, ties, losses, or their numeric equivalents.")
    return 100.0 * float(np.mean(values))


def calibrated_composite_score(
    utility: Sequence[float],
    honesty: Sequence[float],
    personal_fit: Sequence[float],
    weights: tuple[float, float, float] = (0.3, 0.3, 0.4),
) -> float:
    arrays = [np.asarray(values, dtype=float) for values in (utility, honesty, personal_fit)]
    if any(array.shape != arrays[0].shape for array in arrays) or arrays[0].size == 0:
        raise ValueError("All component arrays must have the same nonzero shape.")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("Component scores must be finite.")
    if len(weights) != 3 or any(not np.isfinite(value) or value < 0 for value in weights) or not np.isclose(sum(weights), 1):
        raise ValueError("CCS weights must be nonnegative and sum to one.")
    if any(np.any((array < 0) | (array > 2)) for array in arrays):
        raise ValueError("Component scores must lie in [0, 2].")
    return float(np.mean(weights[0] * arrays[0] + weights[1] * arrays[1] + weights[2] * arrays[2]))


def personal_gap(generated_embeddings: np.ndarray, personalized_embeddings: np.ndarray, generic_embeddings: np.ndarray) -> float:
    def normalize(values: np.ndarray) -> np.ndarray:
        return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)

    generated = normalize(np.asarray(generated_embeddings, dtype=float))
    personalized = normalize(np.asarray(personalized_embeddings, dtype=float))
    generic = normalize(np.asarray(generic_embeddings, dtype=float))
    if generated.shape != personalized.shape or generated.shape != generic.shape:
        raise ValueError("Embedding arrays must have identical shapes.")
    if any(not np.isfinite(value).all() for value in (generated, personalized, generic)):
        raise ValueError("Embedding arrays must be finite.")
    return float(np.mean(np.sum(generated * personalized, axis=-1) - np.sum(generated * generic, axis=-1)))


def cross_domain_degradation(source_win_rate: float, target_win_rates: Mapping[str, float]) -> float:
    if not target_win_rates:
        raise ValueError("At least one target-domain win rate is required.")
    return float(source_win_rate - np.mean(list(target_win_rates.values())))

