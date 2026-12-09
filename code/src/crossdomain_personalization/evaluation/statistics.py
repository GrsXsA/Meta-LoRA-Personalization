from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import wilcoxon


def _paired_differences(proposed, baseline):
    left, right = np.asarray(proposed, dtype=float), np.asarray(baseline, dtype=float)
    if left.ndim != 1 or left.shape != right.shape or left.size == 0:
        raise ValueError("Paired arrays must be nonempty, one-dimensional, and equally sized.")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Paired observations must be finite.")
    return left - right


def paired_values_by_id(proposed, baseline):
    if proposed.keys() != baseline.keys() or not proposed:
        raise ValueError("Paired methods must have the same nonempty observation-ID set.")
    ids = sorted(proposed)
    return [proposed[key] for key in ids], [baseline[key] for key in ids]


def paired_bootstrap_interval(
    proposed: Sequence[float],
    baseline: Sequence[float],
    resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    differences = _paired_differences(proposed, baseline)
    if not isinstance(resamples, int) or resamples < 1 or not 0 < confidence < 1:
        raise ValueError("Resamples must be positive and confidence must lie in (0, 1).")
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples)
    batch_size = max(1, min(resamples, 1000000 // differences.size))
    for start in range(0, resamples, batch_size):
        stop = min(start + batch_size, resamples)
        indices = rng.integers(0, differences.size, size=(stop - start, differences.size))
        estimates[start:stop] = differences[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(estimates, tail)), float(np.quantile(estimates, 1.0 - tail))


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    if any(not np.isfinite(value) or not 0 <= value <= 1 for value in p_values.values()):
        raise ValueError("p-values must be finite and lie in [0, 1].")
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * value))
        adjusted[name] = running
    return adjusted


def wilcoxon_holm(comparisons: Mapping[str, tuple[Sequence[float], Sequence[float]]]) -> dict[str, dict[str, float]]:
    raw = {}
    statistics = {}
    for name, (proposed, baseline) in comparisons.items():
        result = wilcoxon(_paired_differences(proposed, baseline), alternative="two-sided", zero_method="zsplit")
        raw[name] = float(result.pvalue)
        statistics[name] = float(result.statistic)
    adjusted = holm_adjust(raw)
    return {name: {"statistic": statistics[name], "p_raw": raw[name], "p_holm": adjusted[name]} for name in comparisons}

