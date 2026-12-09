from __future__ import annotations

import math

import torch


def reliability_score(
    effective_sample_size: torch.Tensor,
    uncertainty: torch.Tensor,
    delta: float = 0.05,
    temperature: float = 0.10,
) -> torch.Tensor:
    if not 0 < delta < 1 or temperature <= 0:
        raise ValueError("delta must lie in (0, 1) and temperature must be positive.")
    sample_size = effective_sample_size.float().clamp_min(1.0)
    log_term = math.log(1.0 / delta)
    radius = torch.sqrt(2.0 * uncertainty.clamp_min(0) * log_term / sample_size) + 3.0 * log_term / sample_size
    return torch.exp(-radius / temperature).clamp(0.0, 1.0)


def reliability_adjusted_edges(
    distances: torch.Tensor,
    reliability: torch.Tensor,
    distance_temperature: float,
    threshold: float,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("Distances must be a square matrix.")
    if reliability.ndim != 1 or reliability.shape[0] != distances.shape[0]:
        raise ValueError("Reliability must contain one value per domain.")
    if not math.isfinite(distance_temperature) or distance_temperature <= 0:
        raise ValueError("Distance temperature must be positive and finite.")
    if not 0 <= threshold <= 1 or epsilon <= 0:
        raise ValueError("Threshold must be in [0, 1] and epsilon must be positive.")
    if not torch.isfinite(distances).all() or not torch.isfinite(reliability).all():
        raise ValueError("Graph inputs must be finite.")
    if torch.any(distances < -epsilon) or torch.any((reliability < 0) | (reliability > 1)):
        raise ValueError("Distances must be nonnegative and reliability must lie in [0, 1].")
    pair_reliability = reliability[:, None] * reliability[None, :]
    # Exponentiating the distance/reliability score gives an affinity in [0, 1].
    edges = pair_reliability * torch.exp(-distances.clamp_min(0) / distance_temperature)
    keep = (edges >= threshold) & ~torch.eye(edges.shape[0], device=edges.device, dtype=torch.bool)
    return torch.where(keep, edges, torch.zeros_like(edges))
