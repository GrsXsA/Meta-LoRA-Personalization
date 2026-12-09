from __future__ import annotations

import torch


def centered_log_ratio(probabilities: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    values = probabilities.clamp_min(epsilon)
    log_values = values.log()
    return log_values - log_values.mean(dim=-1, keepdim=True)


def robust_standardize(values: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    median = values.median(dim=0).values
    mad = (values - median).abs().median(dim=0).values
    return (values - median) / (1.4826 * mad + epsilon)


def shrink_distribution(values: torch.Tensor, reliability: torch.Tensor, global_mean: torch.Tensor) -> torch.Tensor:
    while reliability.ndim < values.ndim:
        reliability = reliability.unsqueeze(-1)
    return reliability * values + (1.0 - reliability) * global_mean


def l2_normalize(values: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    return values / values.norm(dim=-1, keepdim=True).clamp_min(epsilon)

