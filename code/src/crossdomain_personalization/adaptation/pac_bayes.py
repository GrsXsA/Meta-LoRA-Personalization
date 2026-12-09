from __future__ import annotations

import math
from collections.abc import Mapping

import torch


def bounded_nll(nll: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0:
        raise ValueError("The bounded-loss scale must be positive.")
    return 1.0 - torch.exp(-nll / scale)


def gaussian_mean_kl(
    parameters: Mapping[str, torch.Tensor],
    prior_means: Mapping[str, torch.Tensor],
    variances: Mapping[str, torch.Tensor | float],
) -> torch.Tensor:
    missing = set(parameters) ^ set(prior_means)
    if missing:
        raise KeyError(f"Parameter/prior keys differ: {sorted(missing)}")
    terms = []
    for name, value in parameters.items():
        variance = torch.as_tensor(variances[name], device=value.device, dtype=value.dtype)
        if torch.any(variance <= 0):
            raise ValueError("Every prior variance must be positive.")
        terms.append((value - prior_means[name]).square().sum() / (2.0 * variance))
    if not terms:
        return torch.tensor(0.0)
    return torch.stack(terms).sum()


def pac_bayes_radius(kl_value: torch.Tensor, support_size: int, delta: float) -> torch.Tensor:
    if support_size <= 0 or not 0.0 < delta < 1.0:
        raise ValueError("support_size must be positive and delta must lie in (0, 1).")
    confidence = math.log((support_size + 1.0) / delta)
    return torch.sqrt((kl_value + confidence) / (2.0 * support_size))


def linearized_complexity_weight(support_size: int, beta: float) -> float:
    if support_size <= 0 or beta <= 0:
        raise ValueError("support_size and beta must be positive.")
    return 1.0 / (4.0 * beta * support_size)
