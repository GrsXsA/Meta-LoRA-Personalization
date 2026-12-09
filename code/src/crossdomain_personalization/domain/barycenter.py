from __future__ import annotations

import torch


def sinkhorn_barycenter(
    measures: torch.Tensor,
    weights: torch.Tensor,
    cost: torch.Tensor,
    regularization: float = 0.05,
    iterations: int = 50,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    if measures.ndim != 2:
        raise ValueError("measures must have shape [views, support].")
    if (
        min(measures.shape) < 1
        or weights.ndim != 1
        or measures.shape[0] != weights.numel()
        or cost.shape != (measures.shape[1], measures.shape[1])
    ):
        raise ValueError("Incompatible barycenter dimensions.")
    if regularization <= 0 or iterations < 1 or epsilon <= 0:
        raise ValueError("Regularization, iterations, and epsilon must be positive.")
    if any(not torch.isfinite(value).all() for value in (measures, weights, cost)):
        raise ValueError("Barycenter inputs must be finite.")
    if torch.any(measures < 0) or torch.any(weights < 0) or torch.any(cost < 0) or weights.sum() <= 0:
        raise ValueError("Measures, weights, and cost must be nonnegative, with positive total weight.")
    # Additive smoothing preserves derivatives at zero probability.
    distributions = measures + epsilon
    distributions = distributions / distributions.sum(dim=-1, keepdim=True)
    view_weights = weights / weights.sum()
    log_kernel = -cost / regularization
    log_distributions = distributions.log()
    log_right = torch.zeros_like(distributions)
    for _ in range(iterations):
        log_left = log_distributions - torch.logsumexp(
            log_kernel[None, :, :] + log_right[:, None, :], dim=2
        )
        log_transported = torch.logsumexp(
            log_kernel[None, :, :] + log_left[:, :, None], dim=1
        )
        log_barycenter = (view_weights[:, None] * log_transported).sum(dim=0)
        log_barycenter = log_barycenter - torch.logsumexp(log_barycenter, dim=0)
        log_right = log_barycenter[None, :] - log_transported
    return log_barycenter.exp()

