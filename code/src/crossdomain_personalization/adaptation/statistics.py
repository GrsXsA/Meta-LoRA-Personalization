from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import torch


def normalized_predictive_entropy(logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if logits.ndim < 2 or logits.shape[-1] < 2:
        raise ValueError("logits must include token and vocabulary dimensions.")
    probabilities = logits.float().softmax(dim=-1)
    token_entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    token_entropy = token_entropy / math.log(logits.shape[-1])
    if mask is None:
        return token_entropy.mean().detach()
    if mask.shape != token_entropy.shape or not torch.any(mask):
        raise ValueError("Entropy requires a nonempty response mask matching the token positions.")
    weights = mask.to(token_entropy.dtype)
    return ((token_entropy * weights).sum() / weights.sum().clamp_min(1.0)).detach()


def diagonal_empirical_fisher(
    parameters: Mapping[str, torch.nn.Parameter],
    example_losses: Sequence[torch.Tensor] | Callable[[], Sequence[torch.Tensor]],
    floor: float = 1e-8,
) -> dict[str, torch.Tensor]:
    if floor <= 0:
        raise ValueError("Fisher floor must be positive.")
    losses = example_losses() if callable(example_losses) else example_losses
    if not losses:
        raise ValueError("At least one example loss is required.")
    trainable = [(name, value) for name, value in parameters.items() if value.requires_grad]
    if not trainable:
        raise ValueError("Fisher estimation requires trainable parameters.")
    result = {name: torch.zeros_like(value, dtype=torch.float32) for name, value in trainable}
    tensors = [value for _, value in trainable]
    for index, loss in enumerate(losses):
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Per-example losses must be finite scalars.")
        gradients = torch.autograd.grad(
            loss,
            tensors,
            retain_graph=index < len(losses) - 1,
            create_graph=False,
            allow_unused=True,
        )
        for (name, value), gradient in zip(trainable, gradients):
            if gradient is not None:
                result[name].add_(gradient.detach().float().square())
            else:
                result[name].add_(torch.zeros_like(value))
    return {name: (value / len(losses)).clamp_min(floor).detach() for name, value in result.items()}

