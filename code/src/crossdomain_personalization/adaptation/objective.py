from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


class GroupVariances(nn.Module):
    def __init__(self, initial_values: tuple[float, ...], minimum: float = 1e-3, maximum: float = 0.25):
        super().__init__()
        if not 0 < minimum < maximum:
            raise ValueError("Variance bounds must satisfy 0 < minimum < maximum.")
        initial = torch.tensor(initial_values, dtype=torch.float32)
        if initial.numel() == 0 or not torch.isfinite(initial).all():
            raise ValueError("Initial variances must be finite and nonempty.")
        if torch.any(initial <= minimum) or torch.any(initial >= maximum):
            raise ValueError("Initial variances must lie strictly inside the bounds.")
        scaled = (initial - minimum) / (maximum - minimum)
        self.rho = nn.Parameter(torch.logit(scaled))
        self.minimum = minimum
        self.maximum = maximum

    def forward(self) -> torch.Tensor:
        return self.minimum + (self.maximum - self.minimum) * torch.sigmoid(self.rho)


class EvidenceCalibratedObjective(nn.Module):
    def __init__(self, entropy_alpha: float = 1.0):
        super().__init__()
        if entropy_alpha < 0:
            raise ValueError("entropy_alpha must be nonnegative.")
        self.entropy_alpha = entropy_alpha

    def evidence_weight(self, support_size: int, entropy: torch.Tensor) -> torch.Tensor:
        if support_size <= 0:
            raise ValueError("The adaptation objective requires a nonempty support set.")
        if entropy.ndim != 0 or not torch.isfinite(entropy) or not 0 <= entropy <= 1:
            raise ValueError("Entropy must be a finite scalar in [0, 1].")
        return (1.0 + self.entropy_alpha * entropy) / support_size

    def forward(
        self,
        support_nll: torch.Tensor,
        parameters: Mapping[str, torch.Tensor],
        prior_means: Mapping[str, torch.Tensor],
        fisher: Mapping[str, torch.Tensor],
        parameter_groups: Mapping[str, int],
        group_variances: torch.Tensor,
        entropy: torch.Tensor,
        support_size: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        anchor_terms = []
        for name, value in parameters.items():
            if name not in prior_means or name not in fisher or name not in parameter_groups:
                raise KeyError(f"Missing anchoring state for {name}.")
            if fisher[name].shape != value.shape or prior_means[name].shape != value.shape:
                raise ValueError(f"Anchoring tensors must match parameter shape: {name}.")
            if torch.any(fisher[name] < 0) or not torch.isfinite(fisher[name]).all():
                raise ValueError("Fisher entries must be finite and nonnegative.")
            variance = group_variances[parameter_groups[name]]
            displacement = value.float() - prior_means[name].float()
            anchor_terms.append((fisher[name] * displacement.square()).sum() / (2.0 * variance))
        anchor = torch.stack(anchor_terms).sum() if anchor_terms else support_nll.new_zeros(())
        gamma = self.evidence_weight(support_size, entropy)
        total = support_nll + gamma * anchor
        return total, {"nll": support_nll.detach(), "anchor": anchor.detach(), "gamma": gamma.detach()}

