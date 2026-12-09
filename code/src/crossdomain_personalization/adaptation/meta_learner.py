from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch import nn

from .objective import EvidenceCalibratedObjective, GroupVariances


class MetaLoRA(nn.Module):
    def __init__(
        self,
        objective: EvidenceCalibratedObjective,
        group_variances: GroupVariances,
        inner_steps: int = 5,
        inner_lr: float = 1e-4,
    ):
        super().__init__()
        if inner_steps < 1 or inner_lr <= 0:
            raise ValueError("Inner steps and learning rate must be positive.")
        self.objective = objective
        self.group_variances = group_variances
        self.inner_steps = inner_steps
        self.inner_lr = inner_lr

    def adapt(
        self,
        parameters: Mapping[str, torch.Tensor],
        support_loss: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
        fisher: Mapping[str, torch.Tensor],
        groups: Mapping[str, int],
        entropy: torch.Tensor,
        support_size: int,
        create_graph: bool,
    ) -> dict[str, torch.Tensor]:
        if support_size == 0:
            return dict(parameters)
        if not parameters or any(not value.requires_grad for value in parameters.values()):
            raise ValueError("Adaptation requires differentiable parameters.")
        prior = {name: value for name, value in parameters.items()}
        current = dict(parameters)
        variances = self.group_variances()
        for _ in range(self.inner_steps):
            nll = support_loss(current)
            loss, _ = self.objective(nll, current, prior, fisher, groups, variances, entropy, support_size)
            gradients = torch.autograd.grad(loss, tuple(current.values()), create_graph=create_graph)
            current = {name: value - self.inner_lr * gradient for (name, value), gradient in zip(current.items(), gradients)}
        return current

    def meta_loss(
        self,
        parameters: Mapping[str, torch.Tensor],
        support_loss: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
        query_loss: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
        fisher: Mapping[str, torch.Tensor],
        groups: Mapping[str, int],
        entropy: torch.Tensor,
        support_size: int,
        first_order: bool = False,
    ) -> torch.Tensor:
        if first_order and any(value.requires_grad for value in self.group_variances.parameters()):
            raise ValueError("First-order meta-gradients cannot learn group variances; use second-order gradients or freeze them explicitly.")
        adapted = self.adapt(parameters, support_loss, fisher, groups, entropy, support_size, not first_order)
        return query_loss(adapted)

