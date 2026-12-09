from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class LossWeights:
    composition: float = 1.0
    topology: float = 0.1


class SourceTrainingPipeline:
    def __init__(self, modules: dict[str, nn.Module], optimizer: torch.optim.Optimizer, weights: LossWeights | None = None):
        self.modules = modules
        self.optimizer = optimizer
        self.weights = weights or LossWeights()

    def step(
        self,
        query_loss: torch.Tensor,
        composition_loss: torch.Tensor,
        topology_loss: torch.Tensor,
    ) -> dict[str, float]:
        total = (
            query_loss
            + self.weights.composition * composition_loss
            + self.weights.topology * topology_loss
        )
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        trainable = [parameter for module in self.modules.values() for parameter in module.parameters() if parameter.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        self.optimizer.step()
        return {
            "total": float(total.detach()),
            "query": float(query_loss.detach()),
            "composition": float(composition_loss.detach()),
            "topology": float(topology_loss.detach()),
        }
