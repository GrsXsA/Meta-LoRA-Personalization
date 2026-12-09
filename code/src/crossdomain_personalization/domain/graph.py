from __future__ import annotations

import torch
from torch import nn

from .features import l2_normalize
from .reliability import reliability_adjusted_edges


class ReliableDomainGraph(nn.Module):
    def __init__(self, dimension: int, edge_threshold: float = 0.65, distance_temperature: float = 0.10):
        super().__init__()
        self.message = nn.Linear(dimension, dimension, bias=False)
        self.edge_threshold = edge_threshold
        self.distance_temperature = distance_temperature

    def forward(self, features: torch.Tensor, reliability: torch.Tensor, excluded_indices=None) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 2 or features.shape[0] == 0:
            raise ValueError("Features must have shape [domains, dimension].")
        normalized = l2_normalize(features)
        distances = (1.0 - normalized @ normalized.transpose(0, 1)).clamp_min(0)
        edges = reliability_adjusted_edges(distances, reliability, self.distance_temperature, self.edge_threshold)
        if excluded_indices is not None:
            indices = torch.as_tensor(excluded_indices, dtype=torch.long, device=features.device).reshape(-1)
            if torch.any((indices < 0) | (indices >= features.shape[0])):
                raise ValueError("Excluded domain index is out of range.")
            active = torch.ones(features.shape[0], dtype=torch.bool, device=features.device)
            active[indices] = False
            edges = edges * (active[:, None] & active[None, :])
        messages = edges @ self.message(features)
        denominator = 1.0 + edges.sum(dim=-1, keepdim=True)
        return (features + messages) / denominator, edges

