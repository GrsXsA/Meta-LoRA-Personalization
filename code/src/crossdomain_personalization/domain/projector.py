from __future__ import annotations

import torch
from torch import nn
from torch.func import functional_call

from .features import l2_normalize


def center(values: torch.Tensor) -> torch.Tensor:
    return values - values.mean(dim=0, keepdim=True)


def linear_cka(first: torch.Tensor, second: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    if first.ndim != 2 or second.ndim != 2 or first.shape[0] != second.shape[0] or first.shape[0] < 2:
        raise ValueError("CKA requires aligned representations of at least two domains.")
    first_centered = center(first.float())
    second_centered = center(second.float())
    numerator = (first_centered.transpose(0, 1) @ second_centered).square().sum()
    first_norm = (first_centered.transpose(0, 1) @ first_centered).norm()
    second_norm = (second_centered.transpose(0, 1) @ second_centered).norm()
    return numerator / (first_norm * second_norm).clamp_min(epsilon)


def attention_relations(tokens, query_projection, key_projection, head_dim=None):
    """Compare matching attention heads; grouped KV heads serve their query groups."""
    def project(module):
        params = {name: value.detach() for name, value in module.named_parameters()}
        weight = next(iter(params.values()), tokens)
        return functional_call(module, params, (tokens.to(dtype=weight.dtype, device=weight.device),), strict=False).float()

    queries, keys = project(query_projection), project(key_projection)
    if head_dim is None:
        if queries.shape[-1] != keys.shape[-1]:
            raise ValueError("Grouped-query attention requires head_dim from the backbone configuration.")
        head_dim = queries.shape[-1]
    if head_dim <= 0 or queries.shape[-1] % head_dim or keys.shape[-1] % head_dim:
        raise ValueError("Projection dimensions must be multiples of head_dim.")
    query_heads, key_heads = queries.shape[-1] // head_dim, keys.shape[-1] // head_dim
    if query_heads < key_heads or query_heads % key_heads:
        raise ValueError("Each KV head must serve an integer number of query heads.")
    queries = queries.reshape(*queries.shape[:-1], query_heads, head_dim).mean(dim=-3)
    keys = keys.reshape(*keys.shape[:-1], key_heads, head_dim).mean(dim=-3)
    keys = keys.repeat_interleave(query_heads // key_heads, dim=-2)
    directed = torch.einsum("ihd,jhd->ij", l2_normalize(queries), l2_normalize(keys)) / query_heads
    return 0.5 * (directed + directed.transpose(0, 1))


class TopologyPreservingProjector(nn.Module):
    def __init__(self, input_dimension: int, hidden_dimension: int, model_dimension: int, token_count: int = 1):
        super().__init__()
        self.token_count = token_count
        self.model_dimension = model_dimension
        self.network = nn.Sequential(
            nn.Linear(input_dimension, hidden_dimension),
            nn.GELU(),
            nn.Linear(hidden_dimension, token_count * model_dimension),
        )

    def forward(self, domain_representation: torch.Tensor) -> torch.Tensor:
        projected = self.network(domain_representation)
        return projected.reshape(*domain_representation.shape[:-1], self.token_count, self.model_dimension)

    def topology_loss(
        self,
        domain_representation: torch.Tensor,
        tokens: torch.Tensor,
        query_projection: nn.Module,
        key_projection: nn.Module,
        attention_weight: float,
        *,
        head_dim: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pooled = tokens.mean(dim=-2)
        cka_loss = 1.0 - linear_cka(domain_representation, pooled)
        domain_similarity = l2_normalize(domain_representation) @ l2_normalize(domain_representation).transpose(0, 1)
        attention_similarity = attention_relations(tokens, query_projection, key_projection, head_dim)
        squared_error = (attention_similarity - domain_similarity).square()
        attention_loss = squared_error.sum()
        total = cka_loss + attention_weight * attention_loss
        return total, {"cka": 1.0 - cka_loss.detach(), "attention_relation_error": squared_error.mean().detach()}
