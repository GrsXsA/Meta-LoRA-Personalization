from __future__ import annotations

import math

import torch
from torch import nn

from .features import l2_normalize


class TargetEvidenceEncoder(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.description_projection = nn.Linear(dimension, dimension)
        self.support_projection = nn.Linear(dimension, dimension)

    @staticmethod
    def concentration_reliability(weights: torch.Tensor) -> torch.Tensor:
        if weights.shape[-1] <= 1:
            return torch.ones(weights.shape[:-1], device=weights.device, dtype=weights.dtype)
        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(dim=-1)
        return (1.0 - entropy / math.log(weights.shape[-1])).clamp(0.0, 1.0)

    def forward(
        self,
        description: torch.Tensor,
        source_anchors: torch.Tensor,
        source_bank: torch.Tensor,
        support_inputs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if source_bank.ndim != 2 or source_bank.shape[0] == 0 or source_anchors.shape[0] != source_bank.shape[0]:
            raise ValueError("Source anchors and bank must contain the same nonempty domain set.")
        if support_inputs is not None and support_inputs.shape[-2] == 0:
            raise ValueError("Use None for an empty support stream.")
        anchor = l2_normalize(source_anchors)
        desc = l2_normalize(self.description_projection(description))
        desc_weights = torch.softmax(desc @ anchor.transpose(0, 1), dim=-1)
        desc_reliability = self.concentration_reliability(desc_weights)
        numerator = desc_reliability[..., None] * (desc_weights @ source_bank)
        denominator = desc_reliability[..., None]
        confidence = desc_reliability
        if support_inputs is not None:
            support = l2_normalize(self.support_projection(support_inputs.mean(dim=-2)))
            support_weights = torch.softmax(support @ anchor.transpose(0, 1), dim=-1)
            support_reliability = self.concentration_reliability(support_weights)
            numerator = numerator + support_reliability[..., None] * (support_weights @ source_bank)
            denominator = denominator + support_reliability[..., None]
            confidence = torch.maximum(confidence, support_reliability)
        return numerator / (denominator + 1e-8), confidence


class TargetConditionedComposer(nn.Module):
    def __init__(self, dimension: int, attention_dimension: int, candidate_count: int = 5, prior_weight: float = 0.5):
        super().__init__()
        if candidate_count < 1 or prior_weight < 0:
            raise ValueError("Candidate count must be positive and prior weight nonnegative.")
        self.query = nn.Linear(dimension, attention_dimension, bias=False)
        self.key = nn.Linear(dimension, attention_dimension, bias=False)
        self.candidate_count = candidate_count
        self.prior_weight = prior_weight

    def retrieve(
        self,
        target: torch.Tensor,
        bank: torch.Tensor,
        source_reliability: torch.Tensor,
        target_uncertainty: torch.Tensor,
        base_temperature: float = 0.10,
        uncertainty_temperature: float = 0.20,
        excluded_indices=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bank.ndim != 2 or bank.shape[0] == 0:
            raise ValueError("Bank must contain source-domain vectors.")
        if source_reliability.shape != (bank.shape[0],) or not torch.isfinite(source_reliability).all():
            raise ValueError("Reliability must be finite with one value per source domain.")
        if torch.any((source_reliability < 0) | (source_reliability > 1)):
            raise ValueError("Source reliability must lie in [0, 1].")
        if base_temperature <= 0 or uncertainty_temperature < 0:
            raise ValueError("Retrieval temperatures must be positive/nonnegative.")
        if not torch.isfinite(target_uncertainty).all() or torch.any((target_uncertainty < 0) | (target_uncertainty > 1)):
            raise ValueError("Target uncertainty must lie in [0, 1].")
        similarities = l2_normalize(target) @ l2_normalize(bank).transpose(0, 1)
        temperature = base_temperature + uncertainty_temperature * target_uncertainty
        if temperature.ndim == similarities.ndim - 1:
            temperature = temperature.unsqueeze(-1)
        eligible = source_reliability > 0
        if excluded_indices is not None:
            excluded = torch.as_tensor(excluded_indices, dtype=torch.long, device=bank.device).reshape(-1)
            if torch.any((excluded < 0) | (excluded >= bank.shape[0])):
                raise ValueError("Excluded domain index is out of range.")
            eligible = eligible.clone()
            eligible[excluded] = False
        candidate_ids = torch.where(eligible)[0]
        if candidate_ids.numel() == 0:
            raise ValueError("No reliable, non-excluded source candidates remain.")
        scores = similarities[..., candidate_ids] / temperature + source_reliability[candidate_ids].log()
        k = min(self.candidate_count, candidate_ids.numel())
        values, local_indices = torch.topk(scores, k=k, dim=-1)
        return candidate_ids[local_indices], torch.softmax(values, dim=-1)

    def forward(
        self,
        target: torch.Tensor,
        bank: torch.Tensor,
        candidate_indices: torch.Tensor,
        retrieval_confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidates = bank[candidate_indices]
        query = self.query(target).unsqueeze(-2)
        scores = (query * self.key(candidates)).sum(dim=-1) / math.sqrt(self.key.out_features)
        scores = scores + self.prior_weight * retrieval_confidence.clamp_min(1e-8).log()
        contributions = torch.softmax(scores, dim=-1)
        return (contributions.unsqueeze(-1) * candidates).sum(dim=-2), contributions


def composition_loss(composed: torch.Tensor, target: torch.Tensor, bank_without_target: torch.Tensor, neighborhood_weight: float) -> torch.Tensor:
    point_loss = (composed - target).square().sum(dim=-1).mean()
    composed_relations = l2_normalize(composed) @ l2_normalize(bank_without_target).transpose(0, 1)
    target_relations = l2_normalize(target) @ l2_normalize(bank_without_target).transpose(0, 1)
    return point_loss + neighborhood_weight * (composed_relations - target_relations).square().sum(dim=-1).mean()

