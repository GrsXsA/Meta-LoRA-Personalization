from __future__ import annotations

from dataclasses import dataclass

import torch


def group_relative_advantages(rewards: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    if rewards.ndim == 0 or rewards.shape[-1] < 2 or not torch.isfinite(rewards).all():
        raise ValueError("Group-relative optimization requires at least one group dimension.")
    return (rewards - rewards.mean(dim=-1, keepdim=True)) / (rewards.std(dim=-1, keepdim=True, unbiased=False) + epsilon)


@dataclass(frozen=True)
class RewardWeights:
    utility: float = 1.0
    domain_invariance: float = 0.5
    stability: float = 0.5
    format: float = 0.5
    length: float = 0.1


class PreferenceReward:
    def __init__(self, weights: RewardWeights | None = None):
        self.weights = weights or RewardWeights()

    def __call__(
        self,
        utility_margin: torch.Tensor,
        domain_entropy: torch.Tensor,
        cross_view_stability: torch.Tensor,
        format_score: torch.Tensor,
        length_score: torch.Tensor,
    ) -> torch.Tensor:
        weights = self.weights
        return (
            weights.utility * utility_margin
            + weights.domain_invariance * domain_entropy
            + weights.stability * cross_view_stability
            + weights.format * format_score
            + weights.length * length_score
        )


def grpo_loss(
    sequence_log_probabilities: torch.Tensor,
    rewards: torch.Tensor,
    policy_kl: torch.Tensor,
    kl_coefficient: float,
) -> torch.Tensor:
    if sequence_log_probabilities.shape != rewards.shape or policy_kl.shape != rewards.shape:
        raise ValueError("Log probabilities, rewards, and KL terms must have identical group shapes.")
    if kl_coefficient < 0:
        raise ValueError("KL coefficient must be nonnegative.")
    if not torch.isfinite(policy_kl).all() or torch.any(policy_kl < 0):
        raise ValueError("Supply a nonnegative KL estimate, not a raw log-probability difference.")
    advantages = group_relative_advantages(rewards).detach()
    return -(advantages * sequence_log_probabilities).mean() + kl_coefficient * policy_kl.mean()



def sampled_forward_kl(log_probabilities, reference_log_probabilities, behavior_log_probabilities=None):
    """Nonnegative sampled forward-KL estimator, corrected for cached behavior tokens."""
    if log_probabilities.shape != reference_log_probabilities.shape:
        raise ValueError("Policy and reference token log probabilities must have identical shapes.")
    if not torch.isfinite(log_probabilities).all() or not torch.isfinite(reference_log_probabilities).all():
        raise ValueError("Token log probabilities must be finite.")
    log_ratio = reference_log_probabilities.double() - log_probabilities.double()
    divergence = (torch.expm1(log_ratio) - log_ratio).clamp_min(0)
    if behavior_log_probabilities is not None:
        if behavior_log_probabilities.shape != log_probabilities.shape or not torch.isfinite(behavior_log_probabilities).all():
            raise ValueError("Cached behavior probabilities must be finite and match the policy shape.")
        importance = (log_probabilities.double() - behavior_log_probabilities.double().detach()).exp()
        divergence = importance * divergence
    if not torch.isfinite(divergence).all():
        raise ValueError("KL importance weights overflow; refresh the cached behavior samples.")
    return divergence


def categorical_forward_kl(policy_logits, reference_logits):
    """Exact forward KL at each prefix, enumerating the shared vocabulary."""
    if policy_logits.shape != reference_logits.shape or policy_logits.shape[-1] < 2:
        raise ValueError("Policy and reference logits must share a vocabulary and shape.")
    policy = policy_logits.float().log_softmax(dim=-1)
    reference = reference_logits.detach().float().log_softmax(dim=-1)
    return (policy.exp() * (policy - reference)).sum(dim=-1).clamp_min(0)


def grouped_policy_loss(
    token_log_probabilities,
    rewards,
    reference_token_log_probabilities,
    response_mask,
    behavior_token_log_probabilities,
    kl_coefficient=0.04,
    clip_epsilon=0.2,
):
    """Clipped group-relative updates on explicit [groups, candidates, tokens] batches."""
    shape = token_log_probabilities.shape
    if len(shape) != 3 or rewards.shape != shape[:2] or shape[1] < 2:
        raise ValueError("Use grouped token probabilities [groups, candidates, tokens] and rewards [groups, candidates].")
    if any(value.shape != shape for value in (reference_token_log_probabilities, response_mask, behavior_token_log_probabilities)):
        raise ValueError("Cached token tensors and response masks must have identical shapes.")
    if not 0 < clip_epsilon < 1 or kl_coefficient < 0:
        raise ValueError("Clip epsilon must lie in (0, 1) and KL coefficient must be nonnegative.")
    mask = response_mask.to(token_log_probabilities.dtype)
    if torch.any((mask != 0) & (mask != 1)) or torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("Every candidate must contain a nonempty binary response mask.")
    # Mask before exponentiation so padding never creates invalid importance weights.
    active = mask.bool()
    current = torch.where(active, token_log_probabilities, 0.0)
    reference = torch.where(active, reference_token_log_probabilities.detach(), 0.0)
    behavior = torch.where(active, behavior_token_log_probabilities.detach(), 0.0)
    advantages = group_relative_advantages(rewards).detach()[..., None]
    ratio = (current.double() - behavior.double()).exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("Policy ratios overflow; refresh the cached behavior samples.")
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages
    policy_loss = -torch.minimum(unclipped, clipped)
    kl = sampled_forward_kl(current, reference, behavior)
    per_candidate = ((policy_loss + kl_coefficient * kl) * mask).sum(dim=-1) / mask.sum(dim=-1)
    return per_candidate.mean()
