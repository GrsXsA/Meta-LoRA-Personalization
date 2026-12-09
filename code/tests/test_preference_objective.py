import pytest
import torch

from crossdomain_personalization.preference.rewards import (
    categorical_forward_kl, grouped_policy_loss, group_relative_advantages, sampled_forward_kl,
)


def test_group_advantages_center_within_each_history():
    rewards = torch.tensor([[1.0, 3.0, 5.0], [100.0, 100.0, 100.0]])
    advantage = group_relative_advantages(rewards)
    assert torch.allclose(advantage.mean(dim=-1), torch.zeros(2))
    assert torch.equal(advantage[1], torch.zeros(3))


def test_importance_corrected_sampled_kl_matches_enumerated_forward_kl():
    policy = torch.tensor([0.2, 0.8], dtype=torch.float64, requires_grad=True)
    reference = torch.tensor([0.5, 0.5], dtype=torch.float64)
    behavior = torch.tensor([0.7, 0.3], dtype=torch.float64)
    estimate = sampled_forward_kl(policy.log(), reference.log(), behavior.log())
    expected = (policy * (policy / reference).log()).sum()
    assert torch.all(estimate >= 0)
    assert torch.allclose((behavior * estimate).sum(), expected)
    equal = sampled_forward_kl(reference.log(), reference.log(), behavior.log())
    assert torch.equal(equal, torch.zeros_like(equal))


def test_exact_kl_is_minimized_by_reference_policy():
    reference = torch.tensor([[0.3, -0.4]])
    assert categorical_forward_kl(reference, reference).item() == pytest.approx(0)
    policy = torch.tensor([[1.0, -1.0]], requires_grad=True)
    before = categorical_forward_kl(policy, reference).sum()
    before.backward()
    with torch.no_grad():
        policy -= 0.1 * policy.grad
    assert categorical_forward_kl(policy, reference).sum() < before


def test_grouped_objective_ignores_masked_padding_and_has_finite_gradient():
    current = torch.tensor([[[-0.5, -0.8, -1000.0], [-0.7, -0.4, -1000.0]]], requires_grad=True)
    mask = torch.tensor([[[1, 1, 0], [1, 1, 0]]])
    reference = torch.tensor([[[-0.6, -0.7, 1000.0], [-0.6, -0.5, 1000.0]]])
    behavior = current.detach().clone()
    rewards = torch.tensor([[1.0, 0.0]])
    loss = grouped_policy_loss(current, rewards, reference, mask, behavior)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(current.grad).all()
    assert torch.equal(current.grad[:, :, 2], torch.zeros(1, 2))
    with pytest.raises(ValueError, match="grouped"):
        grouped_policy_loss(current.flatten(0, 1), rewards.flatten(), reference.flatten(0, 1), mask.flatten(0, 1), behavior.flatten(0, 1))
