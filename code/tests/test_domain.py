import pytest
import torch

from crossdomain_personalization.domain.barycenter import sinkhorn_barycenter
from crossdomain_personalization.domain.graph import ReliableDomainGraph
from crossdomain_personalization.domain.projector import TopologyPreservingProjector, linear_cka
from crossdomain_personalization.evaluation.topology import neighborhood_recall


def test_sinkhorn_barycenter_is_distribution():
    measures = torch.tensor([[0.8, 0.2], [0.2, 0.8]])
    cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    result = sinkhorn_barycenter(measures, torch.tensor([0.5, 0.5]), cost)
    assert torch.isclose(result.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.all(result >= 0)


@pytest.mark.parametrize("support_size", [4, 256])
@pytest.mark.parametrize("support_scale", [1.0, 0.05**0.5])
def test_sinkhorn_learned_support_has_finite_nonzero_gradients(support_size, support_scale):
    torch.manual_seed(12)
    support = (torch.eye(support_size) * support_scale).requires_grad_()
    measures = torch.rand(3, support_size, requires_grad=True)
    weights = torch.tensor([0.2, 0.3, 0.5], requires_grad=True)
    cost = torch.cdist(support, support).square()
    result = sinkhorn_barycenter(measures, weights, cost, regularization=0.05)
    loss = (result * torch.linspace(-1.0, 1.0, support_size)).sum()
    gradients = torch.autograd.grad(loss, (support, measures, weights))
    assert torch.allclose(result.sum(), torch.tensor(1.0), atol=1e-6)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert gradient.abs().max() > 0


def test_log_sinkhorn_matches_unclamped_probability_updates():
    measures = torch.tensor([[0.1, 0.5, 0.4], [0.6, 0.3, 0.1]], dtype=torch.float64)
    weights = torch.tensor([0.3, 0.7], dtype=torch.float64)
    cost = torch.tensor([[0.0, 0.1, 0.2], [0.1, 0.0, 0.1], [0.2, 0.1, 0.0]], dtype=torch.float64)
    result = sinkhorn_barycenter(measures, weights, cost, regularization=0.2, iterations=10)
    distributions = measures + 1e-8
    distributions = distributions / distributions.sum(dim=-1, keepdim=True)
    kernel = (-cost / 0.2).exp()
    right = torch.ones_like(distributions)
    for _ in range(10):
        left = distributions / (right @ kernel.T)
        transported = left @ kernel
        expected = (weights[:, None] * transported.log()).sum(dim=0).exp()
        expected = expected / expected.sum()
        right = expected[None, :] / transported
    assert torch.allclose(result, expected, atol=1e-12, rtol=1e-12)


def test_reliability_reduces_graph_messages():
    torch.manual_seed(1)
    features = torch.randn(3, 4)
    graph = ReliableDomainGraph(4, edge_threshold=0.0)
    _, reliable_edges = graph(features, torch.ones(3))
    _, unreliable_edges = graph(features, torch.full((3,), 0.01))
    assert unreliable_edges.sum() < reliable_edges.sum()


def test_projector_shape_and_cka_identity():
    projector = TopologyPreservingProjector(4, 3, 8, token_count=2)
    inputs = torch.randn(5, 4)
    assert projector(inputs).shape == (5, 2, 8)
    assert torch.isclose(linear_cka(inputs, inputs), torch.tensor(1.0), atol=1e-5)
    assert neighborhood_recall(inputs.numpy(), inputs.numpy(), k=2) == 1.0
