import torch

from crossdomain_personalization.domain.graph import ReliableDomainGraph


def test_corrected_graph_retains_identical_reliable_neighbors():
    features = torch.ones(3, 4)
    graph = ReliableDomainGraph(4)
    _, adjacency = graph(features, torch.ones(3))
    assert torch.count_nonzero(adjacency) == 6
    assert torch.allclose(adjacency, torch.ones(3, 3) - torch.eye(3))
