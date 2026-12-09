import torch

from crossdomain_personalization.domain.composition import TargetConditionedComposer


def test_batched_target_retrieval_matches_individual_calls():
    torch.manual_seed(7)
    composer = TargetConditionedComposer(4, 3, candidate_count=3)
    targets = torch.randn(2, 4)
    bank = torch.randn(5, 4)
    reliability = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5])
    uncertainties = torch.tensor([0.2, 0.7])
    indices, weights = composer.retrieve(targets, bank, reliability, uncertainties)
    for row in range(2):
        expected_indices, expected_weights = composer.retrieve(targets[row], bank, reliability, uncertainties[row])
        assert torch.equal(indices[row], expected_indices)
        assert torch.allclose(weights[row], expected_weights)
    assert torch.allclose(weights.sum(-1), torch.ones(2))
