import torch

from crossdomain_personalization.adaptation.objective import EvidenceCalibratedObjective, GroupVariances


def test_evidence_weight_decreases_with_support_size_and_increases_with_entropy():
    objective = EvidenceCalibratedObjective(1.0)
    low_evidence = objective.evidence_weight(1, torch.tensor(0.8))
    more_examples = objective.evidence_weight(5, torch.tensor(0.8))
    lower_entropy = objective.evidence_weight(1, torch.tensor(0.2))
    assert low_evidence > more_examples
    assert low_evidence > lower_entropy


def test_fisher_weights_sensitive_directions():
    objective = EvidenceCalibratedObjective(1.0)
    variance = GroupVariances((0.05,))()
    parameters = {"p": torch.tensor([1.0, 1.0], requires_grad=True)}
    prior = {"p": torch.zeros(2)}
    loss, terms = objective(torch.tensor(0.0), parameters, prior, {"p": torch.tensor([4.0, 1.0])}, {"p": 0}, variance, torch.tensor(0.0), 1)
    assert torch.isclose(loss, terms["anchor"])
    assert terms["anchor"] > 0


def test_group_variances_stay_inside_bounds():
    module = GroupVariances((0.05, 0.15, 0.08), 0.001, 0.25)
    values = module()
    assert torch.all(values > 0.001) and torch.all(values < 0.25)

