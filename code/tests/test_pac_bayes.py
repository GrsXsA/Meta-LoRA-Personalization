import math

import torch

from crossdomain_personalization.adaptation.pac_bayes import bounded_nll, gaussian_mean_kl, linearized_complexity_weight, pac_bayes_radius


def test_bounded_nll_is_monotone_and_bounded():
    values = bounded_nll(torch.tensor([0.0, 1.0, 10.0]), 5.0)
    assert torch.all(values >= 0) and torch.all(values < 1)
    assert torch.all(values[1:] > values[:-1])


def test_shared_covariance_gaussian_kl():
    parameters = {"p": torch.tensor([2.0, -1.0])}
    prior = {"p": torch.tensor([1.0, 1.0])}
    result = gaussian_mean_kl(parameters, prior, {"p": 0.5})
    assert torch.isclose(result, torch.tensor(5.0))


def test_linearization_upper_bounds_radius_parameter_term():
    support_size, beta = 5, 0.7
    kl = torch.tensor(2.3)
    delta = 0.05
    confidence = math.log((support_size + 1) / delta)
    upper = linearized_complexity_weight(support_size, beta) * (kl + confidence) + beta / 2
    assert pac_bayes_radius(kl, support_size, delta) <= upper + 1e-6
