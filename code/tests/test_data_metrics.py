import numpy as np

from crossdomain_personalization.data.splits import nested_support_indices
from crossdomain_personalization.evaluation.metrics import calibrated_composite_score, cross_domain_degradation, personal_gap, win_rate


def test_nested_support_sets():
    indices = nested_support_indices(10, (0, 1, 3, 5, 10), 42)
    assert set(indices[1]).issubset(indices[3])
    assert set(indices[3]).issubset(indices[5])


def test_metrics():
    assert win_rate(["win", "tie", "loss"]) == 50.0
    assert calibrated_composite_score([2], [1], [2]) == 1.7
    assert cross_domain_degradation(80.0, {"a": 70.0, "b": 74.0}) == 8.0
    generated = np.array([[1.0, 0.0]])
    assert personal_gap(generated, generated, np.array([[0.0, 1.0]])) == 1.0



def test_quality_scores_reject_nan_and_non_normalized_weights():
    import pytest
    with pytest.raises(ValueError, match="finite"):
        calibrated_composite_score([float("nan")], [1], [1])
    with pytest.raises(ValueError, match="sum to one"):
        calibrated_composite_score([1], [1], [1], weights=(1, 1, 1))
