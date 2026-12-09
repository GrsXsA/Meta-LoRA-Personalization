import numpy as np
import pytest
import torch

from crossdomain_personalization.adaptation.meta_learner import MetaLoRA
from crossdomain_personalization.adaptation.objective import EvidenceCalibratedObjective, GroupVariances
from crossdomain_personalization.adaptation.statistics import diagonal_empirical_fisher, normalized_predictive_entropy
from crossdomain_personalization.data.collator import ConditionedCausalCollator
from crossdomain_personalization.data.schema import Interaction
from crossdomain_personalization.data.splits import build_domain_splits, make_episodes, make_nested_episodes
from crossdomain_personalization.domain.composition import TargetConditionedComposer, TargetEvidenceEncoder
from crossdomain_personalization.domain.graph import ReliableDomainGraph
from crossdomain_personalization.domain.projector import attention_relations, linear_cka, TopologyPreservingProjector
from crossdomain_personalization.domain.reliability import reliability_adjusted_edges
from crossdomain_personalization.evaluation.statistics import paired_bootstrap_interval, paired_values_by_id, wilcoxon_holm
from crossdomain_personalization.model.conditioning import ConditionedGenerator


def _meta_loss(module, first_order=False):
    parameters = {"p": torch.tensor([0.2], requires_grad=True)}
    return module.meta_loss(parameters, lambda q: (q["p"] - 1).square().mean(),
                            lambda q: (q["p"] - 2).square().mean(), {"p": torch.ones(1)},
                            {"p": 0}, torch.tensor(0.5), 5, first_order=first_order)


def test_second_order_variance_gradient_matches_finite_difference():
    variance = GroupVariances((0.1,))
    meta = MetaLoRA(EvidenceCalibratedObjective(), variance, inner_steps=5, inner_lr=0.01)
    gradient = torch.autograd.grad(_meta_loss(meta), variance.rho)[0].item()
    original = variance.rho.detach().clone()
    values = []
    for delta in [-0.01, 0.01]:
        with torch.no_grad():
            variance.rho.copy_(original + delta)
        values.append(_meta_loss(meta).item())
    with torch.no_grad():
        variance.rho.copy_(original)
    assert abs(gradient) > 1e-4
    assert gradient == pytest.approx((values[1] - values[0]) / 0.02, rel=0.01)


def test_first_order_cannot_silently_skip_variance_learning():
    meta = MetaLoRA(EvidenceCalibratedObjective(), GroupVariances((0.1,)))
    with pytest.raises(ValueError, match="First-order"):
        _meta_loss(meta, first_order=True)
    meta.group_variances.requires_grad_(False)
    assert torch.isfinite(_meta_loss(meta, first_order=True))


def test_fisher_averages_squared_per_example_gradients():
    p = torch.tensor([0.0], requires_grad=True)
    fisher = diagonal_empirical_fisher({"p": p}, [(p - 1).square().sum(), (p + 1).square().sum()])
    assert fisher["p"].item() == pytest.approx(4.0)
    assert not fisher["p"].requires_grad


def test_entropy_masks_unscored_positions():
    logits = torch.tensor([[[0.0, 0.0], [1000.0, -1000.0]]], requires_grad=True)
    value = normalized_predictive_entropy(logits, torch.tensor([[False, True]]))
    assert value.item() == pytest.approx(0.0)
    assert not value.requires_grad
    with pytest.raises(ValueError, match="nonempty"):
        normalized_predictive_entropy(logits, torch.zeros(1, 2, dtype=torch.bool))


def test_graph_affinity_can_retain_edges_and_has_correct_weights():
    distances = torch.tensor([[0.0, 0.02], [0.02, 0.0]])
    edges = reliability_adjusted_edges(distances, torch.tensor([1.0, 0.9]), 0.1, 0.65)
    assert edges[0, 1].item() == pytest.approx(0.9 * np.exp(-0.2), rel=1e-6)
    assert torch.equal(edges.diag(), torch.zeros(2))
    assert torch.count_nonzero(edges) == 2


def test_excluded_domain_never_influences_other_graph_nodes():
    graph = ReliableDomainGraph(2, edge_threshold=0.0)
    features = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.3, 0.7]])
    first, adjacency = graph(features, torch.ones(3), excluded_indices=[0])
    altered = features.clone()
    altered[0] = torch.tensor([-20.0, 5.0])
    second, _ = graph(altered, torch.ones(3), excluded_indices=[0])
    assert torch.allclose(first[1:], second[1:])
    assert not torch.any(adjacency[0]) and not torch.any(adjacency[:, 0])


def test_retrieval_exclusion_and_stable_small_temperature():
    composer = TargetConditionedComposer(2, 2, candidate_count=3)
    bank = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    indices, confidence = composer.retrieve(bank[0], bank, torch.ones(3), torch.tensor(0.0),
                                           base_temperature=1e-8, excluded_indices=[0])
    assert 0 not in indices.tolist()
    assert torch.isfinite(confidence).all()
    assert confidence.sum().item() == pytest.approx(1.0)


def test_target_evidence_confidence_uses_maximum_stream_reliability():
    encoder = TargetEvidenceEncoder(2)
    with torch.no_grad():
        for projection in [encoder.description_projection, encoder.support_projection]:
            projection.weight.copy_(torch.eye(2))
            projection.bias.zero_()
    _, desc = encoder(torch.tensor([1.0, 0.0]), torch.eye(2), torch.eye(2))
    result, combined = encoder(torch.tensor([1.0, 0.0]), torch.eye(2), torch.eye(2), torch.tensor([[0.0, 1.0]]))
    assert torch.allclose(combined, desc)
    assert torch.allclose(result, torch.tensor([0.5, 0.5]), atol=1e-6)


def test_gqa_relation_matches_head_pairs_and_only_updates_tokens():
    torch.manual_seed(4)
    query, key = torch.nn.Linear(8, 8, bias=False), torch.nn.Linear(8, 4, bias=False)
    tokens = torch.randn(3, 2, 8, requires_grad=True)
    relation = attention_relations(tokens, query, key, head_dim=2)
    q = query(tokens).reshape(3, 2, 4, 2).mean(1)
    k = key(tokens).reshape(3, 2, 2, 2).mean(1).repeat_interleave(2, dim=1)
    q, k = torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1)
    directed = torch.einsum("ihd,jhd->ij", q, k) / 4
    assert torch.allclose(relation, (directed + directed.T) / 2)
    relation.square().sum().backward()
    assert torch.isfinite(tokens.grad).all() and tokens.grad.abs().sum() > 0
    assert query.weight.grad is None and key.weight.grad is None
    with pytest.raises(ValueError, match="head_dim"):
        attention_relations(tokens, query, key)


def test_projector_loss_uses_frobenius_sum_but_reports_normalized_error():
    torch.manual_seed(2)
    projector = TopologyPreservingProjector(4, 5, 8)
    domains = torch.randn(3, 4)
    loss, metrics = projector.topology_loss(domains, projector(domains), torch.nn.Linear(8, 8), torch.nn.Linear(8, 4), 0.5, head_dim=2)
    assert loss.item() == pytest.approx(1 - metrics["cka"].item() + 0.5 * 9 * metrics["attention_relation_error"].item(), abs=1e-6)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in projector.parameters())


def test_degenerate_cka_has_finite_gradients():
    a = torch.ones(3, 4, requires_grad=True)
    value = linear_cka(a, torch.ones(3, 8))
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(a.grad).all()


class CharacterTokenizer:
    eos_token_id = 99
    def __init__(self, side="right"):
        self.padding_side = side
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": ([1] if add_special_tokens else []) + [2 + ord(c) % 80 for c in text]}
    def pad(self, rows, padding, return_tensors):
        length = max(len(row["input_ids"]) for row in rows)
        ids, masks = [], []
        for row in rows:
            n = length - len(row["input_ids"])
            if self.padding_side == "left":
                ids.append([0] * n + row["input_ids"])
                masks.append([0] * n + row["attention_mask"])
            else:
                ids.append(row["input_ids"] + [0] * n)
                masks.append(row["attention_mask"] + [0] * n)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}


@pytest.mark.parametrize("side", ["left", "right"])
def test_collator_masks_prompt_padding_and_records_domain_position(side):
    tokenizer = CharacterTokenizer(side)
    rows = [{"preference_prompt": "brief", "query": "q", "response": "abc"},
            {"preference_prompt": "longer preference", "query": "question", "response": "xy"}]
    batch = ConditionedCausalCollator(tokenizer)(rows)
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == -100)
    for index, row in enumerate(rows):
        expected = tokenizer(row["response"], add_special_tokens=False)["input_ids"] + [99]
        assert batch["labels"][index][batch["labels"][index] != -100].tolist() == expected
        assert batch["labels"][index, batch["domain_token_positions"][index]] == -100
    with pytest.raises(ValueError, match="no room"):
        ConditionedCausalCollator(tokenizer, max_length=5)(rows)


def test_domain_tokens_are_inserted_between_preference_and_query():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(10, 4)
        def get_input_embeddings(self):
            return self.embedding
        def forward(self, **kwargs):
            return kwargs
    model = ConditionedGenerator(Model())
    ids = torch.tensor([[1, 2, 3, 4]])
    tokens = torch.full((1, 2, 4), 9.0, requires_grad=True)
    result = model(ids, torch.ones_like(ids), ids, tokens, torch.tensor([2]))
    assert torch.all(result["inputs_embeds"][:, 2:4] == 9)
    assert result["labels"].tolist() == [[1, 2, -100, -100, 3, 4]]
    result["inputs_embeds"].sum().backward()
    assert torch.all(tokens.grad == 1)


def test_nested_episodes_hold_out_queries_before_sampling_support():
    records = [Interaction(str(i), "u", "d", "q", "a") for i in range(15)]
    episodes = make_nested_episodes(records, (0, 1, 3, 5), 3, 42)
    assert episodes[0][0].query == episodes[5][0].query
    assert episodes[1][0].support == episodes[5][0].support[:1]
    assert episodes[3][0].support == episodes[5][0].support[:3]
    assert set(episodes[5][0].support).isdisjoint(episodes[5][0].query)
    assert make_episodes(records, 1, 3, 42)[0].query == make_episodes(list(reversed(records)), 5, 3, 42)[0].query
    with pytest.raises(ValueError, match="unique"):
        build_domain_splits(records + records[:1], {"d"}, {"target"})


def test_paired_statistics_reject_broadcast_and_align_ids():
    with pytest.raises(ValueError, match="equally"):
        paired_bootstrap_interval([1, 2, 3], [0])
    with pytest.raises(ValueError, match="equally"):
        wilcoxon_holm({"x": ([1, 2, 3], [0])})
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_interval([1, np.nan], [0, 0])
    assert paired_values_by_id({"b": 2, "a": 1}, {"a": 10, "b": 20}) == ([1, 2], [10, 20])
