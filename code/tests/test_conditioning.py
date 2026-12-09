import pytest
import torch

from crossdomain_personalization.model.conditioning import ConditionedGenerator, prepend_soft_tokens


class CapturingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(12, 4)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, **kwargs):
        return kwargs


@pytest.mark.parametrize("shared_prefix", [True, False])
def test_soft_token_prefix_masks_labels_for_shared_and_batched_tokens(shared_prefix):
    generator = ConditionedGenerator(CapturingModel(), None)
    inputs = {"input_ids": torch.ones(2, 5, dtype=torch.long), "attention_mask": torch.ones(2, 5, dtype=torch.long)}
    tokens = torch.zeros(3, 4) if shared_prefix else torch.zeros(2, 3, 4)
    result = generator.forward_with_domain_tokens(inputs, tokens, labels=inputs["input_ids"])
    assert result["inputs_embeds"].shape == (2, 8, 4)
    assert result["attention_mask"].shape == (2, 8)
    assert result["labels"].shape == (2, 8)
    assert torch.all(result["labels"][:, :3] == -100)
    assert torch.equal(result["labels"][:, 3:], inputs["input_ids"])


def test_soft_tokens_preserve_gradient_and_match_embedding_dtype():
    tokens = torch.ones(3, 4, dtype=torch.float64, requires_grad=True)
    combined, mask = prepend_soft_tokens(torch.zeros(2, 5, 4), torch.ones(2, 5, dtype=torch.long), tokens)
    combined.sum().backward()
    assert combined.dtype == torch.float32
    assert torch.all(tokens.grad == 2)
    assert mask.shape == (2, 8)


def test_soft_tokens_reject_mismatched_hidden_dimensions():
    with pytest.raises(ValueError, match="dimensions"):
        prepend_soft_tokens(torch.zeros(2, 5, 4), torch.ones(2, 5), torch.zeros(3, 6))
