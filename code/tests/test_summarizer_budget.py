from types import SimpleNamespace

import pytest
import torch
from torch import nn

from crossdomain_personalization.preference.summarizer import PreferenceSummarizer


class CharacterTokenizer:
    model_max_length = 10**30

    def __init__(self):
        self.encoded_texts = []

    def encode(self, text, add_special_tokens=True):
        self.encoded_texts.append(text)
        return ([1] if add_special_tokens else []) + [ord(character) + 2 for character in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(int(token) - 2) for token in tokens if token > 1)


class CapturingPolicy(nn.Module):
    def __init__(self, context_length=420):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=context_length)
        self.calls = []

    def generate(self, input_ids, attention_mask, do_sample, max_new_tokens):
        assert input_ids.shape[1] + max_new_tokens <= self.config.max_position_embeddings
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        assert not do_sample
        self.calls.append(input_ids.clone())
        return torch.cat((input_ids, torch.tensor([[ord("O") + 2, ord("K") + 2]])), dim=1)


def test_oversized_history_preserves_instructions_and_recent_evidence():
    tokenizer = CharacterTokenizer()
    policy = CapturingPolicy()
    summarizer = PreferenceSummarizer(policy, tokenizer)
    history = [f"Old item {index}" for index in range(10000)] + ["Newest preference: concise evidence."]
    assert summarizer.summarize(history, max_new_tokens=60) == "OK"
    prompt = tokenizer.decode(policy.calls[-1][0])
    assert prompt.startswith(summarizer.instruction + "\n\nInteraction history:\n")
    assert prompt.endswith("\n\nPreference profile:")
    assert "Newest preference: concise evidence." in prompt
    assert "Old item 0" not in prompt
    assert len(tokenizer.encoded_texts) < 20
    summarizer.summarize(history, max_new_tokens=60)
    assert torch.equal(policy.calls[0], policy.calls[1])


def test_model_tokenizer_and_explicit_input_caps_are_all_respected():
    tokenizer = CharacterTokenizer()
    tokenizer.model_max_length = 400
    policy = CapturingPolicy(600)
    summarizer = PreferenceSummarizer(policy, tokenizer, max_input_length=380)
    summarizer.summarize(["x" * 1000 + "recent"], max_new_tokens=40)
    assert policy.calls[-1].shape[1] == 360
    assert "recent" in tokenizer.decode(policy.calls[-1][0])
    summarizer.summarize(["x" * 1000], max_new_tokens=40, max_input_length=330)
    assert policy.calls[-1].shape[1] == 330


def test_empty_history_keeps_neutral_profile_without_model_call():
    tokenizer = CharacterTokenizer()
    policy = CapturingPolicy(1)
    summarizer = PreferenceSummarizer(policy, tokenizer)
    assert summarizer.summarize([]) == "No stable user preferences are available."
    assert not policy.calls and not tokenizer.encoded_texts


def test_insufficient_context_fails_before_generation_instead_of_cutting_instructions():
    policy = CapturingPolicy(300)
    summarizer = PreferenceSummarizer(policy, CharacterTokenizer())
    with pytest.raises(ValueError, match="full instructions"):
        summarizer.summarize(["some evidence"], max_new_tokens=200)
    with pytest.raises(ValueError, match="positive integer"):
        summarizer.summarize(["some evidence"], max_new_tokens=0)
    assert not policy.calls
