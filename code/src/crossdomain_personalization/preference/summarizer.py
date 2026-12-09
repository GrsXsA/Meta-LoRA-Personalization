from __future__ import annotations

import random
from collections.abc import Sequence
from numbers import Integral
from typing import Any

import torch
from torch import nn


def perturb_history(
    interactions: Sequence[str],
    seed: int,
    keep_probability: float = 0.75,
    mask_probability: float = 0.10,
) -> list[str]:
    rng = random.Random(seed)
    selected = [item for item in interactions if rng.random() < keep_probability]
    if not selected and interactions:
        selected = [rng.choice(list(interactions))]
    perturbed = ["[MASKED]" if rng.random() < mask_probability else item for item in selected]
    rng.shuffle(perturbed)
    return perturbed


class PreferenceSummarizer(nn.Module):
    instruction = (
        "Summarize only repeatedly supported, domain-transferable user preferences. "
        "Cover desired detail, reasoning, evidence use, presentation, interaction style, "
        "and explicit negative constraints. Exclude identifiers and incidental topics."
    )

    def __init__(self, policy: nn.Module, tokenizer: Any, max_input_length: int = 2048):
        super().__init__()
        if not isinstance(max_input_length, Integral) or isinstance(max_input_length, bool) or max_input_length < 1:
            raise ValueError("max_input_length must be a positive integer.")
        self.policy = policy
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length

    def build_input(self, history: Sequence[str]) -> str:
        evidence = "\n".join(f"- {item}" for item in history)
        return f"{self.instruction}\n\nInteraction history:\n{evidence}\n\nPreference profile:"

    def _input_budget(self, max_new_tokens: int, max_input_length: int | None) -> int:
        requested = self.max_input_length if max_input_length is None else max_input_length
        for name, value in (("max_new_tokens", max_new_tokens), ("max_input_length", requested)):
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        caps = [getattr(self.tokenizer, "model_max_length", None)]
        config = getattr(self.policy, "config", None)
        for item in (config, getattr(config, "text_config", None)):
            caps.extend(getattr(item, key, None) for key in ("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length"))
        # Hugging Face uses a huge sentinel when the tokenizer has no context cap.
        context_caps = [int(cap) for cap in caps if isinstance(cap, Integral) and 0 < cap < 1_000_000_000]
        return min(requested, min(context_caps) - max_new_tokens) if context_caps else requested

    def _encode_recent_history(self, history: Sequence[str], budget: int) -> dict[str, torch.Tensor]:
        prefix = self.tokenizer.encode(f"{self.instruction}\n\nInteraction history:\n", add_special_tokens=True)
        suffix = self.tokenizer.encode("\n\nPreference profile:", add_special_tokens=False)
        remaining = budget - len(prefix) - len(suffix)
        if remaining < 1:
            raise ValueError("The context budget cannot fit the full instructions, history evidence, and requested generation.")
        recent = []
        # Input order is oldest to newest; the boundary entry retains its suffix.
        for item in reversed(history):
            if not isinstance(item, str):
                raise ValueError("History entries must be strings ordered oldest to newest.")
            tokens = self.tokenizer.encode(f"- {item}\n", add_special_tokens=False)
            recent.append(tokens[-remaining:])
            remaining -= min(len(tokens), remaining)
            if remaining == 0:
                break
        evidence = [token for entry in reversed(recent) for token in entry]
        ids = torch.tensor([prefix + evidence + suffix], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    @torch.no_grad()
    def summarize(self, history: Sequence[str], max_new_tokens: int = 400, *, max_input_length: int | None = None) -> str:
        """Summarize recent observed history within the input and generation budgets."""
        if not history:
            return "No stable user preferences are available."
        if isinstance(history, str):
            raise ValueError("History must be a sequence of interactions, not a single string.")
        inputs = self._encode_recent_history(history, self._input_budget(max_new_tokens, max_input_length))
        device = getattr(self.policy, "device", None)
        if device is None:
            parameter = next(self.policy.parameters(), None)
            device = parameter.device if parameter is not None else torch.device("cpu")
        inputs = {name: value.to(device) for name, value in inputs.items()}
        output = self.policy.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        continuation = output[0, inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(continuation, skip_special_tokens=True).strip()
