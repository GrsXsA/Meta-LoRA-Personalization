from __future__ import annotations

from typing import Any

import torch
from torch import nn


def insert_soft_tokens(token_embeddings, attention_mask, soft_tokens, positions=None, labels=None):
    """Insert domain tokens at each example's preference/query boundary."""
    if token_embeddings.ndim != 3 or attention_mask.shape != token_embeddings.shape[:2]:
        raise ValueError("Embeddings and mask must have shapes [batch, length, hidden] and [batch, length].")
    batch, length, hidden = token_embeddings.shape
    if soft_tokens.ndim == 2:
        soft_tokens = soft_tokens.unsqueeze(0).expand(batch, -1, -1)
    if soft_tokens.ndim != 3 or soft_tokens.shape[0] != batch or soft_tokens.shape[2] != hidden:
        raise ValueError("Soft-token batch and hidden dimensions must match embeddings.")
    soft_tokens = soft_tokens.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
    if positions is None:
        positions = torch.zeros(batch, dtype=torch.long, device=token_embeddings.device)
    positions = torch.as_tensor(positions, device=token_embeddings.device)
    if positions.shape != (batch,) or torch.any(positions != positions.long()) or torch.any((positions < 0) | (positions > length)):
        raise ValueError("Insertion positions must be one valid integer per example.")
    if labels is not None and labels.shape != attention_mask.shape:
        raise ValueError("Labels must match the input [batch, length] shape.")
    token_count = soft_tokens.shape[1]
    embeddings, masks, targets = [], [], []
    for row, offset in enumerate(positions.tolist()):
        offset = int(offset)
        embeddings.append(torch.cat((token_embeddings[row, :offset], soft_tokens[row], token_embeddings[row, offset:])))
        masks.append(torch.cat((attention_mask[row, :offset], attention_mask.new_ones(token_count), attention_mask[row, offset:])))
        if labels is not None:
            target = labels[row].masked_fill(attention_mask[row] == 0, -100)
            targets.append(torch.cat((target[:offset], target.new_full((token_count,), -100), target[offset:])))
    return torch.stack(embeddings), torch.stack(masks), torch.stack(targets) if labels is not None else None


def prepend_soft_tokens(token_embeddings, attention_mask, soft_tokens):
    embeddings, mask, _ = insert_soft_tokens(token_embeddings, attention_mask, soft_tokens)
    return embeddings, mask


class ConditionedGenerator(nn.Module):
    def __init__(self, model: nn.Module, tokenizer: Any = None):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer

    @property
    def config(self):
        return self.model.config

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def encode_text(self, preference_prompt: str, query: str, max_length: int) -> dict[str, torch.Tensor]:
        prefix = self.tokenizer(f"User preferences:\n{preference_prompt}\n\n", add_special_tokens=True)["input_ids"]
        query_ids = self.tokenizer(f"Query:\n{query}\n\nResponse:\n", add_special_tokens=False)["input_ids"]
        if len(prefix) >= max_length:
            raise ValueError("Preference prefix exhausts the context budget.")
        ids = (prefix + query_ids)[:max_length]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                "domain_token_positions": torch.tensor([len(prefix)])}

    def build_inputs(self, inputs, domain_tokens, labels=None):
        labels = inputs.get("labels") if labels is None else labels
        mask = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))
        if domain_tokens is None:
            result = {"input_ids": inputs["input_ids"], "attention_mask": mask}
            if labels is not None:
                result["labels"] = labels.masked_fill(mask == 0, -100)
            return result
        embeddings = self.model.get_input_embeddings()(inputs["input_ids"])
        combined, mask, labels = insert_soft_tokens(embeddings, mask, domain_tokens, inputs.get("domain_token_positions"), labels)
        result = {"inputs_embeds": combined, "attention_mask": mask}
        if labels is not None:
            result["labels"] = labels
        return result

    def forward(self, input_ids, attention_mask=None, labels=None, domain_tokens=None, domain_token_positions=None, **kwargs):
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids) if attention_mask is None else attention_mask}
        if domain_token_positions is not None:
            inputs["domain_token_positions"] = domain_token_positions
        return self.model(**self.build_inputs(inputs, domain_tokens, labels), **kwargs)

    def forward_with_domain_tokens(self, inputs, domain_tokens, **kwargs):
        labels = kwargs.pop("labels", inputs.get("labels"))
        return self.model(**self.build_inputs(inputs, domain_tokens, labels), **kwargs)
