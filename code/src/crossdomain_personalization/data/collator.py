from __future__ import annotations

from typing import Any

import torch


class ConditionedCausalCollator:
    def __init__(self, tokenizer: Any, max_length: int = 2048):
        if max_length < 2:
            raise ValueError("The context budget must allow a conditioning and response token.")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, rows: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        if not rows:
            raise ValueError("Cannot collate an empty batch.")
        sequences, targets, positions = [], [], []
        for row in rows:
            # Separate segments keep supervision and soft-token boundaries exact.
            prefix = self.tokenizer(f"User preferences:\n{row['preference_prompt']}\n\n", add_special_tokens=True)["input_ids"]
            query = self.tokenizer(f"Query:\n{row['query']}\n\nResponse:\n", add_special_tokens=False)["input_ids"]
            response = self.tokenizer(row["response"], add_special_tokens=False)["input_ids"]
            if not response:
                raise ValueError("Each training interaction must contain response tokens.")
            eos = getattr(self.tokenizer, "eos_token_id", None)
            if eos is not None and response[-1] != eos:
                response = response + [eos]
            prompt = prefix + query
            if len(prompt) >= self.max_length:
                raise ValueError("The prompt leaves no room for response supervision; shorten the prompt or increase max_length.")
            ids = (prompt + response)[:self.max_length]
            sequences.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
            targets.append([-100] * len(prompt) + ids[len(prompt):])
            positions.append(len(prefix))
        encoded = dict(self.tokenizer.pad(sequences, padding=True, return_tensors="pt"))
        labels = torch.full_like(encoded["input_ids"], -100)
        boundaries = []
        left_padding = getattr(self.tokenizer, "padding_side", "right") == "left"
        for i, target in enumerate(targets):
            offset = labels.shape[1] - len(target) if left_padding else 0
            labels[i, offset:offset + len(target)] = torch.tensor(target, device=labels.device, dtype=labels.dtype)
            boundaries.append(offset + positions[i])
        encoded["labels"] = labels.masked_fill(encoded["attention_mask"] == 0, -100)
        encoded["domain_token_positions"] = torch.tensor(boundaries, dtype=torch.long, device=labels.device)
        return encoded
