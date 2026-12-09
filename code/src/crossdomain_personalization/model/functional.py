from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.func import functional_call


def causal_lm_loss(model: torch.nn.Module, parameters: Mapping[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    labels = batch.get("labels")
    if labels is None or labels.ndim != 2 or not torch.any(labels[:, 1:] != -100):
        raise ValueError("Causal-LM batches require at least one supervised response token.")
    output = functional_call(model, parameters, (), batch, strict=False)
    if output.loss.ndim != 0 or not torch.isfinite(output.loss):
        raise ValueError("The causal-LM loss must be a finite scalar.")
    return output.loss


def per_example_causal_lm_losses(model, parameters, batch):
    size = batch["labels"].shape[0]
    examples = []
    for index in range(size):
        item = {}
        for name, value in batch.items():
            if not isinstance(value, torch.Tensor) or value.ndim == 0:
                item[name] = value
            elif name == "domain_tokens" and value.ndim == 2:
                item[name] = value
            elif value.shape[0] == size:
                item[name] = value[index:index + 1]
            else:
                raise ValueError(f"Unrecognized shared tensor in batch: {name}.")
        examples.append(causal_lm_loss(model, parameters, item))
    return examples
