from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from torch import nn


def attach_lora(model: nn.Module, rank: int, alpha: int, dropout: float, target_modules: list[str]) -> nn.Module:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as error:
        raise ImportError("Install the optional training dependencies to attach LoRA modules.") from error
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, config)


def named_lora_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    return {name: value for name, value in model.named_parameters() if "lora_" in name and value.requires_grad}


def parameter_depth_groups(
    parameters: Mapping[str, nn.Parameter],
    boundaries: tuple[int, ...] = (8, 24, 32),
) -> dict[str, int]:
    groups: dict[str, int] = {}
    for name in parameters:
        match = re.search(r"layers\.(\d+)", name)
        if match is None:
            groups[name] = len(boundaries) - 1
            continue
        one_based_depth = int(match.group(1)) + 1
        groups[name] = next((index for index, boundary in enumerate(boundaries) if one_based_depth <= boundary), len(boundaries) - 1)
    return groups

