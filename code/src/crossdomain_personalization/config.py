from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LoRAConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])


@dataclass
class AdaptationConfig:
    inner_steps: int = 5
    inner_lr: float = 1e-4
    target_lr: float = 5e-3
    outer_lr: float = 5e-5
    entropy_alpha: float = 1.0
    fisher_floor: float = 1e-8
    variance_bounds: tuple[float, float] = (1e-3, 0.25)
    variance_initialization: tuple[float, ...] = (0.05, 0.15, 0.08)
    depth_boundaries: tuple[int, ...] = (8, 24, 32)


@dataclass
class DomainConfig:
    representation_dim: int = 256
    distance_temperature: float = 0.10
    barycenter_regularization: float = 0.05
    barycenter_iterations: int = 20
    composition_weight: float = 1.0
    neighborhood_weight: float = 1.0
    topology_weight: float = 0.1
    candidate_count: int = 5
    edge_threshold: float = 0.65
    reliability_temperature: float = 0.10
    retrieval_temperature: float = 0.10
    uncertainty_temperature: float = 0.20
    retrieval_prior_weight: float = 0.5
    soft_token_count: int = 1
    projector_bottleneck: int = 128
    attention_alignment_weight: float = 0.5


@dataclass
class TrainingConfig:
    weight_decay: float = 0.005
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_ratio: float = 0.05
    maximum_epochs: int = 20
    early_stopping_patience: int = 3
    effective_batch_size: int = 64
    gradient_clip: float = 1.0
    support_sizes: tuple[int, ...] = (1, 3, 5, 10)
    precision: str = "bfloat16"
    optimizer: str = "AdamW"
    scheduler: str = "cosine"


@dataclass
class ExperimentConfig:
    seed: int = 42
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    max_length: int = 2048
    max_new_tokens: int = 512
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    adaptation: AdaptationConfig = field(default_factory=AdaptationConfig)
    domain: DomainConfig = field(default_factory=DomainConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _merge_dataclass(cls: type, values: dict[str, Any] | None):
    values = values or {}
    return cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    config = ExperimentConfig(
        seed=raw.get("seed", 42),
        model_id=raw.get("model_id", ExperimentConfig.model_id),
        max_length=raw.get("max_length", 2048),
        max_new_tokens=raw.get("max_new_tokens", 512),
        lora=_merge_dataclass(LoRAConfig, raw.get("lora")),
        adaptation=_merge_dataclass(AdaptationConfig, raw.get("adaptation")),
        domain=_merge_dataclass(DomainConfig, raw.get("domain")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
    )


    if len(config.adaptation.depth_boundaries) != len(config.adaptation.variance_initialization):
        raise ValueError("Depth boundaries and variance groups must have the same length.")
    if tuple(sorted(set(config.adaptation.depth_boundaries))) != tuple(config.adaptation.depth_boundaries):
        raise ValueError("Depth boundaries must be strictly increasing.")
    if config.adaptation.inner_steps < 1 or min(config.adaptation.inner_lr, config.adaptation.target_lr, config.adaptation.outer_lr) <= 0:
        raise ValueError("Adaptation steps and learning rates must be positive.")
    if config.max_length <= config.domain.soft_token_count + 2:
        raise ValueError("max_length must leave room for text and soft tokens.")
    if config.training.effective_batch_size < 1 or config.training.maximum_epochs < 1:
        raise ValueError("Training batch size and epoch count must be positive.")
    if config.training.optimizer != "AdamW" or config.training.scheduler != "cosine":
        raise ValueError("The pipeline supports AdamW and cosine scheduling.")
    return config
