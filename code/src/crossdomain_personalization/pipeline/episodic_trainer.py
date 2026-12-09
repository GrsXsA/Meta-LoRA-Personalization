from __future__ import annotations

import torch
from torch import nn

from ..adaptation.meta_learner import MetaLoRA
from ..adaptation.statistics import diagonal_empirical_fisher, normalized_predictive_entropy
from ..model.conditioning import ConditionedGenerator
from ..model.functional import causal_lm_loss, per_example_causal_lm_losses
from ..model.lora import named_lora_parameters, parameter_depth_groups
from .conditioning import DomainConditioner, attention_projections


def conditioned_batch(generator: ConditionedGenerator, batch: dict[str, torch.Tensor], tokens: torch.Tensor):
    inputs = {name: value for name, value in batch.items() if name != "labels"}
    return generator.build_inputs(inputs, tokens, labels=batch.get("labels"))


def support_statistics(model, parameters, batch, fisher_floor: float):
    output = model(**batch)
    entropy = normalized_predictive_entropy(output.logits[:, :-1], batch["labels"][:, 1:] != -100)
    losses = per_example_causal_lm_losses(model, parameters, batch)
    fisher = diagonal_empirical_fisher(parameters, losses, floor=fisher_floor)
    return entropy, fisher


class EpisodicTrainer:
    def __init__(self, model: nn.Module, meta_learner: MetaLoRA, optimizer: torch.optim.Optimizer,
                 depth_boundaries: tuple[int, ...], conditioner: DomainConditioner | None = None,
                 tokenizer=None, fisher_floor: float = 1e-8, gradient_clip: float = 1.0):
        self.model = model
        self.meta_learner = meta_learner
        self.optimizer = optimizer
        self.depth_boundaries = depth_boundaries
        self.conditioner = conditioner
        self.generator = ConditionedGenerator(model, tokenizer)
        self.fisher_floor = fisher_floor
        self.gradient_clip = gradient_clip

    def episode_loss(self, support: dict[str, torch.Tensor], query: dict[str, torch.Tensor],
                     episode: dict | None = None, *, auxiliary: bool = True):
        parameters = named_lora_parameters(self.model)
        if not parameters:
            raise ValueError("The model must contain trainable LoRA parameters.")
        groups = parameter_depth_groups(parameters, self.depth_boundaries)
        support_size = support["input_ids"].shape[0]
        diagnostics = {}
        auxiliary_loss = next(iter(parameters.values())).new_zeros(())
        if self.conditioner is not None:
            if episode is None:
                raise ValueError("Conditioned training requires episode metadata.")
            _, tokens, _ = self.conditioner.episode(episode, source_training=True)
            statistics_batch = conditioned_batch(self.generator, support, tokens.detach())
            support = conditioned_batch(self.generator, support, tokens)
            query = conditioned_batch(self.generator, query, tokens)
            if auxiliary:
                q_proj, k_proj, head_dim = attention_projections(self.model)
                auxiliary_loss, diagnostics = self.conditioner.auxiliary_loss(episode, q_proj, k_proj, head_dim)
        else:
            statistics_batch = support
        entropy, fisher = support_statistics(self.model, parameters, statistics_batch, self.fisher_floor)
        query_loss = self.meta_learner.meta_loss(
            parameters, lambda state: causal_lm_loss(self.model, state, support),
            lambda state: causal_lm_loss(self.model, state, query), fisher, groups, entropy,
            support_size, first_order=False,
        )
        total = query_loss + auxiliary_loss
        diagnostics.update(query=float(query_loss.detach()), total=float(total.detach()), entropy=float(entropy))
        return total, diagnostics

    def train_episode(self, support, query, episode=None) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        loss, _ = self.episode_loss(support, query, episode)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite episodic objective.")
        loss.backward()
        self.step()
        return float(loss.detach())

    def step(self):
        parameters = [parameter for group in self.optimizer.param_groups for parameter in group["params"]]
        norm = torch.nn.utils.clip_grad_norm_(parameters, self.gradient_clip, error_if_nonfinite=True)
        self.optimizer.step()
        return float(norm)
