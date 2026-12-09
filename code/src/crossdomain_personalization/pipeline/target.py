from __future__ import annotations

from contextlib import contextmanager

import torch

from ..adaptation.meta_learner import MetaLoRA
from ..adaptation.objective import EvidenceCalibratedObjective, GroupVariances
from ..data.collator import ConditionedCausalCollator
from ..model.conditioning import ConditionedGenerator
from ..model.functional import causal_lm_loss
from ..model.lora import named_lora_parameters, parameter_depth_groups
from .episodes import validate_episode
from .episodic_trainer import conditioned_batch, support_statistics


@contextmanager
def temporary_parameters(parameters, adapted):
    original = {name: value.detach().clone() for name, value in parameters.items()}
    try:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(adapted[name])
        yield
    finally:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(original[name])


class TargetAdapter:
    def __init__(self, model, tokenizer, conditioner, variances: GroupVariances, config):
        self.model = model
        self.tokenizer = tokenizer
        self.conditioner = conditioner
        self.config = config
        self.generator = ConditionedGenerator(model, tokenizer)
        self.collator = ConditionedCausalCollator(tokenizer, config.max_length - config.domain.soft_token_count)
        self.meta = MetaLoRA(EvidenceCalibratedObjective(config.adaptation.entropy_alpha), variances,
                            config.adaptation.inner_steps, config.adaptation.target_lr)
        self.conditioner.eval().requires_grad_(False)
        variances.requires_grad_(False)
        self.model.eval()

    def run(self, episode: dict) -> dict:
        validate_episode(episode, self.conditioner.bank.anchors.shape[-1], training=False)
        device = next(self.model.parameters()).device
        with torch.no_grad():
            _, tokens, _ = self.conditioner.episode(episode, source_training=False)
        parameters = named_lora_parameters(self.model)
        if not parameters:
            raise ValueError("Target adaptation requires a trainable LoRA adapter.")
        support_size = len(episode.get("support", []))
        if support_size:
            rows = [{**row, "preference_prompt": episode["preference_prompt"]} for row in episode["support"]]
            batch = {name: value.to(device) for name, value in self.collator(rows).items()}
            batch = conditioned_batch(self.generator, batch, tokens)
            entropy, fisher = support_statistics(self.model, parameters, batch, self.config.adaptation.fisher_floor)
            adapted = self.meta.adapt(parameters, lambda state: causal_lm_loss(self.model, state, batch), fisher,
                                      parameter_depth_groups(parameters, self.config.adaptation.depth_boundaries),
                                      entropy, support_size, create_graph=False)
            adapted = {name: value.detach() for name, value in adapted.items()}
        else:
            entropy = None
            adapted = {name: value.detach() for name, value in parameters.items()}
        outputs = []
        with temporary_parameters(parameters, adapted), torch.no_grad():
            for row in episode["query"]:
                inputs = self.generator.encode_text(episode["preference_prompt"], row["query"],
                                                    self.config.max_length - self.config.domain.soft_token_count)
                inputs = {name: value.to(device) for name, value in inputs.items()}
                prepared = self.generator.build_inputs(inputs, tokens)
                generated = self.model.generate(**prepared, do_sample=False,
                                                max_new_tokens=self.config.max_new_tokens,
                                                pad_token_id=self.tokenizer.pad_token_id,
                                                eos_token_id=self.tokenizer.eos_token_id,
                                                use_cache=True)
                outputs.append({"interaction_id": row["interaction_id"], "query": row["query"],
                                "response": self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()})
        return {"user_id": episode["user_id"], "domain": episode["domain"], "support_size": support_size,
                "support_entropy": None if entropy is None else float(entropy), "generations": outputs}
