from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

from ..adaptation.meta_learner import MetaLoRA


@dataclass
class PriorCondition:
    preference_prompt: str
    domain_tokens: torch.Tensor


class InferencePipeline:
    def __init__(self, summarizer, evidence_encoder, composer, projector, meta_learner: MetaLoRA):
        self.summarizer = summarizer
        self.evidence_encoder = evidence_encoder
        self.composer = composer
        self.projector = projector
        self.meta_learner = meta_learner

    @torch.no_grad()
    def construct_priors(
        self,
        history: Sequence[str],
        description_embedding: torch.Tensor,
        source_anchors: torch.Tensor,
        source_bank: torch.Tensor,
        source_reliability: torch.Tensor,
        support_input_embeddings: torch.Tensor | None,
    ) -> PriorCondition:
        prompt = self.summarizer.summarize(history)
        evidence, reliability = self.evidence_encoder(description_embedding, source_anchors, source_bank, support_input_embeddings)
        indices, confidence = self.composer.retrieve(evidence, source_bank, source_reliability, 1.0 - reliability)
        composed, _ = self.composer(evidence, source_bank, indices, confidence)
        return PriorCondition(prompt, self.projector(composed))

    def adapt(
        self,
        parameters: Mapping[str, torch.Tensor],
        support_loss: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
        fisher: Mapping[str, torch.Tensor],
        groups: Mapping[str, int],
        entropy: torch.Tensor,
        support_size: int,
    ) -> dict[str, torch.Tensor]:
        if support_size == 0:
            return dict(parameters)
        return self.meta_learner.adapt(parameters, support_loss, fisher, groups, entropy, support_size, create_graph=False)

