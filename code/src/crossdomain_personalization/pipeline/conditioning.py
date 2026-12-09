from __future__ import annotations

import math

import torch
from torch import nn

from ..config import DomainConfig
from ..domain.barycenter import sinkhorn_barycenter
from ..domain.composition import TargetConditionedComposer, TargetEvidenceEncoder, composition_loss
from ..domain.graph import ReliableDomainGraph
from ..domain.features import centered_log_ratio
from ..domain.projector import TopologyPreservingProjector


class SourceDomainBank(nn.Module):
    views = ("semantic", "pragmatics", "structure")

    def __init__(self, payload: dict, config: DomainConfig):
        super().__init__()
        self.domain_names = list(payload["domain_names"])
        self.config = config
        dimension = config.representation_dim
        if len(self.domain_names) < 3 or len(set(self.domain_names)) != len(self.domain_names):
            raise ValueError("The source bank needs at least three uniquely named domains for leave-one-domain-out topology training.")
        self.graphs = nn.ModuleList()
        self.view_encoders = nn.ModuleList()
        self.measure_maps = nn.ModuleList()
        for name in self.views:
            features = torch.as_tensor(payload[name], dtype=torch.float32)
            if features.ndim != 2 or features.shape[0] != len(self.domain_names) or features.shape[1] < 1 or not torch.isfinite(features).all():
                raise ValueError(f"{name} must contain finite [source domains, feature width] values.")
            self.register_buffer(name, features)
            encoder = nn.Linear(features.shape[-1], dimension, bias=False)
            if features.shape[-1] == dimension:
                with torch.no_grad():
                    encoder.weight.copy_(torch.eye(dimension))
            self.view_encoders.append(encoder)
            graph = ReliableDomainGraph(dimension, config.edge_threshold, config.distance_temperature)
            measure_map = nn.Linear(dimension, dimension, bias=False)
            with torch.no_grad():
                graph.message.weight.copy_(torch.eye(dimension))
                measure_map.weight.copy_(torch.eye(dimension))
            self.graphs.append(graph)
            self.measure_maps.append(measure_map)
        anchors = torch.as_tensor(payload["anchors"], dtype=torch.float32)
        reliability = torch.as_tensor(payload["reliability"], dtype=torch.float32)
        if anchors.ndim != 2 or anchors.shape[0] != len(self.domain_names) or anchors.shape[1] < 1 or not torch.isfinite(anchors).all():
            raise ValueError("anchors must contain finite [source domains, text embedding width] values.")
        if reliability.ndim == 1:
            reliability = reliability[:, None].expand(-1, len(self.views)).clone()
        if reliability.shape != (len(self.domain_names), len(self.views)) or not torch.isfinite(reliability).all() or torch.any((reliability <= 0) | (reliability > 1)):
            raise ValueError("reliability must be in (0, 1] with shape [domains] or [domains, 3].")
        self.register_buffer("anchors", anchors)
        self.register_buffer("reliability", reliability)
        if config.barycenter_regularization <= 0:
            raise ValueError("Barycenter regularization must be positive.")
        # Keep initial pairwise costs on the transport regularization scale.
        self.shared_support = nn.Parameter(torch.eye(dimension) * math.sqrt(config.barycenter_regularization))
        self.readout = nn.Linear(dimension, dimension)

    def forward(self, excluded_index: int | None = None):
        keep = torch.arange(len(self.domain_names), device=self.anchors.device)
        if excluded_index is not None:
            keep = keep[keep != excluded_index]
        measures = []
        for view, name in enumerate(self.views):
            features = self.view_encoders[view](getattr(self, name)[keep])
            propagated, _ = self.graphs[view](features, self.reliability[keep, view])
            measures.append(torch.softmax(self.measure_maps[view](propagated), dim=-1))
        measures = torch.stack(measures, dim=1)
        cost = torch.cdist(self.shared_support, self.shared_support).square()
        bank = []
        for index, original in enumerate(keep):
            barycenter = sinkhorn_barycenter(
                measures[index], self.reliability[original], cost,
                regularization=self.config.barycenter_regularization,
                iterations=self.config.barycenter_iterations,
            )
            bank.append(self.readout(centered_log_ratio(barycenter)))
        return torch.stack(bank), self.anchors[keep], self.reliability[keep].mean(-1)

    def payload(self) -> dict:
        return {"domain_names": self.domain_names, "anchors": self.anchors.detach().cpu(),
                "reliability": self.reliability.detach().cpu(),
                **{name: getattr(self, name).detach().cpu() for name in self.views}}


class DomainConditioner(nn.Module):
    def __init__(self, payload: dict, config: DomainConfig, model_dimension: int):
        super().__init__()
        self.config = config
        self.bank = SourceDomainBank(payload, config)
        self.evidence_encoder = TargetEvidenceEncoder(self.bank.anchors.shape[-1])
        self.composer = TargetConditionedComposer(config.representation_dim, config.representation_dim,
                                                  config.candidate_count, config.retrieval_prior_weight)
        self.projector = TopologyPreservingProjector(config.representation_dim, config.projector_bottleneck,
                                                    model_dimension, config.soft_token_count)

    def compose(self, description: torch.Tensor, support_inputs: torch.Tensor | None,
                excluded_index: int | None = None):
        bank, anchors, reliability = self.bank(excluded_index)
        evidence, confidence = self.evidence_encoder(description, anchors, bank, support_inputs)
        indices, retrieval_confidence = self.composer.retrieve(
            evidence, bank, reliability, 1.0 - confidence,
            self.config.retrieval_temperature, self.config.uncertainty_temperature,
        )
        composed, _ = self.composer(evidence, bank, indices, retrieval_confidence)
        return composed, self.projector(composed), bank

    def episode(self, episode: dict, *, source_training: bool):
        device = self.bank.anchors.device
        description = torch.as_tensor(episode["description_embedding"], device=device, dtype=torch.float32)
        inputs = episode.get("support_input_embeddings")
        support = None if inputs is None else torch.as_tensor(inputs, device=device, dtype=torch.float32)
        if support is not None and support.numel() == 0:
            support = None
        excluded = None
        if source_training:
            if episode["domain"] not in self.bank.domain_names:
                raise ValueError("Source episodes must name a domain in the source bank.")
            excluded = self.bank.domain_names.index(episode["domain"])
        elif episode["domain"] in self.bank.domain_names:
            raise ValueError("Target evaluation must name a domain held out from the source bank.")
        return self.compose(description, support, excluded)

    def auxiliary_loss(self, episode: dict, query_projection: nn.Module, key_projection: nn.Module,
                       head_dim: int | None = None):
        full_bank, _, _ = self.bank()
        representations = []
        reconstruction = []
        for index, name in enumerate(self.bank.domain_names):
            if name == episode["domain"]:
                composed, _, reference = self.episode(episode, source_training=True)
            else:
                composed, _, reference = self.compose(self.bank.anchors[index], None, index)
            representations.append(composed)
            reconstruction.append(composition_loss(composed, full_bank[index].detach(), reference,
                                                    self.config.neighborhood_weight))
        representations = torch.stack(representations)
        tokens = self.projector(representations)
        topology, diagnostics = self.projector.topology_loss(
            representations, tokens, query_projection, key_projection,
            self.config.attention_alignment_weight, head_dim=head_dim,
        )
        composition = torch.stack(reconstruction).mean()
        total = self.config.composition_weight * composition + self.config.topology_weight * topology
        return total, {"composition": float(composition.detach()), "topology": float(topology.detach()),
                       **{key: float(value) for key, value in diagnostics.items()}}


def attention_projections(model: nn.Module) -> tuple[nn.Module, nn.Module, int | None]:
    for module in model.modules():
        if hasattr(module, "q_proj") and hasattr(module, "k_proj"):
            query = getattr(module.q_proj, "base_layer", module.q_proj)
            key = getattr(module.k_proj, "base_layer", module.k_proj)
            config = getattr(model, "config", None)
            dimension = getattr(config, "head_dim", None)
            if dimension is None and config is not None:
                dimension = config.hidden_size // config.num_attention_heads
            return query, key, dimension
    raise ValueError("A transformer attention module with q_proj and k_proj is required for topology alignment.")
