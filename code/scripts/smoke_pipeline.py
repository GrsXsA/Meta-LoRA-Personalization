#!/usr/bin/env python3
"""Exercise the real pipeline on a random tiny Llama; no downloaded model or benchmark scores."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from crossdomain_personalization.adaptation.meta_learner import MetaLoRA
    from crossdomain_personalization.adaptation.objective import EvidenceCalibratedObjective, GroupVariances
    from crossdomain_personalization.config import ExperimentConfig
    from crossdomain_personalization.data.collator import ConditionedCausalCollator
    from crossdomain_personalization.model.lora import attach_lora
    from crossdomain_personalization.pipeline.conditioning import DomainConditioner
    from crossdomain_personalization.pipeline.episodes import collate_episode
    from crossdomain_personalization.pipeline.episodic_trainer import EpisodicTrainer
    from crossdomain_personalization.pipeline.target import TargetAdapter

    torch.manual_seed(7)
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    config = ExperimentConfig()
    config.max_length, config.max_new_tokens = 64, 3
    config.domain.representation_dim = 4
    config.domain.projector_bottleneck = 8
    config.domain.barycenter_iterations = 3
    config.lora.rank, config.lora.alpha, config.lora.dropout = 2, 4, 0.0
    config.adaptation.depth_boundaries = (1, 2, 3)
    config.adaptation.inner_lr, config.adaptation.outer_lr = 0.01, 0.001
    config.training.maximum_epochs, config.training.effective_batch_size = 1, 1
    vocabulary = {token: index for index, token in enumerate(
        ["[PAD]", "[EOS]", "[UNK]", "User", "preferences", ":", "Query", "Response", "brief", "clear", "question", "answer", "one", "two"])}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]")
    base = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocabulary), hidden_size=16, intermediate_size=24,
                                      num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                                      max_position_embeddings=128, pad_token_id=0, eos_token_id=1,
                                      attention_dropout=0.0, attn_implementation="eager"))
    payload = {name: torch.randn(3, width) for name, width in (("anchors", 7), ("semantic", 5), ("pragmatics", 3), ("structure", 6))}
    payload.update(domain_names=["A", "B", "C"], reliability=torch.full((3, 3), .95))
    def episode(domain, prefix):
        return {"user_id": "user", "domain": domain, "preference_prompt": "brief clear",
                "description_embedding": [.2, .3, .8, .1, .2, .4, .5], "support_input_embeddings": [[.1, .3, .7, .2, .2, .4, .6]],
                "support": [{"interaction_id": prefix + "s", "query": "question one", "response": "answer one"}],
                "query": [{"interaction_id": prefix + "q", "query": "question two", "response": "answer two"}]}
    with tempfile.TemporaryDirectory(prefix="metaloRa-pipeline-") as directory:
        directory = Path(directory)
        config.model_id = str(directory / "model")
        base.save_pretrained(config.model_id)
        tokenizer.save_pretrained(config.model_id)
        model = attach_lora(base, config.lora.rank, config.lora.alpha, 0.0, config.lora.target_modules)
        conditioner = DomainConditioner(payload, config.domain, 16)
        variance = GroupVariances(config.adaptation.variance_initialization, *config.adaptation.variance_bounds)
        meta = MetaLoRA(EvidenceCalibratedObjective(), variance, 5, config.adaptation.inner_lr)
        optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad]
                                      + list(conditioner.parameters()) + list(variance.parameters()), lr=.001)
        trainer = EpisodicTrainer(model, meta, optimizer, config.adaptation.depth_boundaries, conditioner, tokenizer)
        item = episode("A", "train")
        batch = collate_episode(item, ConditionedCausalCollator(tokenizer, 63), torch.device("cpu"))
        loss, diagnostics = trainer.episode_loss(batch["support"], batch["query"], item)
        loss.backward()
        gradients = {"group_variance": float(variance.rho.grad.abs().sum()),
                     "shared_support": float(conditioner.bank.shared_support.grad.abs().sum()),
                     "projector": sum(float(p.grad.abs().sum()) for p in conditioner.projector.parameters() if p.grad is not None),
                     "clr_readout": sum(float(p.grad.abs().sum()) for p in conditioner.bank.readout.parameters() if p.grad is not None),
                     "composer": sum(float(p.grad.abs().sum()) for p in conditioner.composer.parameters() if p.grad is not None)}
        assert all(value > 1e-12 and value < float("inf") for value in gradients.values()), gradients
        before = conditioner.bank(0)[0].detach().clone()
        with torch.no_grad():
            for view in conditioner.bank.views:
                getattr(conditioner.bank, view)[0].add_(100)
        assert torch.equal(before, conditioner.bank(0)[0].detach()), "Excluded domain leaked into bank propagation."
        target = episode("Target", "target")
        adapter = TargetAdapter(model, tokenizer, conditioner, variance, config)
        original = {name: p.detach().clone() for name, p in model.named_parameters() if "lora_" in name}
        first = adapter.run(target)
        second = adapter.run(target)
        assert first == second, "Target episodes changed shared state."
        assert all(torch.equal(original[name], p) for name, p in model.named_parameters() if name in original)
        target["support"], target["support_input_embeddings"] = [], []
        zero = adapter.run(target)
        assert zero["support_size"] == 0 and zero["support_entropy"] is None
        (directory / "config.yaml").write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
        torch.save(payload, directory / "features.pt")
        (directory / "train.jsonl").write_text(json.dumps(item) + "\n")
        (directory / "val.jsonl").write_text(json.dumps(episode("B", "validation")) + "\n")
        (directory / "target.jsonl").write_text(json.dumps(episode("Target", "query")) + "\n" + json.dumps(target) + "\n")
        environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1")
        commands = [
            ["scripts/train_meta.py", "--config", str(directory / "config.yaml"), "--episodes", str(directory / "train.jsonl"),
             "--validation-episodes", str(directory / "val.jsonl"), "--source-features", str(directory / "features.pt"),
             "--output-dir", str(directory / "checkpoint"), "--device", "cpu"],
            ["scripts/adapt_target.py", "--checkpoint", str(directory / "checkpoint"), "--episodes", str(directory / "target.jsonl"),
             "--output", str(directory / "generations.jsonl"), "--device", "cpu"],
        ]
        for command in commands:
            subprocess.run([sys.executable, *command], cwd=root, env=environment, check=True)
        ids = torch.tensor([[[3, 4, 5, 10, 11], [3, 4, 5, 10, 12]]])
        with torch.no_grad():
            reference_model = LlamaForCausalLM.from_pretrained(config.model_id)
            logits = reference_model(ids.reshape(2, 5)).logits[:, :-1].log_softmax(-1)
            reference = logits.gather(-1, ids.reshape(2, 5)[:, 1:, None]).squeeze(-1).reshape(1, 2, 4)
        cached = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                  "response_mask": torch.tensor([[[0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]]),
                  "rewards": torch.tensor([[1., 0.]]), "reference_token_log_probabilities": reference,
                  "behavior_token_log_probabilities": reference.clone()}
        torch.save([cached], directory / "candidates.pt")
        subprocess.run([sys.executable, "scripts/train_summarizer.py", "--model-id", config.model_id,
                        "--batches", str(directory / "candidates.pt"), "--output-dir", str(directory / "summarizer"),
                        "--device", "cpu"], cwd=root, env=environment, check=True)
        summarizer_summary = json.loads((directory / "summarizer/training_summary.json").read_text())
        assert len(summarizer_summary["epochs"]) == 6
        with_history = episode("Target", "profile")
        with_history["history"] = [{"domain": "A", "query": "question one", "response": "answer one"}]
        (directory / "history.jsonl").write_text(json.dumps(with_history) + "\n")
        subprocess.run([sys.executable, "scripts/cache_preferences.py", "--summarizer", str(directory / "summarizer"),
                        "--episodes", str(directory / "history.jsonl"), "--source-features", str(directory / "features.pt"),
                        "--output", str(directory / "profiles.jsonl"), "--max-new-tokens", "3", "--max-input-length", "64",
                        "--device", "cpu"], cwd=root, env=environment, check=True)
        assert "history" not in json.loads((directory / "profiles.jsonl").read_text())
        results = [json.loads(line) for line in (directory / "generations.jsonl").read_text().splitlines()]
        assert len(results) == 2 and [row["support_size"] for row in results] == [1, 0]
        report = {"scope": "random_tiny_Llama_CPU_integration", "meta_gradient_order": 2, "inner_steps": 5,
                  "outer_gradient_norms": gradients, "objective": diagnostics,
                  "lodo_exclusion": True, "target_state_restored": True, "checkpoint_cli_roundtrip": True,
                  "zero_and_few_shot_generation": True, "summarizer_cached_group_epochs": 6, "preference_cache_cli": True}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
