#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random

import torch
import yaml

from crossdomain_personalization.adaptation.meta_learner import MetaLoRA
from crossdomain_personalization.adaptation.objective import EvidenceCalibratedObjective, GroupVariances
from crossdomain_personalization.config import load_config
from crossdomain_personalization.data.collator import ConditionedCausalCollator
from crossdomain_personalization.model.lora import attach_lora
from crossdomain_personalization.pipeline.conditioning import DomainConditioner
from crossdomain_personalization.pipeline.episodes import collate_episode, read_episodes
from crossdomain_personalization.pipeline.episodic_trainer import EpisodicTrainer
from crossdomain_personalization.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint source training: second-order Meta-LoRA, bounded group variances, domain composition and topology-preserving soft tokens.")
    parser.add_argument("--config", type=Path, default=Path("configs/final.yaml"))
    parser.add_argument("--episodes", type=Path, required=True, help="Source-training episode JSONL: user_id, domain, preference_prompt, description_embedding, support_input_embeddings, support/query interactions.")
    parser.add_argument("--validation-episodes", type=Path, required=True, help="Disjoint source-validation episode JSONL.")
    parser.add_argument("--source-features", type=Path, required=True, help="Source feature artifact from build_domain_bank.py.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/meta_lora"))
    parser.add_argument("--epochs", type=int, help="Override the configured maximum epochs.")
    parser.add_argument("--episodes-per-update", type=int, help="Override the effective episode batch size.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = load_config(args.config)
    seed_everything(config.seed)
    payload = torch.load(args.source_features, map_location="cpu", weights_only=True)
    embedding_dimension = payload["anchors"].shape[-1]
    episodes = read_episodes(args.episodes, embedding_dimension, training=True)
    validation = read_episodes(args.validation_episodes, embedding_dimension, training=True)
    train_ids = {row["interaction_id"] for episode in episodes for split in ("support", "query") for row in episode[split]}
    validation_ids = {row["interaction_id"] for episode in validation for split in ("support", "query") for row in episode[split]}
    if train_ids & validation_ids:
        raise ValueError("Training and validation interaction IDs must be disjoint.")
    if any(episode["domain"] not in payload["domain_names"] for episode in episodes + validation):
        raise ValueError("Training and validation domains must belong to the source bank.")
    epochs = args.epochs if args.epochs is not None else config.training.maximum_epochs
    batch_size = args.episodes_per_update if args.episodes_per_update is not None else config.training.effective_batch_size
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and episodes-per-update must be positive.")
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" and config.training.precision == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.model_id, torch_dtype=dtype, attn_implementation="eager").to(device)
    model.config.use_cache = False
    model = attach_lora(model, config.lora.rank, config.lora.alpha, config.lora.dropout, config.lora.target_modules)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    variance = GroupVariances(config.adaptation.variance_initialization, *config.adaptation.variance_bounds).to(device)
    meta = MetaLoRA(EvidenceCalibratedObjective(config.adaptation.entropy_alpha), variance,
                   config.adaptation.inner_steps, config.adaptation.inner_lr)
    conditioner = DomainConditioner(payload, config.domain, model.config.hidden_size).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable += list(variance.parameters()) + list(conditioner.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=config.adaptation.outer_lr,
                                 betas=tuple(config.training.betas), weight_decay=config.training.weight_decay)
    total_updates = epochs * math.ceil(len(episodes) / batch_size)
    warmup = max(1, round(total_updates * config.training.warmup_ratio))
    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_updates - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    trainer = EpisodicTrainer(model, meta, optimizer, config.adaptation.depth_boundaries, conditioner, tokenizer,
                             config.adaptation.fisher_floor, config.training.gradient_clip)
    collator = ConditionedCausalCollator(tokenizer, config.max_length - config.domain.soft_token_count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history, best, stale = [], math.inf, 0
    for epoch in range(epochs):
        model.train()
        conditioner.train()
        order = list(range(len(episodes)))
        random.Random(config.seed + epoch).shuffle(order)
        losses = []
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for index in indices:
                episode = episodes[index]
                batches = collate_episode(episode, collator, device)
                loss, diagnostics = trainer.episode_loss(batches["support"], batches["query"], episode)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite source-training objective.")
                (loss / len(indices)).backward()
                losses.append(diagnostics["query"])
            trainer.step()
            scheduler.step()
        model.eval()
        conditioner.eval()
        scores = []
        for episode in validation:
            batches = collate_episode(episode, collator, device)
            loss, diagnostics = trainer.episode_loss(batches["support"], batches["query"], episode, auxiliary=False)
            scores.append(diagnostics["query"])
            del loss
        score = sum(scores) / len(scores)
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite source-validation NLL.")
        row = {"epoch": epoch + 1, "train_query_nll": sum(losses) / len(losses), "validation_query_nll": score}
        history.append(row)
        print(json.dumps(row), flush=True)
        if score < best:
            best, stale = score, 0
            model.save_pretrained(args.output_dir / "adapter")
            tokenizer.save_pretrained(args.output_dir / "tokenizer")
            torch.save({"conditioner": conditioner.state_dict(), "source_features": conditioner.bank.payload(),
                        "group_variances": variance.state_dict()}, args.output_dir / "conditioning.pt")
            (args.output_dir / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")
        else:
            stale += 1
        if stale >= config.training.early_stopping_patience:
            break
    summary = {"epochs": history, "best_source_validation_query_nll": best,
               "selection_metric": "source-validation query NLL", "source_episodes": len(episodes),
               "validation_episodes": len(validation), "episodes_per_update": batch_size,
               "inner_steps": config.adaptation.inner_steps, "meta_gradient_order": 2,
               "selection_note": "WR/CCS benchmark selection requires an external source-validation evaluator."}
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
