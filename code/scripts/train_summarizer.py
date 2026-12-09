#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from crossdomain_personalization.preference.rewards import grouped_policy_loss
from crossdomain_personalization.utils.seed import seed_everything


def cached_group_loss(logits, batch, kl_coefficient: float, clip_epsilon: float):
    ids, rewards = batch["input_ids"], batch["rewards"]
    groups, candidates, length = ids.shape
    logp = logits[:, :-1].float().log_softmax(-1).gather(-1, ids.reshape(-1, length)[:, 1:, None]).squeeze(-1)
    logp = logp.reshape(groups, candidates, length - 1)
    mask = (batch["response_mask"][..., 1:] * batch["attention_mask"][..., 1:]).to(logp.dtype)
    denominator = mask.sum(-1)
    if torch.any(denominator <= 0):
        raise ValueError("Each candidate must contain a scored response token.")
    return grouped_policy_loss(logp, rewards, batch["reference_token_log_probabilities"], mask,
                               batch["behavior_token_log_probabilities"], kl_coefficient, clip_epsilon)


def validate_group(batch):
    required = {"input_ids", "attention_mask", "response_mask", "rewards",
                "reference_token_log_probabilities", "behavior_token_log_probabilities"}
    if not required.issubset(batch):
        raise ValueError(f"Missing cached candidate tensors: {sorted(required - batch.keys())}")
    ids = batch["input_ids"]
    if ids.ndim != 3 or ids.shape[1] < 2 or ids.shape[2] < 2 or ids.dtype != torch.long:
        raise ValueError("input_ids must be int64 [groups, candidates>=2, length>=2].")
    for name in ("attention_mask", "response_mask"):
        if batch[name].shape != ids.shape or not torch.all((batch[name] == 0) | (batch[name] == 1)):
            raise ValueError(f"{name} must be a binary mask matching input_ids.")
    if torch.any(batch["response_mask"] > batch["attention_mask"]):
        raise ValueError("Response masks cannot include padding.")
    if batch["rewards"].shape != ids.shape[:2] or not torch.isfinite(batch["rewards"]).all():
        raise ValueError("rewards must be finite [groups, candidates].")
    for name in ("reference_token_log_probabilities", "behavior_token_log_probabilities"):
        values = batch[name]
        if values.shape != (*ids.shape[:2], ids.shape[-1] - 1) or not torch.isfinite(values).all() or torch.any(values > 1e-6):
            raise ValueError(f"{name} must be finite nonpositive next-token log probabilities [groups, candidates, length-1].")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a source-only summarizer on cached candidate groups with clipped importance ratios and a fixed-reference token KL estimator.")
    parser.add_argument("--model-id", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--batches", type=Path, required=True,
                        help="Torch list: input_ids/attention_mask/response_mask [B,G,L], rewards [B,G], reference_token_log_probabilities/behavior_token_log_probabilities [B,G,L-1].")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/preference_summarizer"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-coefficient", type=float, default=0.04)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.epochs < 1 or args.learning_rate <= 0 or args.kl_coefficient < 0 or not 0 < args.clip_epsilon < 1:
        raise ValueError("Invalid training epochs, learning rate, KL coefficient, or clipping epsilon.")
    batches = torch.load(args.batches, map_location="cpu", weights_only=True)
    if not isinstance(batches, list) or not batches:
        raise ValueError("At least one cached candidate batch is required.")
    for batch in batches:
        validate_group(batch)
    seed_everything(args.seed)
    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                                               attn_implementation="eager").to(device)
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    model.train()
    for epoch in range(args.epochs):
        losses = []
        for index in torch.randperm(len(batches)).tolist():
            tensors = {name: value.to(device) for name, value in batches[index].items() if isinstance(value, torch.Tensor)}
            length = tensors["input_ids"].shape[-1]
            output = model(input_ids=tensors["input_ids"].reshape(-1, length), attention_mask=tensors["attention_mask"].reshape(-1, length))
            loss = cached_group_loss(output.logits, tensors, args.kl_coefficient, args.clip_epsilon)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch + 1, "mean_loss": sum(losses) / len(losses)}
        history.append(row)
        print(json.dumps(row), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    AutoTokenizer.from_pretrained(args.model_id).save_pretrained(args.output_dir)
    report = {"epochs": history, "objective": "cached_group_clipped_importance_surrogate_plus_response_token_k3_KL",
              "candidate_refresh": False, "reference": "fixed supplied reference token log probabilities",
              "scope": "cached-prefix token estimator; not exact full-sequence KL; refresh candidate caches when the policy drifts",
              "kl_coefficient": args.kl_coefficient, "clip_epsilon": args.clip_epsilon}
    (args.output_dir / "training_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
