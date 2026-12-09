#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from crossdomain_personalization.adaptation.objective import GroupVariances
from crossdomain_personalization.config import load_config
from crossdomain_personalization.pipeline.conditioning import DomainConditioner
from crossdomain_personalization.pipeline.episodes import read_episodes
from crossdomain_personalization.pipeline.target import TargetAdapter
from crossdomain_personalization.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a source-trained checkpoint, adapt LoRA on real target responses, and greedily generate held-out queries.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Output directory of train_meta.py.")
    parser.add_argument("--episodes", type=Path, required=True, help="Target episode JSONL; query responses are not used.")
    parser.add_argument("--output", type=Path, default=Path("outputs/target_generations.jsonl"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = load_config(args.checkpoint / "config.yaml")
    if args.max_new_tokens is not None:
        if args.max_new_tokens < 1:
            raise ValueError("max-new-tokens must be positive.")
        config.max_new_tokens = args.max_new_tokens
    seed_everything(config.seed)
    state = torch.load(args.checkpoint / "conditioning.pt", map_location="cpu", weights_only=True)
    episodes = read_episodes(args.episodes, state["source_features"]["anchors"].shape[-1], training=False)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" and config.training.precision == "bfloat16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(config.model_id, torch_dtype=dtype,
                                               attn_implementation="eager").to(device)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, args.checkpoint / "adapter", is_trainable=True)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "tokenizer")
    conditioner = DomainConditioner(state["source_features"], config.domain, model.config.hidden_size).to(device)
    conditioner.load_state_dict(state["conditioner"])
    variances = GroupVariances(config.adaptation.variance_initialization, *config.adaptation.variance_bounds).to(device)
    variances.load_state_dict(state["group_variances"])
    pipeline = TargetAdapter(model, tokenizer, conditioner, variances, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            handle.write(json.dumps(pipeline.run(episode), ensure_ascii=False) + "\n")
            handle.flush()
    print(f"Generated responses for {len(episodes)} target episodes in {args.output}.")


if __name__ == "__main__":
    main()
