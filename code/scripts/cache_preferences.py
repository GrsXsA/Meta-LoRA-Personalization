#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from crossdomain_personalization.preference.summarizer import PreferenceSummarizer


def main():
    parser = argparse.ArgumentParser(description="Cache frozen preference prompts from pre-target source histories without support/query responses.")
    parser.add_argument("--summarizer", required=True, help="Source-trained model directory from train_summarizer.py.")
    parser.add_argument("--episodes", type=Path, required=True, help="Episode JSONL with history: [{domain, query, response}], ordered oldest to newest.")
    parser.add_argument("--source-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--max-input-length", type=int, default=2048,
                        help="Input token cap; long histories retain the most recent evidence within the model context budget.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    payload = torch.load(args.source_features, map_location="cpu", weights_only=True)
    source_domains = set(payload["domain_names"])
    episodes = [json.loads(line) for line in args.episodes.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not episodes or args.max_new_tokens < 1 or args.max_input_length < 1:
        raise ValueError("Nonempty episodes and positive input/generation budgets are required.")
    for episode in episodes:
        if "history" not in episode or not isinstance(episode["history"], list):
            raise ValueError("Each episode must explicitly provide a history list, empty for an unseen user.")
        for item in episode["history"]:
            if item.get("domain") not in source_domains or item["domain"] == episode["domain"]:
                raise ValueError("Preference histories must exclude the episode domain and contain only source domains.")
            if not all(isinstance(item.get(key), str) and item[key].strip() for key in ("query", "response")):
                raise ValueError("History entries require nonempty query and response strings.")
            if item.get("user_id", episode["user_id"]) != episode["user_id"]:
                raise ValueError("History user_id must match the episode.")
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.summarizer)
    model = AutoModelForCausalLM.from_pretrained(args.summarizer,
                                               torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device)
    model.eval().requires_grad_(False)
    summarizer = PreferenceSummarizer(model, tokenizer, max_input_length=args.max_input_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            history = [f"Query: {row['query']}\nResponse: {row['response']}" for row in episode.pop("history")]
            episode["preference_prompt"] = summarizer.summarize(history, max_new_tokens=args.max_new_tokens)
            handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
    print(f"Cached {len(episodes)} frozen preference prompts in {args.output}.")


if __name__ == "__main__":
    main()
