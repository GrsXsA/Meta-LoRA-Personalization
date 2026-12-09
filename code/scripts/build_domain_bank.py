#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from crossdomain_personalization.config import load_config
from crossdomain_personalization.pipeline.conditioning import SourceDomainBank


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate source-only feature views and prepare a bank artifact for joint source training.")
    parser.add_argument("--features", type=Path, required=True,
                        help="NPZ: domain_names [D], anchors [D,E], semantic/pragmatics/structure [D,F_view], reliability [D,3] or [D].")
    parser.add_argument("--config", type=Path, default=Path("configs/final.yaml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/source_features.pt"))
    args = parser.parse_args()
    config = load_config(args.config)
    with np.load(args.features, allow_pickle=False) as arrays:
        payload = {name: torch.as_tensor(arrays[name], dtype=torch.float32)
                   for name in ("anchors", "semantic", "pragmatics", "structure", "reliability")}
        payload["domain_names"] = arrays["domain_names"].tolist()
    if not all(isinstance(name, str) and name.strip() for name in payload["domain_names"]):
        raise ValueError("domain_names must be nonempty strings.")
    SourceDomainBank(payload, config.domain)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved {len(payload['domain_names'])} source-domain feature records to {args.output}.")


if __name__ == "__main__":
    main()
