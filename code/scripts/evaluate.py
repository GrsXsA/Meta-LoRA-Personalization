#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crossdomain_personalization.evaluation.metrics import calibrated_composite_score, win_rate
from crossdomain_personalization.utils.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate method-blinded evaluator outputs.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics.json"))
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    metrics = {
        "win_rate": win_rate([row["outcome"] for row in rows]),
        "ccs": calibrated_composite_score(
            [row["utility"] for row in rows],
            [row["honesty"] for row in rows],
            [row["personal_fit"] for row in rows],
        ),
        "samples": len(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

