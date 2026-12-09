#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def set_nested(config: dict, dotted_key: str, value) -> dict:
    updated = yaml.safe_load(yaml.safe_dump(config))
    cursor = updated
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return updated


def select_trial(rows: list[dict], tolerance: float) -> dict:
    best_wr = max(row["mean_win_rate"] for row in rows)
    contenders = [row for row in rows if row["mean_win_rate"] >= best_wr - tolerance]
    return max(contenders, key=lambda row: (row["calibrated_composite_score"], row["mean_win_rate"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate independent source-validation candidate configurations; run/evaluate/select each stage externally.")
    parser.add_argument("--base", type=Path, default=Path("configs/final.yaml"))
    parser.add_argument("--space", type=Path, default=Path("configs/grid_search.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/grid_search"))
    args = parser.parse_args()
    base = yaml.safe_load(args.base.read_text(encoding="utf-8"))
    specification = yaml.safe_load(args.space.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for stage, (key, values) in enumerate(specification["spaces"].items()):
        stage_dir = args.output_dir / f"{stage:02d}_{key.replace('.', '_')}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for index, value in enumerate(values):
            trial = set_nested(base, key, value)
            path = stage_dir / f"trial_{index:03d}.yaml"
            path.write_text(yaml.safe_dump(trial, sort_keys=False), encoding="utf-8")
            manifest.append({"stage": stage, "parameter": key, "value": value, "config": str(path.relative_to(args.output_dir))})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

