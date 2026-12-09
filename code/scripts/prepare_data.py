#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from crossdomain_personalization.data.preprocessing import normalize_records
from crossdomain_personalization.data.splits import build_domain_splits
from crossdomain_personalization.utils.io import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize public benchmark records and create a domain-disjoint manifest.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split-config", type=Path, default=Path("configs/domain_splits.yaml"))
    parser.add_argument("--benchmark", choices=["HiCUPID", "LaMP-QA"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    records = normalize_records(read_jsonl(args.input))
    split_config = yaml.safe_load(args.split_config.read_text(encoding="utf-8"))[args.benchmark]
    targets = set(split_config["target_domains"])
    sources = set(split_config.get("source_domains", [])) or {record.domain for record in records} - targets
    source, target = build_domain_splits(records, sources, targets)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "source.jsonl", [item.__dict__ for item in source])
    write_jsonl(args.output_dir / "target.jsonl", [item.__dict__ for item in target])
    manifest = {
        "benchmark": args.benchmark,
        "source_domains": sorted(sources),
        "target_domains": sorted(targets),
        "source_interactions": len(source),
        "target_interactions": len(target),
        "source_domain_counts": dict(sorted(Counter(item.domain for item in source).items())),
        "target_domain_counts": dict(sorted(Counter(item.domain for item in target).items())),
    }
    (args.output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

