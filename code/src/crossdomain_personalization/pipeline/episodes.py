from __future__ import annotations

import json
from pathlib import Path

import torch


def read_episodes(path: str | Path, dimension: int, *, training: bool) -> list[dict]:
    episodes = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        episode = json.loads(line)
        try:
            validate_episode(episode, dimension, training=training)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Episode line {line_number}: {error}") from error
        episodes.append(episode)
    if not episodes:
        raise ValueError("At least one episode is required.")
    return episodes


def validate_episode(episode: dict, dimension: int, *, training: bool) -> None:
    for key in ("user_id", "domain", "preference_prompt"):
        if not isinstance(episode.get(key), str) or not episode[key].strip():
            raise ValueError(f"{key} must be a nonempty string.")
    description = torch.as_tensor(episode["description_embedding"], dtype=torch.float32)
    if description.shape != (dimension,) or not torch.isfinite(description).all():
        raise ValueError(f"description_embedding must be a finite vector of length {dimension}.")
    support, query = episode.get("support", []), episode.get("query", [])
    if not isinstance(support, list) or not isinstance(query, list) or not query:
        raise ValueError("support and query must be lists, with at least one query.")
    if training and not support:
        raise ValueError("Source meta-training requires a nonempty support set.")
    ids = []
    for kind, rows in (("support", support), ("query", query)):
        for row in rows:
            if not isinstance(row.get("interaction_id"), str) or not row["interaction_id"]:
                raise ValueError("Each interaction needs a unique interaction_id.")
            ids.append(row["interaction_id"])
            if not isinstance(row.get("query"), str) or not row["query"].strip():
                raise ValueError("Each interaction needs a nonempty query.")
            if (training or kind == "support") and (not isinstance(row.get("response"), str) or not row["response"].strip()):
                raise ValueError("Training and support interactions require nonempty responses.")
            if row.get("user_id", episode["user_id"]) != episode["user_id"] or row.get("domain", episode["domain"]) != episode["domain"]:
                raise ValueError("Interaction user/domain must match the episode.")
    if len(ids) != len(set(ids)):
        raise ValueError("Support and query interaction IDs must be unique and disjoint.")
    if support:
        embeddings = torch.as_tensor(episode["support_input_embeddings"], dtype=torch.float32)
        if embeddings.shape != (len(support), dimension) or not torch.isfinite(embeddings).all():
            raise ValueError("support_input_embeddings must contain one finite input-only embedding per support interaction.")
    elif episode.get("support_input_embeddings") is not None:
        if torch.as_tensor(episode["support_input_embeddings"]).numel() != 0:
            raise ValueError("Zero-shot episodes cannot include support embeddings.")


def collate_episode(episode: dict, collator, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    result = {}
    for split in ("support", "query"):
        if not episode.get(split):
            continue
        rows = [{**row, "preference_prompt": episode["preference_prompt"]} for row in episode[split]]
        result[split] = {key: value.to(device) for key, value in collator(rows).items()}
    return result
