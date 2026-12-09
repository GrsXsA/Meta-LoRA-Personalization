from __future__ import annotations

from collections import defaultdict
import hashlib
import json

import numpy as np

from .schema import Episode, Interaction


def _validate_ids(records):
    ids = [item.interaction_id for item in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Interaction IDs must be unique before splitting.")


def build_domain_splits(records, source_domains, target_domains):
    if source_domains & target_domains:
        raise ValueError("Source and target domains must be disjoint.")
    _validate_ids(records)
    return ([item for item in records if item.domain in source_domains],
            [item for item in records if item.domain in target_domains])


def nested_support_indices(count: int, shot_values: tuple[int, ...], seed: int) -> dict[int, list[int]]:
    if not shot_values or any(not isinstance(k, int) or k < 0 or k > count for k in shot_values):
        raise ValueError("Shot values must be integers between zero and the number of interactions.")
    order = np.random.default_rng(seed).permutation(count).tolist()
    return {shot: order[:shot] for shot in sorted(set(shot_values))}


def make_nested_episodes(records, shot_values, query_size: int, seed: int) -> dict[int, list[Episode]]:
    """Reserve queries first, then draw nested support sets from a disjoint pool."""
    if not shot_values or any(not isinstance(k, int) or k < 0 for k in shot_values) or query_size < 1:
        raise ValueError("Shots must be nonnegative integers and query_size must be positive.")
    _validate_ids(records)
    grouped = defaultdict(list)
    for item in records:
        grouped[(item.user_id, item.domain)].append(item)
    result = {k: [] for k in sorted(set(shot_values))}
    for (user_id, domain), items in sorted(grouped.items()):
        if len(items) < max(shot_values) + query_size:
            continue
        items = sorted(items, key=lambda item: item.interaction_id)
        digest = hashlib.sha256(json.dumps([seed, user_id, domain], ensure_ascii=False).encode()).digest()
        order = np.random.default_rng(int.from_bytes(digest[:8], "big")).permutation(len(items))
        query = tuple(items[index] for index in order[:query_size])
        pool = order[query_size:]
        for k in result:
            support = tuple(items[index] for index in pool[:k])
            result[k].append(Episode(user_id, domain, support, query))
    return result


def make_episodes(records: list[Interaction], support_size: int, query_size: int, seed: int) -> list[Episode]:
    return make_nested_episodes(records, (support_size,), query_size, seed)[support_size]
