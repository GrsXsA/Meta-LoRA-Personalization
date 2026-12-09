from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from .schema import Interaction


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def stable_interaction_id(user_id: str, domain: str, query: str, response: str) -> str:
    payload = "\x1f".join([user_id, domain, normalize_text(query), normalize_text(response)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def normalize_records(rows: Iterable[dict]) -> list[Interaction]:
    records: list[Interaction] = []
    for row in rows:
        user_id = str(row["user_id"])
        domain = str(row["domain"])
        query = normalize_text(str(row["query"]))
        response = normalize_text(str(row["response"]))
        identifier = str(row.get("interaction_id") or stable_interaction_id(user_id, domain, query, response))
        records.append(Interaction(identifier, user_id, domain, query, response))
    return records

