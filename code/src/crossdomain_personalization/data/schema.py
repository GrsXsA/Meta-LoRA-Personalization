from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Interaction:
    interaction_id: str
    user_id: str
    domain: str
    query: str
    response: str


@dataclass(frozen=True)
class Episode:
    user_id: str
    domain: str
    support: tuple[Interaction, ...]
    query: tuple[Interaction, ...]

    def __post_init__(self) -> None:
        support_ids = {item.interaction_id for item in self.support}
        query_ids = {item.interaction_id for item in self.query}
        if not self.query:
            raise ValueError("An episode must contain evaluation queries.")
        if len(support_ids) != len(self.support) or len(query_ids) != len(self.query):
            raise ValueError("Duplicate interaction IDs are not permitted within an episode.")
        if support_ids & query_ids:
            raise ValueError("Support and query interactions must be disjoint.")
        if any(item.user_id != self.user_id or item.domain != self.domain for item in self.support + self.query):
            raise ValueError("Every interaction must match the episode user and domain.")

