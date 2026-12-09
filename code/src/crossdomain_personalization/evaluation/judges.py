from __future__ import annotations

import hashlib


PAIRWISE_RUBRIC = """You are a method-blinded evaluator. Compare Response A and Response B for the query and permitted user evidence. Judge usefulness, factual honesty, instruction compliance, and personal fit. Return exactly one label: A, B, or TIE."""

FINE_GRAINED_RUBRIC = """Score the response from 0 to 2 on Utility, Honesty, and Personal Fit. Use 0 for failure, 1 for partial satisfaction, and 2 for strong satisfaction. Return JSON with keys utility, honesty, and personal_fit."""


def deterministic_answer_order(interaction_id: str, seed: int) -> bool:
    digest = hashlib.sha256(f"{interaction_id}:{seed}".encode("utf-8")).digest()
    return bool(digest[0] & 1)


def format_pairwise_prompt(query: str, user_evidence: str, response_a: str, response_b: str) -> str:
    return (
        f"{PAIRWISE_RUBRIC}\n\nQuery:\n{query}\n\nPermitted user evidence:\n{user_evidence}"
        f"\n\nResponse A:\n{response_a}\n\nResponse B:\n{response_b}\n\nDecision:"
    )

