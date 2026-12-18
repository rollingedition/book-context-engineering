"""Demonstrations for the few-shot probes: k train items drawn by a named generator, rendered as prior user/assistant
turns (plan 8.4; chapter 3's floor probe in recordings/floor.py uses the same draw).

Each demonstration is its question as a user turn and its answer as the assistant turn. No tariff text is attached to
a demonstration: the clauses belong to the item being answered, not to the example. Runs no model.
"""
from __future__ import annotations

from lib import context, stats   # lib first: threads and seeds are fixed before any library loads


def train_pool(kind: str = "policy") -> list[dict]:
    """Train-split items of one kind, in item-ID order. Dev and held-out items never reach a demonstration."""
    return context.load_items(kind, split="train")


def draw(k: int, label: str, kind: str = "policy") -> list[dict]:
    """k train items, drawn without replacement by the generator named `label` (lib.stats.rng), returned in item-ID
    order. The permutation is drawn once per label, so the first k of a larger draw are the smaller draw: draw(1, l)
    is a subset of draw(3, l)."""
    pool = train_pool(kind)
    if not 0 <= k <= len(pool):
        raise ValueError(f"cannot draw {k} shots from a train pool of {len(pool)}")
    order = stats.rng(label).permutation(len(pool))[:k]
    return [pool[i] for i in sorted(order.tolist())]


def turns(demonstrations: list[dict]) -> list[dict]:
    """The demonstrations as prior chat turns: user (the question), then assistant (the answer), in the order given."""
    out: list[dict] = []
    for item in demonstrations:
        out.append({"role": "user", "content": context.question_of(item)})
        out.append({"role": "assistant", "content": str(item["answer"])})
    return out
