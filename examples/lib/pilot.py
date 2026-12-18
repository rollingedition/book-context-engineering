"""Chapter 1's pilot, shared by its examples: the 40 dev items, the recorded 4B's replies to them, and their scores.

Runs no model. The replies come from recordings/pilot-v0-4b (recorded by recordings/queue.py), looked up by the token IDs
of each item's v0 prompt, so the same items and replies give the same counts on every run.
"""
from __future__ import annotations

from lib import budget, context, score, stats  # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.tokens import Tokens

RECORDING = "pilot-v0-4b"   # the 4B on v0 for the 40 dev pilot items
PARTS = ("instructions", "clauses", "tools", "conversation", "question")   # a v0 prompt's five parts, in order
# Each kind's count and sample label. recordings/pilot.py draws the same items, so the labels must not change.
PILOT = (("policy", 25, "build-a-context/pilot-v0/policy"),
         ("tools", 10, "build-a-context/pilot-v0/tools"),
         ("history", 5, "build-a-context/pilot-v0/history"))


def pilot_items() -> list[dict]:
    """The 40 dev items of the pilot: 25 policy, 10 tools and 5 history. Kind by kind in PILOT's order, each kind in
    item-ID order. Each kind's draw is seeded by its label, so the list is the same on every run."""
    chosen = []
    for kind, count, label in PILOT:
        pool = context.eligible(context.load_items(kind, split="dev"))
        picks = stats.rng(label).choice(len(pool), size=count, replace=False)
        chosen += [pool[i] for i in sorted(picks.tolist())]
    return chosen


def recorded_replies(items: list[dict], recording: str = RECORDING) -> list[str]:
    """The recorded model's reply to each item's v0 prompt, in the order of `items`. Raises ReplayMiss if the recording
    has no call for a prompt, so a changed prompt never gets an old reply."""
    tok = Tokens("4b")
    replay = Replay(name=recording)
    return [replay.answer(tok.encode_chat(context.build(item).messages)) for item in items]


def token_bill(item: dict, tok: Tokens) -> dict:
    """One item's token bill, as a dict from each part's name to its tokens: the five parts of the prompt, then the
    template and joins (what the total holds beyond the five) and the total prompt. The question is counted once: a
    history item's last turn is its question, so the conversation row leaves that turn out, and the question row
    holds it (T-7). Parts that are empty for the item count 0."""
    rows = dict(context.rows(context.build(item), tok))
    rows["conversation"] = tok.count("\n".join(turn["text"] for turn in context.turns_of(item)[:-1]))
    rows["template and joins"] = rows["total prompt"] - sum(rows[name] for name in PARTS)
    return rows


def score_pilot(items: list[dict], replies: list[str]) -> list[dict]:
    """The checks for each item and its reply, from lib.score.score_item, in the order of `items`."""
    return [score.score_item(item, reply) for item, reply in zip(items, replies)]


def packed_replies(items: list[dict], budget_tokens: int, recording: str = "budget-v0-4b") -> tuple[list, list[str]]:
    """Each item's v0 context packed to `budget_tokens` (lib.budget), and the recorded 4B's reply to each packed prompt.
    The replay looks each packed prompt up by its token IDs, so a prompt that differs from the recorded one is a miss."""
    tk, replay = Tokens("4b"), Replay(name=recording)
    clauses, tools = context.load_clauses(), context.load_tools()
    packed = [budget.pack(item, tk, budget_tokens, clauses=clauses, tools=tools) for item in items]
    return packed, [replay.answer(tk.encode_chat(p.messages)) for p in packed]
