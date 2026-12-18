"""Rebuilds the token IDs of each recorded call's prompt from the case's data, so the book's count can be checked against
the runtime's (counts-match-recordings). Runs no model: it counts tokens and looks nothing up but the recorded calls' keys.
"""
from __future__ import annotations

from collections.abc import Callable

from lib import budget, context, pilot, retrieval   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

BUDGET = 4096   # the budget of the chapter's packed recording (recordings/budget.py)


def v0_ids(model: str, pool: list[dict], pick, tools: list[dict], instructions: str) -> Callable[[dict], list[int]]:
    """Token IDs of a call's v0 prompt, rebuilt from its item. The 0.6B renders with thinking off, as it was recorded."""
    tk, by_id, clauses = Tokens(model), {item["item_id"]: item for item in pool}, context.load_clauses()

    def ids(call: dict) -> list[int]:
        ctx = context.build(by_id[call["item_id"]], clauses=clauses, tools=tools, pick=pick, instructions=instructions)
        return tk.encode_chat(ctx.messages)
    return ids


def packed_ids(model: str, pool: list[dict]) -> Callable[[dict], list[int]]:
    """Token IDs of a call's prompt, rebuilt as v0 packed to the budget (lib.budget, as recordings/budget.py built it)."""
    tk, by_id = Tokens(model), {item["item_id"]: item for item in pool}
    clauses, tools = context.load_clauses(), context.load_tools()

    def ids(call: dict) -> list[int]:
        return tk.encode_chat(budget.pack(by_id[call["item_id"]], tk, BUDGET, clauses=clauses, tools=tools).messages)
    return ids


def recordings() -> dict[str, Callable[[dict], list[int]]]:
    """Each checked recording's rebuild, by recording name: the model, the items, the clause picker (None: the keyword
    filter), the tools and the instructions it was made with."""
    items = pilot.pilot_items()
    policy = [item for item in items if item["kind"] == "policy"]
    tools = context.load_tools()
    picker = retrieval.top_k_picker(retrieval.ClauseIndex(context.load_clauses()), 5)   # chapter 5's top five
    return {
        "pilot-v0-4b": v0_ids("4b", items, None, tools, context.INSTRUCTIONS),
        "pilot-v0-0-6b": v0_ids("0.6b", items, None, tools, context.INSTRUCTIONS),
        "pilot-topk-4b": v0_ids("4b", policy, picker, tools, context.INSTRUCTIONS),
        "pilot-topk-0-6b": v0_ids("0.6b", policy, picker, tools, context.INSTRUCTIONS),
        "pilot-notools-0-6b": v0_ids("0.6b", policy, None, [], context.INSTRUCTIONS),
        "pilot-notoolrule-0-6b": v0_ids("0.6b", policy, None, [], context.INSTRUCTIONS_NO_TOOLS),
        "budget-v0-4b": packed_ids("4b", items),
    }
