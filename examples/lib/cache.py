"""Chapter 9's prompt layouts, reuse and recorded-call keys (order-context-for-the-cache).

A prompt is seven named parts: the instruction, the examples, the station directory, the tool list of the request, the
retrieved passages, the trip state and the question. Stable-first puts the stable parts at the top and the per-request
parts and the question after them; changing-first puts the question and the per-request parts at the top. Reuse is the
longest common token prefix of a call with the call before it, counted on the 4B's tokenizer (plan 8.9). Nothing here
calls a model, and the day of traffic is generated from the case's own items, with a fixed seed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lib import context, instructions, replay, stats, tools

DAY_CALLS = 500                       # the day of traffic: about 500 calls (plan 8.9)
DAY_LABEL = "order-context-for-the-cache/day"
TOOL_SHARE = 0.2                      # one call in five is a tool request; the rest are policy questions
PROSE = instructions.PROSE            # chapter 3's instruction without tools: the one policy calls carry
TOOL_RULE = context.INSTRUCTIONS      # the instruction with the tool rule: the one tool requests carry (chapter 3's rule)
EXAMPLES = ""                         # no shots: no shot set is kept in this book's chapters 3 to 8 for these arms
CLOSING = "Answer the question above."  # changing-first's last turn: one fixed line, so the question sits at the top
LAYOUTS = ("changing-first", "stable-first")
ARMS = ("off", "on")                  # the 0.6B's cache arms: each call cold, or each call warm

# Each vendor's rule, as its page read on 2026-12-17 (notes/research rows 3-4, 6, 8, 9). A vendor reuses a call's common
# prefix with the call before only if the prefix is at least the minimum and the gap since the call before is within the
# lifetime (None: the research file gives no lifetime). At most that much: a vendor may reuse less.
# name, minimum tokens, lifetime seconds, read multiplier, write multiplier, source. Read and write are None where no cost
# line is printed: the book prices Anthropic only (no write multiplier is quoted for OpenAI, and Google's write charge is
# dated 12 January 2027).
REUSE_RULES = (
    ("Anthropic, five-minute cache", 512, 300, 0.1, 1.25, "S1"),
    ("Anthropic, one-hour cache", 512, 3600, 0.1, 2.0, "S1"),
    ("OpenAI, automatic cache", 1024, 300, None, None, "S2"),
    ("Google, implicit cache", 4096, None, None, None, "S3"),
)


def policy_pool() -> list[dict]:
    """Every answerable policy item of the case that the eligibility rule keeps, in item-ID order."""
    rows = [i for i in context.eligible(context.load_items("policy")) if not instructions.is_unanswerable(i)]
    return rows


def _join(texts: list[str]) -> str:
    return "\n\n".join(t for t in texts if t)


def passages_text(kept: list[dict]) -> str:
    return "Tariff clauses:\n" + "\n".join(context.clause_line(c) for c in kept) if kept else ""


def tools_text(tool_list: list[dict]) -> str:
    return "Tools:\n" + "\n".join(context.tool_line(t) for t in tool_list) if tool_list else ""


def _parts(instruction: str, directory: str, tool_block: str, passages: str, question: str) -> dict:
    # Trip state and examples are empty for these items: no conversation and no shot set goes into these prompts.
    return {"instruction": instruction, "examples": EXAMPLES, "directory": directory, "tools": tool_block,
            "passages": passages, "state": "", "question": question}


def policy_parts(item: dict) -> dict:
    """A policy question: chapter 3's instruction, the top five clauses by BM25, the directory, no tool list."""
    question = context.question_of(item)
    kept = instructions.clause_index().top_k(question, instructions.TOP_K)
    return _parts(PROSE, tools.STATIONS_HEADER + tools.directory(), "", passages_text(kept), question)


def tool_parts(item: dict) -> dict:
    """A tool request: the tool rule, the directory, and only the request's own six tools (chapter 6's per-request list)."""
    names = tools.allowed_names(item, tools.tool_names(24))
    listed = [tools.catalogue()[n] for n in names]
    return _parts(TOOL_RULE, tools.STATIONS_HEADER + tools.directory(), tools_text(listed), "",
                  context.question_of(item))


def stable_first(parts: dict) -> list[dict]:
    """Instruction, examples and directory first; then the tool list, passages and trip state; the question last."""
    system = _join([parts["instruction"], parts["examples"], parts["directory"], parts["tools"], parts["passages"],
                    parts["state"]])
    return [{"role": "system", "content": system}, {"role": "user", "content": parts["question"]}]


def changing_first(parts: dict) -> list[dict]:
    """The question first, then the per-request parts; the stable parts last. The closing turn is one fixed line."""
    system = _join(["Question: " + parts["question"], parts["tools"], parts["passages"], parts["state"],
                    parts["instruction"], parts["examples"], parts["directory"]])
    return [{"role": "system", "content": system}, {"role": "user", "content": CLOSING}]


LAYOUT = {"changing-first": changing_first, "stable-first": stable_first}


def layout_ids(tk, parts: dict, layout: str) -> list[int]:
    """The token IDs of one prompt in one layout, on the given model's tokenizer and chat template."""
    return tk.encode_chat(LAYOUT[layout](parts))


def lcp(a: list[int], b: list[int]) -> int:
    """The longest common prefix of two token lists, in tokens: the count a prefix cache can reuse."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def gaps(calls: list[dict]) -> list[int]:
    """Seconds since the call before, for each call of a day in time order. The first call has no gap and counts as 0."""
    return [0] + [calls[i]["at"] - calls[i - 1]["at"] for i in range(1, len(calls))]


def vendor_reuse(prompts: list[list[int]], gap_s: list[int], minimum: int, lifetime: int | None) -> list[int]:
    """Reusable tokens of each call under one vendor rule, at most that much: the common prefix with the call before,
    counted only if that prefix is at least the minimum and the gap since the call before is within the lifetime
    (lifetime None: no limit). A call's reuse is zero otherwise, as a vendor that does not cache it returns no hit."""
    out = []
    for i, r in enumerate(reuse_series(prompts)):
        fresh = lifetime is None or (i > 0 and gap_s[i] <= lifetime)
        out.append(r if r >= minimum and fresh else 0)
    return out


def reuse_series(prompts: list[list[int]]) -> list[int]:
    """Reusable tokens of each call: its longest common prefix with the call before. The first call reuses nothing."""
    return [0] + [lcp(prompts[i - 1], prompts[i]) for i in range(1, len(prompts))]


def token_equivalent(reused: int, prompt: int, read: float, write: float) -> float:
    """One call's input cost in base-token equivalents: reused tokens at the read multiplier, the rest at the write one."""
    return (reused * read + (prompt - reused) * write) / prompt


def day(n: int = DAY_CALLS) -> list[dict]:
    """The day of traffic: n calls in time order, each a policy question or a tool request drawn from the case's items.
    The draw is the seeded generator, so the same n calls come out every run; it is the whole set, not a sample, so
    the figures printed from it carry no interval."""
    rng = stats.rng(DAY_LABEL)
    pool, tool_pool = policy_pool(), tools.dev_items()
    seconds = np.sort(rng.integers(0, 86400, size=n))
    is_tool = rng.random(n) < TOOL_SHARE
    policy_pick = rng.integers(0, len(pool), size=n)
    tool_pick = rng.integers(0, len(tool_pool), size=n)
    calls = []
    for i in range(n):
        if is_tool[i]:
            calls.append({"at": int(seconds[i]), "kind": "tool", "item": tool_pool[int(tool_pick[i])]})
        else:
            calls.append({"at": int(seconds[i]), "kind": "policy", "item": pool[int(policy_pick[i])]})
    return calls


def call_parts(call: dict) -> dict:
    return tool_parts(call["item"]) if call["kind"] == "tool" else policy_parts(call["item"])


def clock(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def recorded_call(folder: Path, token_ids: list[int], arm: str | None = None) -> dict:
    """The recorded call of one prompt under one arm, read from a recording's calls folder."""
    key = replay.job_key({"arm": arm} if arm else {}, token_ids)
    path = folder / "calls" / f"{key}.json"
    if not path.is_file():
        raise replay.ReplayMiss(f"no recorded call for arm {arm!r} of prompt {key[:12]} in {folder.name}")
    call = json.loads(path.read_text(encoding="utf-8"))
    if call.get("key") != key:
        raise ValueError(f"call file {key[:12]} holds another key; the recording is damaged")
    return call


def seconds_of_prefill(tokens_to_eval: int, prompt_tokens: int) -> float:
    """Plan-resize's 0.6B prefill: 170 tokens a second to 4,096, falling linearly to 102 at 8,192 (planner's estimate)."""
    rate = 170.0 if prompt_tokens <= 4096 else 170.0 - (prompt_tokens - 4096) * (68.0 / 4096)
    return tokens_to_eval / rate
