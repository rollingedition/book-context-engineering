"""Context v0 for the railway case, built by concatenation and kept as named parts.

v0 is, in order: the system instructions; every tariff clause the keyword filter matches (lib/retrieval.py); all 12
tools of the tool list; the whole conversation; the question. Matches are kept in clause-ID order (both tariff versions
are candidates, so a stale clause can be pulled in). Each part is a named string, so a token bill can be printed per
part; `rows` does that. Chapter 5 passes its own `pick` (BM25's top k) to `build`; everything else is the same.
Interface frozen by chapter 1 (the builder) and chapter 2 (the parts).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from lib.retrieval import keyword_filter

DATA = Path(__file__).resolve().parents[1] / "data" / "railway"  # examples/data/: the examples run from their own folder

# Answer forms follow the task files' answer types: a number, yes or no, a clause ID, a station or traveller ID, a
# date, a word, or the declined form (plan 7.1). The tool rule names the requests that call for a tool.
INSTRUCTIONS = (
    "You are the travel assistant for Ostrell Rail. Answer the traveller's question using only the tariff "
    "clauses, the tools and the conversation below.\n"
    "Reply with the answer alone, in the form the question asks: a number, yes or no, a clause ID, a station or "
    "traveller ID, a date as YYYY-MM-DD, or one word. Do not explain.\n"
    "If the tariff does not say, reply exactly: NOT IN TARIFF\n"
    "Call a tool only when the traveller asks you to search, quote, book, refund, claim or arrange something. "
    'Then reply with one JSON object only, {"name": TOOL, "arguments": {...}}, using the tool\'s parameter names. '
    "Otherwise answer."
)

# The live 0.6B of chapter 1 gets no tools, so it gets this text instead: the same answer forms, without the tool rule.
INSTRUCTIONS_NO_TOOLS = (
    "You are the travel assistant for Ostrell Rail. Answer the traveller's question using only the tariff clauses and "
    "the conversation below.\n"
    "Reply with the answer alone, in the form the question asks: a number, yes or no, a clause ID, a station or "
    "traveller ID, a date as YYYY-MM-DD, or one word. Do not explain.\n"
    "If the tariff does not say, reply exactly: NOT IN TARIFF"
)

TOOL_LIST = "12"  # the key in tools/lists.json that names the twelve tools v0 gives every call


@dataclass(frozen=True)
class Part:
    name: str
    text: str


@dataclass
class Context:
    item_id: str
    kind: str
    parts: list[Part]
    messages: list[dict]
    kept_clauses: list[dict] = field(default_factory=list)


def _id_key(clause_id: str) -> tuple[int, ...]:
    return tuple(int(x) for x in clause_id.split("."))


def load_clauses() -> list[dict]:
    """Every tariff record (both versions), in clause-ID order, then version."""
    rows = [json.loads(line) for line in (DATA / "tariff" / "clauses.jsonl").read_text(encoding="utf-8").splitlines()]
    return sorted(rows, key=lambda c: (_id_key(c["id"]), c["version"]))


def load_tools() -> list[dict]:
    """The twelve tools of the v0 list, in the list's order, with their schemas."""
    lists = json.loads((DATA / "tools" / "lists.json").read_text(encoding="utf-8"))
    catalogue = {t["name"]: t for t in json.loads((DATA / "tools" / "catalogue.json").read_text(encoding="utf-8"))}
    return [catalogue[name] for name in lists[TOOL_LIST]]


def load_items(kind: str, split: str | None = None) -> list[dict]:
    """Task items of one kind (policy, tools, history, memory), sorted by item ID, optionally one split."""
    rows = [json.loads(line) for line in (DATA / "tasks" / f"{kind}.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if split is None or r["split"] == split]
    return sorted(rows, key=lambda r: r["item_id"])


@lru_cache(maxsize=1)
def _over_threshold() -> dict[str, bool]:
    """The 8K flag by conversation ID: True when the conversation is over 8,000 tokens (token_counts.json)."""
    rows = json.loads((DATA / "conversations" / "token_counts.json").read_text(encoding="utf-8"))["conversations"]
    return {r["conversation_id"]: r["over_threshold"] for r in rows}


def eligible(items: list[dict]) -> list[dict]:
    """Items usable in chapter 1's sample and the pilots: history items only from conversations flagged at most
    8,000 tokens. Other kinds pass unchanged. Order is kept."""
    flags = _over_threshold()
    return [i for i in items if i["kind"] != "history" or not flags[i["conversation_id"]]]


@lru_cache(maxsize=1)
def _conversations() -> dict[str, list[dict]]:
    """Turns by item ID. A history item's row holds only the turn count; its turns are in conversations/."""
    rows = [json.loads(line) for line in (DATA / "conversations" / "history.jsonl").read_text(encoding="utf-8").splitlines()]
    return {r["item_id"]: r["turns"] for r in rows}


def turns_of(item: dict) -> list[dict]:
    """The conversation an item asks about, in order: empty for policy and tool items."""
    if item["kind"] != "history":
        return []
    return _conversations()[item["item_id"]]


def question_of(item: dict) -> str:
    """What the traveller asks: the request for tool items, the question otherwise."""
    return item["request"] if item["kind"] == "tools" else item["question"]


def clause_line(c: dict) -> str:
    return f"[{c['id']}, {c['version']}, in force from {c['effective']}] {c['text']}"


def tool_line(tool: dict) -> str:
    return json.dumps({"name": tool["name"], "description": tool["description"], "parameters": tool["parameters"]},
                      sort_keys=True)


def build(item: dict, clauses: list[dict] | None = None, tools: list[dict] | None = None, pick=None,
          instructions: str = INSTRUCTIONS) -> Context:
    """Context v0 for one item. Pass the loaded clauses and tools when building many.

    `pick(question, clauses)` chooses the clauses; the default is the keyword filter (v0). Chapter 5 passes a
    BM25 top-k picker (lib.retrieval.top_k_picker). `instructions` replaces the system instructions (chapter 1's live
    0.6B passes INSTRUCTIONS_NO_TOOLS)."""
    clauses = load_clauses() if clauses is None else clauses
    tools = load_tools() if tools is None else tools
    question = question_of(item)
    kept = (keyword_filter if pick is None else pick)(question, clauses)
    turns = turns_of(item)

    parts = [
        Part("instructions", instructions),
        Part("clauses", "\n".join(clause_line(c) for c in kept)),
        Part("tools", "\n".join(tool_line(t) for t in tools)),
        Part("conversation", "\n".join(t["text"] for t in turns)),
        Part("question", question),
    ]
    system = "\n\n".join([
        instructions,
        "Tariff clauses:\n" + parts[1].text,
        "Tools:\n" + parts[2].text,
    ])
    messages = [{"role": "system", "content": system}]
    messages += [{"role": t["role"], "content": t["text"]} for t in turns]
    # The last turn of a conversation is the question itself (checked in the tests); do not ask it twice.
    if not turns or turns[-1]["text"] != question:
        messages.append({"role": "user", "content": question})
    return Context(item_id=item["item_id"], kind=item["kind"], parts=parts, messages=messages, kept_clauses=kept)


def gold_present(item: dict, ctx: Context) -> bool | None:
    """Whether every gold clause (in its gold version) is among the kept clauses. None for items without clauses."""
    gold = item.get("gold_clauses")
    if not gold:
        return None
    kept = {(c["id"], c["version"]) for c in ctx.kept_clauses}
    return all((g, item["gold_version"]) in kept for g in gold)


def rows(ctx: Context, tokens) -> list[tuple[str, int]]:
    """A token bill: each part's content tokens, then the template and joins, then the full prompt total."""
    counted = [(p.name, tokens.count(p.text)) for p in ctx.parts]
    total = tokens.count_chat(ctx.messages)
    overhead = total - sum(n for _, n in counted)
    return counted + [("template and joins", overhead), ("total prompt", total)]
