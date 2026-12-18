"""The budget packer: fits one item's context to a token budget by priority, counting the full rendered prompt.

Priority, highest first:
1. The instructions and the question. Always kept; a budget that cannot hold them raises BudgetTooSmall.
2. The tariff clauses, in the order the picker gave them (v0's keyword filter: clause-ID order, both versions).
3. The conversation, from its newest turn back.
4. The tools, in list order.

A unit is one whole clause line, one whole turn or one whole tool line; nothing is cut inside a unit. Within a tier the
kept units are the first (clauses, tools) or the last (conversation) that fit: a tier stops at its first unit that does
not fit, so a dropped unit is never followed by a kept one of the same tier. A lower tier gets only what the tiers above
left. The count is Tokens.count_chat over the messages the kept parts make, so the packed prompt's count is the count
the runtime reports for it. With a budget that holds the whole context, the messages equal context.build's messages.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lib import context
from lib.retrieval import keyword_filter
from lib.tokens import Tokens

TIERS = ("clauses", "conversation", "tools")


class BudgetTooSmall(ValueError):
    """The instructions and the question alone are more tokens than the budget."""


@dataclass
class Packed:
    """One item's packed context. `kept` and `dropped` count units per tier; `kept_clauses` is what gold_present reads."""
    item_id: str
    budget: int
    total: int
    messages: list[dict]
    kept_clauses: list[dict]
    kept: dict[str, int] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)


def _split(item: dict) -> tuple[list[dict], dict]:
    """The turns before the question, and the question's own message. A history item's last turn is its question."""
    question = context.question_of(item)
    turns = context.turns_of(item)
    if turns and turns[-1]["text"] == question:
        return turns[:-1], {"role": turns[-1]["role"], "content": question}
    return turns, {"role": "user", "content": question}


def messages_for(instructions: str, clause_units: list[str], tool_units: list[str], turns: list[dict],
                 final: dict) -> list[dict]:
    """The messages in context.build's layout: the system message, the kept turns, then the question."""
    system = "\n\n".join([instructions,
                          "Tariff clauses:\n" + "\n".join(clause_units),
                          "Tools:\n" + "\n".join(tool_units)])
    return [{"role": "system", "content": system}] + [{"role": t["role"], "content": t["text"]} for t in turns] + [final]


def pack(item: dict, tk: Tokens, budget: int, clauses: list[dict] | None = None, tools: list[dict] | None = None,
         pick=None, instructions: str = context.INSTRUCTIONS) -> Packed:
    """Pack one item's v0 context to `budget` full-prompt tokens. `pick` chooses the clauses in priority order
    (default: the keyword filter); pass the same arguments as context.build."""
    clauses = context.load_clauses() if clauses is None else clauses
    tools = context.load_tools() if tools is None else tools
    ordered = (keyword_filter if pick is None else pick)(context.question_of(item), clauses)
    earlier, final = _split(item)
    clause_units = [context.clause_line(c) for c in ordered]
    tool_units = [context.tool_line(t) for t in tools]

    def trial(n_clauses: int, n_turns: int, n_tools: int) -> tuple[bool, list[dict], int]:
        turns = earlier[len(earlier) - n_turns:] if n_turns else []
        messages = messages_for(instructions, clause_units[:n_clauses], tool_units[:n_tools], turns, final)
        total = tk.count_chat(messages)
        return total <= budget, messages, total

    fits, _, base = trial(0, 0, 0)
    if not fits:
        raise BudgetTooSmall(f"{item['item_id']}: the instructions and the question take {base:,} tokens, "
                             f"more than the {budget:,}-token budget")
    n_clauses = n_turns = n_tools = 0
    while n_clauses < len(clause_units) and trial(n_clauses + 1, n_turns, n_tools)[0]:
        n_clauses += 1
    while n_turns < len(earlier) and trial(n_clauses, n_turns + 1, n_tools)[0]:
        n_turns += 1
    while n_tools < len(tool_units) and trial(n_clauses, n_turns, n_tools + 1)[0]:
        n_tools += 1
    _, messages, total = trial(n_clauses, n_turns, n_tools)
    return Packed(
        item_id=item["item_id"], budget=budget, total=total, messages=messages,
        kept_clauses=ordered[:n_clauses],
        kept={"clauses": n_clauses, "conversation": n_turns, "tools": n_tools},
        dropped={"clauses": len(clause_units) - n_clauses, "conversation": len(earlier) - n_turns,
                 "tools": len(tool_units) - n_tools},
    )


def gold_dropped(item: dict, packed: Packed, clauses: list[dict], tools: list[dict]) -> bool:
    """Whether packing dropped a gold clause that the item's full v0 context had. An item that lacks a gold clause
    in v0 itself is not counted: the packing did not drop it."""
    if context.gold_present(item, packed) is not False:
        return False
    return context.gold_present(item, context.build(item, clauses, tools)) is True


def count_chat_with_tools(tk: Tokens, messages: list[dict], tools: list[dict]) -> int:
    """Tokens.count_chat with the chat template's own `tools` argument, which lists each tool in the system message.
    Tokens.render takes no tools, so this renders the same template with the argument added. Used by
    template-overhead only; the packer counts tools as text, as v0 does."""
    flag = tk.enable_thinking
    extra = {} if flag is None else {"enable_thinking": flag}
    text = tk._template.render(messages=messages, tools=tools, add_generation_prompt=True, **extra)
    return tk.count(text)


def tool_functions(tools: list[dict]) -> list[dict]:
    """Each tool in the chat template's own `tools` form, the form its tool argument takes."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["parameters"]}} for t in tools]


def template_tools_cost(tk: Tokens, tools: list[dict]) -> tuple[int, float, float]:
    """The chat template's tools block for these tools, when they are passed through its own tool argument:
    (block, fixed part, marginal per tool). The block is fixed part + marginal x tools; the fixed part is what the
    block costs before its first tool, and the marginal is the average of the tools after the first."""
    functions = tool_functions(tools)
    hello = [{"role": "user", "content": "hi"}]
    without = count_chat_with_tools(tk, hello, [])
    block = count_chat_with_tools(tk, hello, functions) - without
    one = count_chat_with_tools(tk, hello, functions[:1]) - without
    marginal = (block - one) / (len(functions) - 1)
    return block, one - marginal, marginal
