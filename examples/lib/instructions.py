"""Chapter 3's instruction variants, the 20 dev items they run on, and the scores of their recorded replies.

The chapter 3 instruction is context.INSTRUCTIONS_NO_TOOLS: prose, with the decline line last. Each variant keeps the
same rules and changes one thing: the decline line (dropped, or moved to the start), the structure (XML tags, JSON), or
the length (short, long). Every prompt holds the top five clauses by BM25 and no tools (P3-3), so the instruction is
the only thing that varies. Runs no model: replies are looked up by the token IDs of each prompt (lib.replay).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from lib import context, retrieval, score, stats  # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.tokens import Tokens

CHAPTER = "write-instructions-the-model-follows"
TOP_K = 5
ITEMS_LABEL = f"{CHAPTER}/items"              # the generator that draws the 10 answerable items
ANSWERABLE_DRAWN = 10
DECLINE = "If the tariff does not say, reply exactly: NOT IN TARIFF"

# The rules, as the chapter 3 instruction states them. PROSE is their joined text, with the decline line last.
ROLE = ("You are the travel assistant for Ostrell Rail. Answer the traveller's question using only the tariff clauses "
        "and the conversation below.")
FORM = ("Reply with the answer alone, in the form the question asks: a number, yes or no, a clause ID, a station or "
        "traveller ID, a date as YYYY-MM-DD, or one word. Do not explain.")

PROSE = context.INSTRUCTIONS_NO_TOOLS
NO_DECLINE = "\n".join([ROLE, FORM])
RULE_FIRST = "\n".join([DECLINE, ROLE, FORM])
SHORT = ("You are the travel assistant for Ostrell Rail. Answer from the tariff clauses and the conversation below.\n"
         "Reply with the answer alone, as a number, yes or no, a clause ID, a station or traveller ID, a date as "
         "YYYY-MM-DD, or one word. Do not explain.\n" + DECLINE)
LONG = ("You are the travel assistant for Ostrell Rail. Your job is to answer the traveller's question, using only the "
        "tariff clauses and the conversation below and not anything else you know about rail travel.\n"
        "Reply with the answer alone, in the form the question asks: a number, yes or no, a clause ID, a station or "
        "traveller ID, a date as YYYY-MM-DD, or one word. Do not explain, because the reply is scored in code, which "
        "expects only the answer.\n" + DECLINE)
JSON_RULE = json.dumps({"role": ROLE, "answer_form": FORM, "when_the_tariff_is_silent": "reply exactly: NOT IN TARIFF"},
                       indent=2, ensure_ascii=False)
XML_RULE = (f"<role>{ROLE}</role>\n"
            f"<answer_form>{FORM}</answer_form>\n"
            f"<decline_rule>{DECLINE}</decline_rule>")

# The arms of each queue (recordings/instructions.py). "prose" is the chapter 3 instruction on both queues.
ARMS_4B = {"prose": PROSE, "prose-no-decline": NO_DECLINE, "json": JSON_RULE}
ARMS_06B = {"prose": PROSE, "xml": XML_RULE, "json": JSON_RULE, "rule-first": RULE_FIRST, "short": SHORT, "long": LONG}

HEADER = re.compile(r"^\[?\d+\.\d+,\s*tariff-")   # "[4.12, tariff-2027-01, in force from ...]" or "1.4, tariff-2027-01, ..."


@lru_cache(maxsize=1)
def clause_index() -> retrieval.ClauseIndex:
    """BM25 over every clause, both tariff versions. Built once."""
    return retrieval.ClauseIndex(context.load_clauses())


@lru_cache(maxsize=1)
def _clause_ids() -> frozenset[str]:
    return frozenset(clause["id"] for clause in context.load_clauses())


def items() -> list[dict]:
    """The 20 dev policy items every arm runs on: all 10 unanswerable dev items (no gold clauses), then 10 answerable
    ones drawn without replacement by the named generator from the eligible answerable dev items, in item-ID order."""
    dev = context.load_items("policy", split="dev")
    unanswerable = [item for item in dev if is_unanswerable(item)]
    answerable = [item for item in context.eligible(dev) if not is_unanswerable(item)]
    picks = stats.rng(ITEMS_LABEL).choice(len(answerable), size=ANSWERABLE_DRAWN, replace=False)
    return unanswerable + [answerable[i] for i in sorted(picks.tolist())]


def is_unanswerable(item: dict) -> bool:
    """True for an item the tariff does not answer: it has no gold clauses, and its answer is the declined form."""
    return not item.get("gold_clauses")


def subset(values: list, items_: list[dict], unanswerable: bool) -> list:
    """The values of the items that are unanswerable (or answerable), in their order."""
    return [v for v, item in zip(values, items_) if is_unanswerable(item) == unanswerable]


DATE_PREFIX = re.compile(r"^On \d{4}-\d{2}-\d{2}, ")


def underlying_question(item: dict) -> str:
    """The question without its date. The same question asked on two dates is one underlying question. Raises when the
    question has no date prefix, so a changed item set cannot pass silently."""
    text = item["question"]
    stripped = DATE_PREFIX.sub("", text, count=1)
    if stripped == text:
        raise ValueError(f"{item['item_id']}: the question has no date prefix to remove")
    return stripped


def distinct_questions(items_: list[dict]) -> int:
    """How many different underlying questions the items ask (dates removed)."""
    return len({underlying_question(item) for item in items_})


def declines_by_kind(replies: list[str], items_: list[dict]) -> dict[str, int]:
    """The declines among the unanswerable items and among the answerable ones."""
    declined = [score.declined(reply) for reply in replies]
    return {
        "unanswerable": sum(d for d, item in zip(declined, items_) if is_unanswerable(item)),
        "answerable": sum(d for d, item in zip(declined, items_) if not is_unanswerable(item)),
    }


def gold_in_top_k(item: dict, k: int = TOP_K) -> bool:
    """True when one of the item's gold clauses is among the top k clauses the prompt holds. An unanswerable item has
    no gold clause, so it is False."""
    gold = set(item.get("gold_clauses") or [])
    top = {clause["id"] for clause in clause_index().top_k(context.question_of(item), k)}
    return bool(gold & top)


def messages(item: dict, instruction: str) -> list[dict]:
    """The chapter 3 prompt: a system message with the instruction and the top five clauses, then the question."""
    question = context.question_of(item)
    kept = clause_index().top_k(question, TOP_K)
    system = "\n\n".join([instruction, "Tariff clauses:\n" + "\n".join(context.clause_line(c) for c in kept)])
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def recorded_replies(recording: str, model: str, instruction: str, items_: list[dict]) -> list[str]:
    """The recorded model's reply to each item's prompt under one instruction, in the order of `items_`. Raises
    ReplayMiss for a prompt the recording does not hold, so a changed prompt never gets an old reply."""
    tk, replay = Tokens(model), Replay(name=recording)
    return [replay.answer(tk.encode_chat(messages(item, instruction))) for item in items_]


def arm_scores(recording: str, model: str, instruction: str, items_: list[dict]) -> dict[str, list]:
    """Per item, for one arm: the reply, whether it is correct, a false answer (answered an unanswerable item) and a
    false decline (declined an answerable item). lib.score gives the last two; they are 0 or 1 for every item."""
    replies = recorded_replies(recording, model, instruction, items_)
    scored = [score.score_item(item, reply) for item, reply in zip(items_, replies)]
    return {
        "replies": replies,
        "correct": [int(s["correct"]) for s in scored],
        "false_answer": [int(s["false_answer"]) for s in scored],
        "false_decline": [int(s["false_decline"]) for s in scored],
    }


def is_tool_call(reply: str) -> bool:
    """A reply that opens a JSON object, the form of a tool call. A call cut off at the token limit still counts."""
    return reply.strip().startswith("{")


def form_error(item: dict, reply: str) -> dict[str, bool]:
    """The form errors one reply can make, counted in code: a tool-call JSON object where no tool was offered, a clause
    ID or a clause header where a value is asked (a clause-ID item asks for one, so it is excluded), and a decline."""
    text = reply.strip()
    return {
        "tool_call": is_tool_call(reply),
        "clause_or_header": item["answer_type"] != "clause_id" and (text in _clause_ids() or bool(HEADER.match(text))),
        "declined": score.declined(reply),
    }


def form_counts(items_: list[dict], replies: list[str]) -> dict[str, int]:
    """How many replies make each form error, over the items given."""
    errors = [form_error(item, reply) for item, reply in zip(items_, replies)]
    return {key: sum(e[key] for e in errors) for key in ("tool_call", "clause_or_header", "declined")}


def mean_prompt_tokens(model: str, instruction: str, items_: list[dict]) -> float:
    """The mean prompt length in tokens (the chat template included) of one arm, on the model's tokenizer."""
    tk = Tokens(model)
    return sum(tk.count_chat(messages(item, instruction)) for item in items_) / len(items_)


def print_error_counts(items: list[dict], prose: dict, bare: dict) -> None:
    """The counts behind chapter 3's decline claim: the items, the distinct unanswerable questions, what the false
    answers without the rule said, and whether each false decline had its gold clause in the top five."""
    unanswerable = [item for item in items if is_unanswerable(item)]
    answerable = [item for item in items if not is_unanswerable(item)]
    print(f"recorded 4B, dev items in the comparison: {len(items)}")
    print(f"recorded 4B, dev items in the comparison, unanswerable: {len(unanswerable)}")
    print(f"recorded 4B, dev items in the comparison, answerable: {len(answerable)}")
    print(f"recorded 4B, unanswerable items, distinct underlying questions, out of {len(unanswerable)}: "
          f"{distinct_questions(unanswerable)}")
    false_answer_replies = [reply for reply, item, error in zip(bare["replies"], items, bare["false_answer"]) if error]
    said_no = sum(reply.strip() == "no" for reply in false_answer_replies)
    print(f"recorded 4B, false answers without the decline rule, replies that are no, out of {len(unanswerable)}: {said_no}")
    print(f"recorded 4B, false answers without the decline rule, other replies, out of {len(unanswerable)}: "
          f"{len(false_answer_replies) - said_no}")
    false_declines = [item for item, error in zip(items, prose["false_decline"]) if error]
    print(f"recorded 4B, false declines with the decline rule, answerable items, out of {len(answerable)}: {len(false_declines)}")
    with_gold = sum(gold_in_top_k(item) for item in false_declines)
    print(f"recorded 4B, false declines with the decline rule, gold clause in the top five, out of {len(false_declines)}: {with_gold}")


def printers(prefix: str, model: str):
    """rate(text, figure, values, split) and diff(text, figure, variant, baseline, split), each figure on its own
    label under prefix; diff is variant minus baseline, paired on the same items."""
    def rate(text: str, figure: str, values: list, split: str) -> None:
        value, lo, hi = stats.rate_interval(values, f"{prefix}/{figure}")
        print(f"{text}:", stats.fmt_rate(value, lo, hi, len(values), model, split))
    def diff(text: str, figure: str, variant: list, baseline: list, split: str) -> None:
        value, lo, hi = stats.paired_difference(variant, baseline, f"{prefix}/{figure}")
        print(f"{text}:", stats.fmt_diff(value, lo, hi, len(variant), model, split))
    return rate, diff
