"""The checks in code, as plan section 7.1 defines them.

Policy, history: a reply is correct when it matches the gold answer under the item's answer type. Numbers compare
as decimals (13.2 and 13.20 are the same amount); yes/no and words ignore case; IDs, clause IDs and dates must
match exactly after trimming. The declined form, NOT IN TARIFF, is trimmed of surrounding whitespace and one
trailing full stop, and is case-sensitive.

Tools: the reply must hold one JSON object with a name and an arguments object. Tool accuracy compares the name;
argument accuracy requires the right name and every gold argument (extra arguments are not penalised).
"""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation

DECLINED = "NOT IN TARIFF"
_MISSING = object()


def normalise(reply: str) -> str:
    text = reply.strip()
    if text.endswith("."):
        text = text[:-1]
    return text.strip()


def declined(reply: str) -> bool:
    return normalise(reply) == DECLINED


def _decimal(text) -> Decimal | None:
    try:
        return Decimal(str(text).replace(",", "").strip())
    except InvalidOperation:
        return None


def answer_correct(gold: str, reply: str, answer_type: str) -> bool:
    """One answer against its gold answer, under the item's answer type."""
    if answer_type == "declined" or gold == DECLINED:
        return normalise(reply) == DECLINED
    text = normalise(reply)
    if answer_type in ("number", "int"):
        a, b = _decimal(gold), _decimal(text)
        return a is not None and b is not None and a == b
    if answer_type in ("yesno", "word"):
        return text.lower() == gold.lower()
    return text == gold  # id, iso, clause_id: exact after trimming


def parse_call(reply: str) -> dict | None:
    """The first JSON object in the reply, if it parses to a dict."""
    text = reply.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _arg_correct(got, want) -> bool:
    if got is _MISSING:
        return False
    if isinstance(want, int) and not isinstance(want, bool):
        d = _decimal(got)
        return d is not None and d == Decimal(want)
    return str(got).strip().lower() == str(want).strip().lower()


def score_item(item: dict, reply: str) -> dict:
    """The checks for one item and one reply. Keys: correct, declined, parsed, and for tools tool and args."""
    if item["kind"] == "tools":
        call = parse_call(reply)
        name = call.get("name") if call else None
        arguments = call.get("arguments") if call else None
        tool_ok = name == item["tool"]
        args_ok = tool_ok and isinstance(arguments, dict) and all(
            _arg_correct(arguments.get(k, _MISSING), v) for k, v in item["arguments"].items())
        return {"correct": args_ok, "tool": tool_ok, "args": args_ok, "parsed": call is not None,
                "declined": False}
    gold_declined = item["answer"] == DECLINED
    said_declined = declined(reply)
    return {"correct": answer_correct(item["answer"], reply, item["answer_type"]),
            "declined": said_declined, "parsed": True,
            "false_decline": said_declined and not gold_declined,
            "false_answer": (not said_declined) and gold_declined}


def summarise(items: list[dict], scores: list[dict]) -> dict:
    """Counts with their denominators: correct, items, and for tools the tool and argument counts."""
    if len(items) != len(scores):
        raise ValueError("one score per item")
    out = {"items": len(items), "correct": sum(s["correct"] for s in scores)}
    if items and items[0]["kind"] == "tools":
        out["tool"] = sum(s["tool"] for s in scores)
        out["args"] = sum(s["args"] for s in scores)
    pairs = [(it, s) for it, s in zip(items, scores) if it["kind"] != "tools"]
    answerable = [s for it, s in pairs if it["answer"] != DECLINED]
    unanswerable = [s for it, s in pairs if it["answer"] == DECLINED]
    if answerable:
        out["false_declines"] = sum(s.get("false_decline", False) for s in answerable)
        out["answerable"] = len(answerable)
    if unanswerable:
        out["false_answers"] = sum(s.get("false_answer", False) for s in unanswerable)
        out["unanswerable"] = len(unanswerable)
    return out
