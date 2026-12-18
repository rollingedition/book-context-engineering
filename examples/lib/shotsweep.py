"""The chapter 4 shots sweep: the prompts, the arms, the recorded replies and the form counts (plan 8.4, as cut by the
managing editor's design).

The items are the floor probe's 25 dev policy items (recordings/floor.py). Each prompt is the chapter 3 instruction
without tools (context.INSTRUCTIONS_NO_TOOLS), the top five clauses by BM25, and the shots as prior user and assistant
turns (lib.shots), then the question. The 0.6B's arms are 0, 1, 3 and 8 shots; the 4B's are 0 and 3 shots on 20 of
the 25. Nothing here runs a model: replies come from the recordings, looked up by prompt tokens (lib.replay).
"""
from __future__ import annotations

import re

from lib import context, pilot, replay, retrieval, score, shots, stats
from lib.tokens import Tokens

TOP_K = 5
SHOTS_LABEL = "build-write-instructions/floor/shots-3"   # the floor probe's draw; 1 and 8 nest with its 3
ITEMS_4B_LABEL = "choose-the-examples/items-4b"
ITEMS_4B = 20
FLOOR = "floor-0-6b"          # recorded: the 0.6B's 0 and 3 shots on the 25 items (recordings/floor.py)
SHOTS_06 = "shots-0-6b"       # queued by recordings/shots.py: the 0.6B's 1 and 8 shots on the same 25 items
SHOTS_4B = "shots-4b"         # queued by recordings/shots.py: the 4B's 0 and 3 shots on 20 of the 25
ARMS_06 = (0, 1, 3, 8)
ARMS_4B = (0, 3)
RECORDING_06 = {0: FLOOR, 1: SHOTS_06, 3: FLOOR, 8: SHOTS_06}

# A clause ID or header as the reply: "4.12" or "[4.12, tariff-2027-01, in force from ...]" or "1.4, tariff-2027-01, ...".
HEADER = re.compile(r"^\[?\d+\.\d+,\s*tariff-")
CLAUSE_IDS = {clause["id"] for clause in context.load_clauses()}
FORMS = ("declined", "false_decline", "clause_or_header", "copied_value", "tool_call_json")


def policy_items_25() -> list[dict]:
    """The floor probe's 25 dev policy items: the pilot's policy draw, in item-ID order."""
    return [item for item in pilot.pilot_items() if item["kind"] == "policy"]


def items_4b(items: list[dict]) -> list[dict]:
    """The 20 of the 25 that the 4B runs, drawn by its own named generator; kept in item-ID order."""
    picks = stats.rng(ITEMS_4B_LABEL).choice(len(items), size=ITEMS_4B, replace=False)
    return [items[i] for i in sorted(picks.tolist())]


def demonstrations(k: int) -> list[dict]:
    """The k train shots for every arm of the sweep. draw(k, label) nests: each smaller draw is a subset of a larger."""
    return shots.draw(k, SHOTS_LABEL)


def build_index() -> retrieval.ClauseIndex:
    return retrieval.ClauseIndex(context.load_clauses())


def messages(item: dict, index: retrieval.ClauseIndex, shot_items: list[dict]) -> list[dict]:
    """System (the no-tools instruction, then the top five clauses), the shots as prior turns, then the question."""
    question = context.question_of(item)
    kept = index.top_k(question, TOP_K)
    system = "\n\n".join([
        context.INSTRUCTIONS_NO_TOOLS,
        "Tariff clauses:\n" + "\n".join(context.clause_line(c) for c in kept),
    ])
    return [{"role": "system", "content": system}] + shots.turns(shot_items) + [
        {"role": "user", "content": question}]


def prompt_tokens(tk: Tokens, item: dict, index: retrieval.ClauseIndex, shot_items: list[dict]) -> int:
    """The full prompt's tokens as the queue counts them (the chat as the model reads it)."""
    return tk.count_chat(messages(item, index, shot_items))


def recorded_reply(recording: str, tk: Tokens, item: dict, index: retrieval.ClauseIndex,
                   shot_items: list[dict]) -> str:
    """The recorded reply to this item's prompt. Raises replay.ReplayMiss if the recording has no such call."""
    return replay.Replay(name=recording).answer(tk.encode_chat(messages(item, index, shot_items)))


def form_of(item: dict, reply: str, shot_items: list[dict]) -> dict[str, bool]:
    """The form errors in one reply, each a yes or no (FORMS). Scored in code, never by a model.

    declined: the reply is NOT IN TARIFF. false_decline: declined where the item has an answer. clause_or_header: a
    clause ID or header where a value is asked, and wrong. copied_value: wrong, not a decline, and equal to a shot's
    answer in this prompt. tool_call_json: the reply parses as a JSON object (no tool is offered in these arms).
    """
    text = reply.strip()
    gold_declined = item["answer"] == score.DECLINED
    declined = score.declined(text)
    correct = score.score_item(item, text)["correct"]
    wants_value = item["answer_type"] != "clause_id" and not gold_declined
    shot_answers = {score.normalise(str(shot["answer"])) for shot in shot_items}
    return {
        "declined": declined,
        "false_decline": declined and not gold_declined,
        "clause_or_header": wants_value and not correct and (text in CLAUSE_IDS or HEADER.match(text) is not None),
        "copied_value": not correct and not declined and score.normalise(text) in shot_answers,
        "tool_call_json": score.parse_call(text) is not None,
    }


def count_forms(items: list[dict], replies: list[str], shot_items: list[dict]) -> dict[str, int]:
    """How many replies show each form error, out of len(items); a reply can show more than one."""
    counts = {form: 0 for form in FORMS}
    for item, reply in zip(items, replies):
        for form, yes in form_of(item, reply, shot_items).items():
            counts[form] += int(yes)
    return counts


SHOT_FORMS = ("value", "declined", "clause_id")


def shot_form(shot: dict) -> str:
    """The form of a shot's answer: NOT IN TARIFF is "declined", a clause ID is "clause_id", anything else a "value"."""
    if shot["answer_type"] == "declined" or score.normalise(str(shot["answer"])) == score.DECLINED:
        return "declined"
    return "clause_id" if shot["answer_type"] == "clause_id" else "value"


def shot_forms(shot_items: list[dict]) -> dict[str, int]:
    """How many of the shots answer with each form (SHOT_FORMS); the counts sum to len(shot_items)."""
    counts = {form: 0 for form in SHOT_FORMS}
    for shot in shot_items:
        counts[shot_form(shot)] += 1
    return counts


def correct_flags(items: list[dict], replies: list[str]) -> list[int]:
    """1 where the reply is right, 0 otherwise, per item (the paired form the intervals take)."""
    return [int(score.score_item(item, reply)["correct"]) for item, reply in zip(items, replies)]


def decline_flags(items: list[dict], replies: list[str]) -> tuple[list[int], list[int], list[int]]:
    """Per item: declined, false decline, and answerable (its gold is not NOT IN TARIFF), as 0/1 lists."""
    declined, false, answerable = [], [], []
    for item, reply in zip(items, replies):
        s = score.score_item(item, reply)
        declined.append(int(s["declined"]))
        false.append(int(s["false_decline"]))
        answerable.append(int(item["answer"] != score.DECLINED))
    return declined, false, answerable
