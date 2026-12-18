"""Output formats for chapter 8 (plan 8.8): the prompts, the parsers, the grammar and the scoring the chapter's examples
and queues share.

Four ways to ask for one answer: free text, one JSON object with the schema in the prompt, the same JSON constrained by
a GBNF grammar, and an answer inside XML-style tags. The prompt is chapter 3's instruction (NO_DECLINE: role and answer
form) with the top five clauses by BM25 and no tools; only the format part varies. The 20 items are answerable dev
policy items, drawn once by a named generator, so every arm of every sweep runs the same items.

A parser returns the answer a reply holds, or None when the reply is not valid in its format. Scoring then compares that
value two ways: exactly, and under the item's answer type (lib.score.answer_correct). The gap between them is the
scorer's own error, counted on recorded replies.
"""
from __future__ import annotations

import json
import re

from lib import context, instructions, score, stats
from lib.replay import Replay, ReplayMiss, grammar_key, key_of
from lib.tokens import Tokens

ITEMS_LABEL = "ask-for-structured-output/items"   # the generator that draws the 20 items
N_ITEMS = 20
TOP_K = instructions.TOP_K

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
          "required": ["answer"], "additionalProperties": False}
SCHEMA_TEXT = json.dumps(SCHEMA, separators=(",", ":"))

# Reason-then-answer: the same two fields, in two orders. The model writes its keys in the order the schema lists them.
REASON_FIRST_TEXT = json.dumps({"type": "object", "properties": {
    "reasoning": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["reasoning", "answer"], "additionalProperties": False}, separators=(",", ":"))
ANSWER_FIRST_TEXT = json.dumps({"type": "object", "properties": {
    "answer": {"type": "string"}, "reasoning": {"type": "string"}},
    "required": ["answer", "reasoning"], "additionalProperties": False}, separators=(",", ":"))

# Every setting asks for the same answer form as the free-text arm (instructions.FORM), so the settings differ only in
# the wrapper around the answer.
ANSWER_FORM = ("the answer alone, in the form the question asks: a number, yes or no, a clause ID, a station or "
               "traveller ID, a date as YYYY-MM-DD, or one word")
JSON_INSTRUCTION = "\n".join([
    instructions.ROLE,
    f"Reply with one JSON object and nothing else. Its only key is answer, a string holding {ANSWER_FORM}. "
    "Schema: " + SCHEMA_TEXT,
])
REASON_FIRST_INSTRUCTION = "\n".join([
    instructions.ROLE,
    "Reply with one JSON object and nothing else, with two keys in this order: reasoning, a string of two or three "
    f"sentences that work from the tariff clauses, then answer, a string holding {ANSWER_FORM}. "
    "Schema: " + REASON_FIRST_TEXT,
])
ANSWER_FIRST_INSTRUCTION = "\n".join([
    instructions.ROLE,
    f"Reply with one JSON object and nothing else, with two keys in this order: answer, a string holding {ANSWER_FORM}, "
    "then reasoning, a string of two or three sentences that work from the tariff clauses. Schema: " + ANSWER_FIRST_TEXT,
])
XML_INSTRUCTION = "\n".join([
    instructions.ROLE,
    f"Reply with {ANSWER_FORM}, between <answer> and </answer> tags, and nothing else.",
])

# One instruction per setting. "grammar" is the JSON setting's prompt with the grammar below applied to the reply.
SETTINGS = ("free", "json", "grammar", "xml", "reason-first", "answer-first")
INSTRUCTIONS = {
    "free": instructions.NO_DECLINE,
    "json": JSON_INSTRUCTION,
    "grammar": JSON_INSTRUCTION,
    "xml": XML_INSTRUCTION,
    "reason-first": REASON_FIRST_INSTRUCTION,
    "answer-first": ANSWER_FIRST_INSTRUCTION,
}
JSON_KEYS = {"json": {"answer"}, "grammar": {"answer"},
             "reason-first": {"answer", "reasoning"}, "answer-first": {"answer", "reasoning"}}
MAX_TOKENS = {"free": 32, "json": 256, "grammar": 256, "xml": 256, "reason-first": 256, "answer-first": 256}

# The grammar for the answer object, as llama.cpp's GBNF (plan 6's masked arm introduced grammars). It admits the one
# key, the string value and JSON's escapes, so a reply it constrains parses by construction, unless it stops early.
ANSWER_GRAMMAR = r"""root   ::= "{" ws "\"answer\"" ws ":" ws string ws "}"
string ::= "\"" char* "\""
char   ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
ws     ::= [ \t\n]*
"""

_XML_ANSWER = re.compile(r"\s*<answer>([^<]*)</answer>\s*")


def items() -> list[dict]:
    """The 20 answerable dev policy items every arm runs on: drawn without replacement by the named generator from the
    eligible answerable dev items, in item-ID order."""
    dev = context.load_items("policy", split="dev")
    answerable = [item for item in context.eligible(dev) if not instructions.is_unanswerable(item)]
    picks = stats.rng(ITEMS_LABEL).choice(len(answerable), size=N_ITEMS, replace=False)
    return [answerable[i] for i in sorted(picks.tolist())]


def messages(item: dict, setting: str) -> list[dict]:
    """The chat messages for one item under one setting: the setting's instruction, the top five clauses, the question."""
    return instructions.messages(item, INSTRUCTIONS[setting])


def grammar(setting: str) -> str | None:
    """The GBNF string a setting's reply is constrained by, or None."""
    return ANSWER_GRAMMAR if setting == "grammar" else None


def parse(setting: str, reply: str) -> str | None:
    """The answer the reply holds in this setting's format, or None when the reply is not valid in that format.

    free: one non-empty line, whose text is the answer. xml: exactly one <answer> element, whose text is the answer.
    JSON settings: one object with exactly the setting's keys, and a string answer. A reply cut off at the token limit
    is not valid JSON, so it is None here, and it counts as invalid.
    """
    text = reply.strip()
    if setting == "free":
        return score.normalise(text) if text and "\n" not in text else None
    if setting == "xml":
        match = _XML_ANSWER.fullmatch(reply)
        return match.group(1).strip() if match else None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != JSON_KEYS[setting]:
        return None
    if not isinstance(value["answer"], str) or ("reasoning" in value and not isinstance(value["reasoning"], str)):
        return None
    return value["answer"]


def invalid_reason(setting: str, reply: str) -> str:
    """Why a reply is invalid, in words a retry can show the model (used by the retry prompt)."""
    if setting not in JSON_KEYS:
        return "the reply must be one line with the answer alone"
    try:
        value = json.loads(reply.strip())
    except ValueError as error:
        return f"the reply is not valid JSON ({error.msg} at character {error.pos})"
    if not isinstance(value, dict):
        return "the reply is JSON, but not an object"
    if set(value) != JSON_KEYS[setting]:
        return "the object must have exactly the keys " + ", ".join(sorted(JSON_KEYS[setting]))
    return "the answer must be a string"


def retry_messages(item: dict, setting: str, bad_reply: str) -> list[dict]:
    """The first call's messages, then the invalid reply and one retry request naming the reason. Priced on the retry
    queue, formats-retry-0-6b, which is built after the first queues are recorded."""
    reason = invalid_reason(setting, bad_reply)
    return messages(item, setting) + [
        {"role": "assistant", "content": bad_reply},
        {"role": "user", "content": f"Your reply was not valid: {reason}. Reply again with the answer alone, in the "
                                    "same format, and nothing else."},
    ]


def exact_match(gold: str, value: str) -> bool:
    """The parsed value equals the gold answer character for character. No trimming, no case folding."""
    return value == gold


def normalised_match(gold: str, value: str, answer_type: str) -> bool:
    """The parsed value is right under the item's answer type (numbers as decimals, words and IDs as text)."""
    return score.answer_correct(gold, value, answer_type)


def cut_off(setting: str, reply: str) -> bool:
    """True when a reply stops inside its format: JSON that ends before its object closes, or XML with the opening tag
    and no closing tag. Such a reply is invalid because the token limit stopped it, not because the model chose a form."""
    text = reply.strip()
    if setting in JSON_KEYS:
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            return error.pos >= len(text)
        return False
    return setting == "xml" and "<answer>" in text and "</answer>" not in text


def form_counts(setting: str, replies: list[str], finishes: list[str] | None = None) -> dict[str, int]:
    """How many replies are invalid in this setting, and how many of those were cut off at the token limit. Counted over
    the replies given, in order. With `finishes` (each call's recorded finish_reason, from recorded_finishes), a reply
    is cut off when the model stopped at its token limit ("length"), in any format, free text included; without it,
    cut_off guesses from the text, which misses free text and a JSON reply cut inside a string."""
    invalid = [parse(setting, reply) is None for reply in replies]
    if finishes is None:
        truncated = [cut_off(setting, reply) for reply in replies]
    else:
        truncated = [finish == "length" for finish in finishes]
    return {"invalid": sum(invalid), "cut_off": sum(t and i for t, i in zip(truncated, invalid)),
            "cut_off_valid": sum(t and not i for t, i in zip(truncated, invalid)), "replies": len(replies)}


def _recorded_calls(replay: Replay, model: str, setting: str, items_: list[dict]) -> list[dict]:
    tk = Tokens(model)
    calls = []
    for item in items_:
        ids = tk.encode_chat(messages(item, setting))
        text = grammar(setting)
        key = key_of(ids) if text is None else grammar_key(ids, text)
        path = replay.calls_dir / f"{key}.json"
        if not path.is_file():
            raise ReplayMiss(f"no recorded {setting} call for {item['item_id']} in {replay.folder.name}")
        calls.append(json.loads(path.read_text(encoding="utf-8")))
    return calls


def recorded(replay: Replay, model: str, setting: str, items_: list[dict]) -> list[str]:
    """The recorded reply to each item under one setting, in the order of `items_`. A grammar arm is looked up by its
    grammar key (lib.replay.grammar_key), so the same prompt free and constrained are two recorded calls. Raises
    ReplayMiss for a prompt the recording does not hold, so a changed prompt never gets an old reply. `replay` is a
    lib.replay.Replay on the recording, by name or by folder."""
    return [call["reply"] for call in _recorded_calls(replay, model, setting, items_)]


def recorded_finishes(replay: Replay, model: str, setting: str, items_: list[dict]) -> list[str]:
    """Each recorded call's finish_reason ("stop" or "length"), in the order of `items_`; same lookup as recorded."""
    return [call.get("finish_reason", "stop") for call in _recorded_calls(replay, model, setting, items_)]
