"""Chapter 7's helpers: conversations in which a traveller changes a fact, the prompt of each history arm, the running
summary's prompt, the memory store and its BM25 ranking, and intervals over a mean.

Conversations are generated here from the case's network and random draws (lib/world.py), not read from examples/data.
Each has turns of chat, searches with their results, and one change of a fact; its last turn is the question. Two timings:
- early: the change is the second turn, and turns after it pad the conversation to a target length;
- late: the conversation runs to a checkpoint of 2,048 tokens, where a running summary is written; the change comes
  after the checkpoint, so the summary carries the old value.
Every prompt is at most FULL tokens (checked by checked_tokens). Interface frozen by chapter 7's examples.
"""
from __future__ import annotations

import json
from datetime import timedelta
from functools import lru_cache

import bm25s
import numpy as np

from lib import instructions, score, stats, world  # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.retrieval import bm25_tokens
from lib.tokens import Tokens

CHAPTER = "keep-conversations-and-memory-useful"
SPLIT = "dev"
N_ITEMS = 20
PROBE_ITEMS = 5                 # the probe's conversations: the first five early items
LENGTHS = (2048, 4096)          # the early conversations' padded lengths: the full prompt, in tokens
FULL = 4096                     # the full-history arm, and the 4B's ceiling for every prompt in this chapter
CHECKPOINT = 2048               # the conversation a running summary covers, measured as a prompt of its own
SUMMARY_OUT = 160               # a summary write's output limit (plan-resize: 160 tokens)
SHORT_OUT = 32                  # recordings/queue.py's short-answer limit
ROLE = "You are the travel assistant for Ostrell Rail. Answer the traveller's question using only the conversation below."
INSTRUCTION = "\n".join([ROLE, instructions.FORM])
SUMMARY_INSTRUCTION = ("You write running summaries of travel conversations for Ostrell Rail. For the travel date, the "
                       "number of passengers, the stations, the ticket class and the railcard, give each current value. "
                       "Write at most 120 words.")
QUESTION = {"date": "Before I book, which travel date is on the booking now? Answer as YYYY-MM-DD.",
            "railcard": "Before I book, which railcard is on the booking now? Answer none, young, adult or senior."}
ANSWER_TYPE = {"date": "iso", "railcard": "word"}
FACT_ORDER = ("date", "railcard")                       # early and late items alternate between the two facts
STATE_FIELDS = ("date", "party_size", "origin", "destination", "class", "railcard")
MEMORY_KEYS = ("seat", "railcard", "bike_space")
MEMORY_QUESTION = {"seat": ("Which seat type do I usually prefer? Answer window or aisle.", "word"),
                   "railcard": ("Which railcard do I hold? Answer young, adult or senior.", "word"),
                   "bike_space": ("Do I usually travel with a bicycle? Answer yes or no.", "yesno")}
CHATTER = ["Any delays on the Wrenhill Line today?", "Thanks, that is all for now.",
           "What is the luggage allowance on the Tollmere Line?"]


@lru_cache(maxsize=1)
def tokens() -> Tokens:
    """The 4B's counts and chat template, loaded once."""
    return Tokens("4b")


def _user(text: str) -> dict:
    return {"role": "user", "text": text}


def _assistant(text: str) -> dict:
    return {"role": "assistant", "text": text}


def as_messages(turns: list[dict]) -> list[dict]:
    return [{"role": t["role"], "content": t["text"]} for t in turns]


def full_messages(item: dict) -> list[dict]:
    """The full-history prompt: the instruction, then every turn, the question last."""
    return [{"role": "system", "content": INSTRUCTION}] + as_messages(item["turns"])


def checked_tokens(prompts: list[list[dict]], limit: int = FULL) -> list[int]:
    """The 4B's prompt length of each prompt, asserted at or under the limit (the chapter's ceiling)."""
    counts = [tokens().count_chat(p) for p in prompts]
    assert max(counts) <= limit, f"a prompt has {max(counts)} tokens, over the {limit} ceiling"
    return counts


# --- Conversations -------------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    return {s["station_id"]: s["name"] for s in world.network()["stations"]}


def _start(r) -> dict:
    start = world.TIMETABLE_START
    origin = f"st-{int(r.integers(1, 41)):03d}"
    destination = f"st-{int(r.integers(1, 41)):03d}"
    if destination == origin:
        destination = "st-040" if origin != "st-040" else "st-001"
    return {"date": world.iso(start + timedelta(days=int(r.integers(world.TIMETABLE_DAYS)))),
            "party_size": int(r.integers(1, 5)), "origin": origin, "destination": destination,
            "class": world.pick(r, ["standard", "first"]), "railcard": world.pick(r, ["none"] + world.CARDS)}


def _new_value(r, fact: str, state: dict) -> str:
    """A value of the fact different from the current one, so the change is a real change."""
    if fact == "date":
        while True:
            value = world.iso(world.TIMETABLE_START + timedelta(days=int(r.integers(world.TIMETABLE_DAYS))))
            if value != state["date"]:
                return value
    return world.pick(r, [v for v in ["none"] + world.CARDS if v != state["railcard"]])


def _opening(state: dict) -> dict:
    """The first turn: the journey, and the railcard, so that both facts have a value the summary can carry."""
    names, n = _names(), state["party_size"]
    people = "person" if n == 1 else "people"
    card = "I do not hold a railcard." if state["railcard"] == "none" else f"I hold a {state['railcard']} railcard."
    return _user(f"Hi, I need a train from {names[state['origin']]} to {names[state['destination']]} "
                 f"on {state['date']} for {n} {people}. {card}")


def _change(fact: str, value: str) -> list[dict]:
    text = f"Could we make it {value} instead?" if fact == "date" else f"My railcard is now {value}."
    return [_user(text), _assistant("Noted, I have updated the search.")]


def _chat(r) -> list[dict]:
    topic = world.pick(r, world.CONV_TOPICS).format(line=world.pick(r, world.LINES))
    return [_user(topic), _assistant("I can answer that from the line information.")]


def _search(r, state: dict) -> list[dict]:
    """A search with the current details: its arguments, its result (a tool turn), and a one-line reply."""
    args = {"origin": state["origin"], "destination": state["destination"], "date": state["date"],
            "passengers": state["party_size"]}
    result = world.journey_result(r, state["origin"], state["destination"], state["date"], state["party_size"])
    return [_user("Can you search for trains with those details?"),
            _assistant(json.dumps({"name": "search_journeys", "arguments": args}, sort_keys=True)),
            {"role": "tool", "text": json.dumps(result, sort_keys=True, separators=(",", ":"))},
            _assistant(f"I found {len(result['options'])} options; the first leaves at "
                       f"{result['options'][0]['departs']}.")]


def _block(r, state: dict, kind: str) -> list[dict]:
    return _search(r, state) if kind == "search" else _chat(r)


def _grow(tk: Tokens, r, turns: list[dict], state: dict, kinds: tuple, target: int, tail: list[dict]) -> list[dict]:
    """Append filler blocks, in a random order of kinds, while the prompt with the tail stays at or under target."""
    while True:
        # Random kinds first, then small chat blocks: a large search that does not fit must not stop the fill early.
        order = [kinds[int(r.integers(len(kinds)))] for _ in range(len(kinds))] + ["chat"] * 4
        for kind in order:
            block = _block(r, state, kind)
            candidate = turns + block
            if tk.count_chat([{"role": "system", "content": INSTRUCTION}] + as_messages(candidate + tail)) <= target:
                turns = candidate
                break
        else:
            return turns


def _question(fact: str) -> dict:
    return _user(QUESTION[fact])


def _item(item_id: str, timing: str, fact: str, old: str, state: dict, turns: list[dict], checkpoint) -> dict:
    return {"item_id": item_id, "kind": "history", "split": SPLIT, "timing": timing, "fact": fact,
            "question": QUESTION[fact], "answer": state[fact], "stale": old, "answer_type": ANSWER_TYPE[fact],
            "checkpoint": checkpoint, "state": dict(state), "turns": turns}


def _early(tk: Tokens, index: int, fact: str, target: int) -> dict:
    r = world.rng(f"{CHAPTER}/early/{index}")   # the same start at every length: the arms are paired
    state = _start(r)
    old = state[fact]
    new = _new_value(r, fact, state)
    turns = [_opening(state)] + _change(fact, new)
    state[fact] = new
    question = _question(fact)
    turns = _grow(tk, r, turns, state, ("chat", "search"), target, [question])
    turns.append(question)
    return _item(f"early-{index + 1:02d}", "early", fact, old, state, turns, None)


def _late(tk: Tokens, index: int, fact: str) -> dict:
    r = world.rng(f"{CHAPTER}/late/{index}")
    state = _start(r)
    old = state[fact]
    new = _new_value(r, fact, state)
    turns = [_opening(state)]
    turns = _grow(tk, r, turns, state, ("chat", "search"), CHECKPOINT, [])
    checkpoint = len(turns)                      # the summary covers turns[:checkpoint], written with the old value
    question = _question(fact)
    tail = _change(fact, new) + [_user(world.pick(r, world.CONV_TOPICS).format(line=world.pick(r, world.LINES))),
                                 _assistant("I can answer that from the line information.")]
    turns = _grow(tk, r, turns, state, ("chat",), FULL, tail + [question])
    state[fact] = new
    turns = turns + tail + [question]
    return _item(f"late-{index + 1:02d}", "late", fact, old, state, turns, checkpoint)


@lru_cache(maxsize=None)
def _early_items(length: int) -> tuple:
    tk = tokens()
    return tuple(_early(tk, i, FACT_ORDER[i % 2], length) for i in range(N_ITEMS))


@lru_cache(maxsize=None)
def _late_items() -> tuple:
    tk = tokens()
    return tuple(_late(tk, i, FACT_ORDER[i % 2]) for i in range(N_ITEMS))


def early_items(length: int) -> list[dict]:
    """The 20 early conversations padded to `length` tokens of full prompt (2,048 or 4,096), dev split."""
    if length not in LENGTHS:
        raise ValueError(f"the early conversations are padded to {LENGTHS}, not {length}")
    return list(_early_items(length))


def late_items() -> list[dict]:
    """The 20 late conversations: a checkpoint at 2,048 tokens, then the change, then the question (full 4,096)."""
    return list(_late_items())


def probe_items(length: int) -> list[dict]:
    return early_items(length)[:PROBE_ITEMS]


# --- The arms' prompts ----------------------------------------------------------------------------------------------

def transcript(turns: list[dict]) -> str:
    labels = {"user": "Traveller", "assistant": "Assistant", "tool": "Tool result"}
    return "\n".join(f"{labels[t['role']]}: {t['text']}" for t in turns)


def summary_messages(item: dict) -> list[dict]:
    """The summary write: the conversation to the checkpoint, and the summary instruction. Written once per conversation."""
    return [{"role": "system", "content": SUMMARY_INSTRUCTION},
            {"role": "user", "content": "Conversation so far:\n" + transcript(item["turns"][:item["checkpoint"]])}]


def running_summary_messages(item: dict, summary: str) -> list[dict]:
    """The running-summary arm: the instruction, the summary as the 4B wrote it at the checkpoint, and the question."""
    system = INSTRUCTION + "\n\nRunning summary of the conversation so far:\n" + summary.strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": item["question"]}]


def trip_state_messages(item: dict) -> list[dict]:
    """The trip-state arm: the fields the code keeps, updated at each change, and the question."""
    fields = {k: item["state"][k] for k in STATE_FIELDS}
    system = INSTRUCTION + "\n\nTrip state, updated from each change:\n" + json.dumps(fields, sort_keys=True)
    return [{"role": "system", "content": system}, {"role": "user", "content": item["question"]}]


def answers(prompts: list[list[dict]], recording: str) -> list[str]:
    """The recorded 4B's reply to each prompt, by its token IDs. A prompt the recording does not hold raises ReplayMiss."""
    tk, replay = tokens(), Replay(name=recording)
    return [replay.lookup(tk.encode_chat(p))["reply"] for p in prompts]


def correct(item: dict, reply: str) -> bool:
    return score.answer_correct(item["answer"], reply, item["answer_type"])


def stale(item: dict, reply: str) -> bool:
    """The reply gives the value the traveller changed away from."""
    return score.answer_correct(item["stale"], reply, item["answer_type"])


# --- Memory across sessions -----------------------------------------------------------------------------------------

def _memory_statement(key: str, value: str, first: bool) -> str:
    if key == "seat":
        return f"I always pick a {value} seat." if first else f"From now on I want a {value} seat."
    if key == "railcard":
        return f"I hold a {value} railcard." if first else f"My railcard has changed to a {value} railcard."
    if first:
        return "I usually travel with a bicycle." if value == "yes" else "I do not travel with a bicycle."
    return "I usually travel with a bicycle." if value == "yes" else "I no longer travel with a bicycle."


def _memory_values(r) -> dict:
    return {"seat": world.pick(r, ["window", "aisle"]), "railcard": world.pick(r, world.CARDS),
            "bike_space": world.pick(r, ["yes", "no"])}


@lru_cache(maxsize=1)
def memory_items() -> tuple:
    """Twenty dev travellers, each with three keys stated in session 1. The asked key changes in session 2 for ten
    of them. `store` is what the write rule keeps (the latest value per key); `statements` is every user statement,
    with its key and value (None for chatter), and `gold` is the statement that states the current value."""
    items = []
    ids = [int(x) for x in world.rng(f"{CHAPTER}/memory/travellers").choice(500, size=N_ITEMS, replace=False)]
    for i in range(N_ITEMS):
        r = world.rng(f"{CHAPTER}/memory/{i}")
        values = _memory_values(r)
        key = MEMORY_KEYS[i % 3]
        old = values[key]
        statements = [{"session": 1, "key": k, "value": values[k], "text": _memory_statement(k, values[k], True)}
                      for k in MEMORY_KEYS]
        statements.append({"session": 1, "key": None, "value": None, "text": CHATTER[0]})
        if i % 2 == 0:
            values[key] = world.pick(r, [v for v in _memory_options(key) if v != old])
            statements.append({"session": 2, "key": key, "value": values[key],
                               "text": _memory_statement(key, values[key], False)})
        sessions = 3 + int(r.integers(3))
        for s in range(2, sessions + 1):
            statements.append({"session": s, "key": None, "value": None, "text": CHATTER[s % len(CHATTER)]})
        gold = max(n for n, st in enumerate(statements) if st["key"] == key)
        question, answer_type = MEMORY_QUESTION[key]
        items.append({"item_id": f"memory-{i + 1:02d}", "kind": "memory", "split": SPLIT, "key": key,
                      "question": question, "answer": values[key], "stale": old, "answer_type": answer_type,
                      "traveller_id": f"t-{ids[i] + 1:05d}", "store": dict(values),
                      "statements": statements, "gold": gold, "changed": i % 2 == 0})
    return tuple(items)


def _memory_options(key: str) -> list[str]:
    return {"seat": ["window", "aisle"], "railcard": list(world.CARDS), "bike_space": ["yes", "no"]}[key]


def memory_messages(item: dict) -> list[dict]:
    """The 4B's read by key: the store's lines, one per key, and the question."""
    lines = "\n".join(f"{k}: {item['store'][k]}" for k in MEMORY_KEYS)
    header = f"\n\nStored memory for traveller {item['traveller_id']}, one value per key (the value written last):\n"
    system = INSTRUCTION + header + lines
    return [{"role": "system", "content": system}, {"role": "user", "content": item["question"]}]


def rank_statements(question: str, texts: list[str]) -> list[int]:
    """BM25 over the statements, no model: indexes of the statements that score above zero, best first. Ties keep the
    earlier statement first, so the ranking is the same on every run."""
    index = bm25s.BM25()
    index.index([bm25_tokens(t) for t in texts], show_progress=False)
    scores = index.get_scores(bm25_tokens(question))
    order = sorted(range(len(texts)), key=lambda i: (-round(float(scores[i]), 9), i))
    return [i for i in order if scores[i] > 0]


# --- Intervals over a mean --------------------------------------------------------------------------------------------

def mean_interval(values, label: str) -> tuple[float, float, float]:
    """The mean of the values with its 95% bootstrap interval over items: (mean, low, high)."""
    v = np.asarray(values, dtype=float)
    idx = stats.rng(label).integers(0, len(v), size=(stats.RESAMPLES, len(v)))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5], method="linear")
    return float(v.mean()), float(lo), float(hi)
