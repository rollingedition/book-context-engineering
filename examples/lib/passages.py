"""Chapter 5's helpers: the 20 dev items, the passages each arm places, the prompts the queues record, and the budget.

Passages are the tariff clauses a prompt carries, in the header format v0 prints (clause ID, version, date; context.clause_line).
Every prompt is the chapter 3 instruction (context.INSTRUCTIONS_NO_TOOLS), the passages, and the question, with no tools,
laid out as lib.instructions.messages lays them out. Nothing here runs a model: recordings/passages.py enqueues the prompts,
and the examples read the replies through lib.replay, so an unrecorded prompt is a miss, never a guess.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from lib import context, retrieval, score, stats  # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.tokens import Tokens

BOOK = Path(__file__).resolve().parents[2]
CHAPTER = "place-retrieved-passages"
ITEMS_LABEL = f"{CHAPTER}/items"            # the draw of the 20 dev items (whole-version answerable items)
N_ITEMS = 20
TOP_K = (1, 3, 5)                           # the 4B's top-k arms; 5 is also the top-five arm of the whole tariff
TOP_FIVE = 5
POSITIONS = ("first", "middle", "last")
POSITION_TOKENS = 2048                      # the full prompt's fixed length in the position arms (plan 7.3)
NEAR_DUPLICATE = 0.8                        # Jaccard over BM25 tokens at or above which a clause is a near-duplicate
OUTPUT_TOKENS = 32                          # recordings/queue.py's short-answer limit (MAX_TOKENS["short"])
PREFIX_MARK = "<|im_start|>user\n"          # the chat template's opening of the user turn (Qwen3, both sizes)


# Each model's context window, as recordings/queue.py sets it (N_CTX). Copied here because the checker runs examples
# from a copy that holds no recordings/; tests/test_passages.py reads N_CTX from the recorder and fails if they differ.
WINDOWS = {"0.6b": 16384, "4b": 32768}


def windows() -> dict[str, int]:
    return dict(WINDOWS)


def _id_key(clause_id: str) -> tuple[int, ...]:
    return tuple(int(x) for x in clause_id.split("."))


@lru_cache(maxsize=1)
def clauses() -> list[dict]:
    """Both tariff versions, in clause-ID order then version (context.load_clauses)."""
    return context.load_clauses()


@lru_cache(maxsize=1)
def index() -> retrieval.ClauseIndex:
    """BM25 over every clause, both versions. Built once."""
    return retrieval.ClauseIndex(clauses())


def gold_keys(item: dict) -> set[tuple[str, str]]:
    """The item's gold clauses as (clause ID, gold version) pairs."""
    return {(g, item["gold_version"]) for g in item["gold_clauses"]}


def _answerable_pool() -> dict[str, list[dict]]:
    """Dev policy items that the tariff answers and that are not amendment-dependent, by gold version."""
    pool: dict[str, list[dict]] = {}
    for item in context.load_items("policy", split="dev"):
        if item["gold_clauses"] and not item["amendment_dependent"]:
            pool.setdefault(item["gold_version"], []).append(item)
    return pool


def whole_version() -> str:
    """The one tariff version the whole-tariff arm uses: the version with more answerable dev items (ties: the earlier)."""
    pool = _answerable_pool()
    return max(sorted(pool), key=lambda v: len(pool[v]))


def items() -> list[dict]:
    """The 20 dev items every arm of this chapter runs on: answerable, gold version whole_version(), drawn without
    replacement by the named generator, in item-ID order. Top-k, position, the whole tariff and the trim arms all use
    these 20, so their differences are paired."""
    pool = _answerable_pool()[whole_version()]
    picks = stats.rng(ITEMS_LABEL).choice(len(pool), size=N_ITEMS, replace=False)
    return [pool[i] for i in sorted(picks.tolist())]


def stale_items() -> list[dict]:
    """The dev amendment-dependent items. Twenty are wanted; if fewer exist, every one is used (the caller says so)."""
    dev = context.load_items("policy", split="dev")
    return [item for item in dev if item["amendment_dependent"]][:N_ITEMS]


def ranked(item: dict) -> list[dict]:
    """Every clause BM25 scores above zero for the item's question, best first (both versions)."""
    return [c for c, _ in index().ranked(context.question_of(item))]


def top_k(item: dict, k: int) -> list[dict]:
    return index().top_k(context.question_of(item), k)


def messages(question: str, kept: list[dict], instruction: str = context.INSTRUCTIONS_NO_TOOLS) -> list[dict]:
    """The prompt's messages in lib.instructions' layout: the system message (instruction, then the passages), the question."""
    system = "\n\n".join([instruction, "Tariff clauses:\n" + "\n".join(context.clause_line(c) for c in kept)])
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def top_k_messages(item: dict, k: int) -> list[dict]:
    return messages(context.question_of(item), top_k(item, k))


def gold_present(item: dict, kept: list[dict]) -> bool:
    """Every gold clause, in its gold version, is among the kept clauses (context.gold_present's rule)."""
    return gold_keys(item) <= {(c["id"], c["version"]) for c in kept}


def gold_share(item: dict, kept: list[dict]) -> float:
    """The share of the item's gold clauses (in their gold version) that are among the kept clauses. Averaged over items,
    this is recall at k as the style sheet defines it; gold_present is the stricter, all-or-nothing form."""
    gold = gold_keys(item)
    return len(gold & {(c["id"], c["version"]) for c in kept}) / len(gold)


def answer_present(item: dict, kept: list[dict]) -> bool:
    """The gold answer's value, as score.normalise gives it, appears in the text of the kept clauses. The header is not
    counted, so a clause ID as the answer is found only where its text carries it."""
    value = score.normalise(item["answer"])
    text = " ".join(c["text"] for c in kept)
    return re.search(rf"(?<![\w.,]){re.escape(value)}(?![\d]|[A-Za-z_]|\.\d)", text, re.IGNORECASE) is not None


# --- Position: the gold clauses as one block, first, middle or last among whole filler clauses. ------------------

def _gold_block(item: dict) -> list[dict]:
    """The item's gold clauses in their gold version, in clause-ID order (two for a comparison item)."""
    return [c for c in clauses() if (c["id"], c["version"]) in gold_keys(item)]


def _arrange(item: dict, position: str, filler: list[dict]) -> list[dict]:
    at = {"first": 0, "middle": len(filler) // 2, "last": len(filler)}[position]
    return filler[:at] + _gold_block(item) + filler[at:]


def _additive_fill(cost: list[int], base: int, goal: int) -> list[int]:
    """Indexes of the clauses to keep so that base plus their costs is at most goal and as near it as a swap reaches:
    rank order first, then one swap at a time while a swap closes the gap."""
    chosen, total = set(), base
    for j, c in enumerate(cost):
        if total + c <= goal:
            chosen.add(j)
            total += c
    while total < goal:
        best = None
        for j in range(len(cost)):
            if j in chosen:
                continue
            for i in [None, *sorted(chosen)]:
                t = total + cost[j] - (0 if i is None else cost[i])
                if total < t <= goal and (best is None or t > best[0]):
                    best = (t, i, j)
        if best is None:
            break
        total, i, j = best
        if i is not None:
            chosen.discard(i)
        chosen.add(j)
    return sorted(chosen)


def filler_for(item: dict, tk: Tokens, target: int = POSITION_TOKENS) -> list[dict]:
    """Whole filler clauses for one item, at most `target` tokens with the gold block, as close to it as whole clauses reach.

    The pool is BM25's ranking for the question, without any clause ID that is gold and with one version per other clause
    ID (the first ranked). Every position uses this same set, so the prompts differ only in order. The clauses' tokens are
    added up (each counted once) and the full prompt is then counted exactly; where the two differ by a few tokens (joins),
    the sum's goal is moved by the difference and the fill is found again, keeping the best exact count at or under target.
    """
    gold_ids = {c for c, _ in gold_keys(item)}
    question = context.question_of(item)
    pool, seen = [], set()
    for c in ranked(item):
        if c["id"] not in gold_ids and c["id"] not in seen:
            pool.append(c)
            seen.add(c["id"])
    cost = [tk.count(context.clause_line(c)) + 1 for c in pool]   # +1: the newline that joins a clause
    base = tk.count_chat(messages(question, _arrange(item, "first", [])))
    exact = lambda fill: tk.count_chat(messages(question, _arrange(item, "first", fill)))
    best, best_total, goal = [], -1, target
    for _ in range(4):
        fill = [pool[j] for j in _additive_fill(cost, base, goal)]
        total = exact(fill)
        while fill and total > target:
            fill.pop()
            total = exact(fill)
        if total > best_total:
            best, best_total = fill, total
        if total == target:
            break
        goal += target - total
    return best


def position_messages(item: dict, position: str, tk: Tokens, filler: list[dict] | None = None) -> list[dict]:
    """The prompt with the gold block at one position among the item's filler (filler_for, computed once per item)."""
    fill = filler_for(item, tk) if filler is None else filler
    return messages(context.question_of(item), _arrange(item, position, fill))


# --- Whole tariff: one version's clauses as one prefix, then each item's question. -------------------------------

def whole_messages(item: dict) -> list[dict]:
    """The whole tariff of whole_version(), in clause-ID order, then the item's question (the same prefix for every item)."""
    lines = [c for c in clauses() if c["version"] == whole_version()]
    return messages(context.question_of(item), lines)


def prefix_check(tk: Tokens, items_: list[dict]) -> int:
    """The whole tariff's prefix in tokens. Asserts every item's prompt starts with the same prefix tokens, which is what
    lets the calls after the first reuse it. The prefix ends where the user turn begins."""
    prefixes = {tk.render(whole_messages(item)).split(PREFIX_MARK, 1)[0] for item in items_}
    if len(prefixes) != 1:
        raise AssertionError("the whole tariff's prefix differs between items")
    prefix = tk.encode(min(prefixes))  # the one prefix (the set holds exactly one)
    for item in items_:
        ids = tk.encode_chat(whole_messages(item))
        if ids[:len(prefix)] != prefix:
            raise AssertionError(f"{item['item_id']}: the prompt does not start with the shared prefix")
    return len(prefix)


# --- Stale versions: both versions of the gold clause ID, with the dates in the headers. --------------------------

def superseded_version(item: dict) -> str:
    """The version the gold answer does not come from. The tariff has two versions, so it is the one that is not gold,
    which is the earlier one for policy-0176 (gold tariff-2027-07)."""
    return next(v for v in sorted({c["version"] for c in clauses()}) if v != item["gold_version"])


def superseded_answer(item: dict) -> str:
    """The superseded clause's own answer: the value a reply gives when it reads the old version."""
    gold_id = item["gold_clauses"][0]
    return next(c["answer"] for c in clauses() if c["id"] == gold_id and c["version"] == superseded_version(item))


REPLY_KINDS = ("current figure", "superseded figure", "clause ID", "declined", "other")


def reply_kind(item: dict, reply: str) -> str:
    """The kind of one reply to a stale item, from a fixed set: the current version's figure, the superseded version's
    figure, a clause ID, a decline, or other. Figures are matched as score.answer_correct matches them."""
    if score.answer_correct(item["answer"], reply, item["answer_type"]):
        return "current figure"
    if score.answer_correct(superseded_answer(item), reply, item["answer_type"]):
        return "superseded figure"
    if score.declined(reply):
        return "declined"
    if score.normalise(reply) in {c["id"] for c in clauses()}:
        return "clause ID"
    return "other"


def stale_messages(item: dict) -> list[dict]:
    """The item's question with the five best clauses that are not gold, plus both versions of each gold clause ID, in
    clause-ID order: the stale and current versions arrive together, each with its date in the header."""
    gold_ids = {c for c, _ in gold_keys(item)}
    others = [c for c in ranked(item) if c["id"] not in gold_ids][:TOP_FIVE]
    both = [c for c in clauses() if c["id"] in gold_ids]
    kept = sorted(others + both, key=lambda c: (_id_key(c["id"]), c["version"]))
    return messages(context.question_of(item), kept)


# --- Trimming: whole clauses against each clause's best sentence, near-duplicates removed in both. -----------------

def _words(text: str) -> set[str]:
    return set(retrieval.bm25_tokens(text))


def best_sentence(question: str, clause: dict) -> dict:
    """The clause with only its sentence that shares the most BM25 tokens with the question (the earliest on a tie)."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", clause["text"].strip()) if s]
    asked = _words(question)
    best = max(range(len(sentences)), key=lambda i: (len(_words(sentences[i]) & asked), -i))
    return dict(clause, text=sentences[best])


def _unique(clauses_in_rank: list[dict]) -> list[dict]:
    """The clauses in rank order, a clause dropped when its text's Jaccard similarity to a kept one is at least NEAR_DUPLICATE."""
    kept, sets = [], []
    for c in clauses_in_rank:
        words = _words(c["text"])
        if any(len(words & s) / len(words | s) >= NEAR_DUPLICATE for s in sets if words | s):
            continue
        kept.append(c)
        sets.append(words)
    return kept


def whole_top(item: dict, k: int = TOP_FIVE) -> list[dict]:
    """The k best whole clauses after near-duplicates are removed."""
    return _unique(ranked(item))[:k]


def extracted_top(item: dict, k: int = TOP_FIVE) -> list[dict]:
    """The k best clauses, each reduced to its best sentence, after near-duplicate sentences are removed."""
    question = context.question_of(item)
    return _unique([best_sentence(question, c) for c in ranked(item)])[:k]


# --- The budget: what each model's window leaves for passages. ----------------------------------------------------

def fixed_tokens(item: dict, tk: Tokens) -> int:
    """The prompt with no passages: the instruction, the question and the template, in tokens."""
    return tk.count_chat(messages(context.question_of(item), []))


def passage_budget(tk: Tokens, model: str, item: dict) -> int:
    """The tokens a passage set may use for this item: the window, less the output limit and the fixed prompt."""
    return windows()[model] - OUTPUT_TOKENS - fixed_tokens(item, tk)


def prompt_room(model: str) -> int:
    """The most tokens the whole prompt (instruction, passages, question, template) may take in the recording window:
    the window less the reply's output limit. Compare the full prompt with this, never with passage_budget."""
    return windows()[model] - OUTPUT_TOKENS


def clauses_that_fit(item: dict, tk: Tokens, room: int) -> int:
    """The largest number of top-ranked clauses whose full prompt, counted on tk, is at most room tokens (prompt_room).
    Prefixes of the ranking grow the prompt monotonically, so a binary search over the count is exact."""
    question, order = context.question_of(item), ranked(item)
    lo, hi = 0, len(order)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tk.count_chat(messages(question, order[:mid])) <= room:
            lo = mid
        else:
            hi = mid - 1
    return lo


# --- Recorded replies: the 4B's calls, looked up by the prompt's token IDs (lib.replay). ---------------------------

def calls(prompts: list[list[dict]], recording: str) -> list[dict]:
    """The recorded call for each prompt, in order. A prompt the recording does not hold raises ReplayMiss."""
    tk, replay = Tokens("4b"), Replay(name=recording)
    return [replay.lookup(tk.encode_chat(p)) for p in prompts]


def answers(prompts: list[list[dict]], recording: str) -> list[str]:
    return [call["reply"] for call in calls(prompts, recording)]


def mean_tokens(prompts: list[list[dict]], tk: Tokens) -> int:
    return round(sum(tk.count_chat(p) for p in prompts) / len(prompts))
