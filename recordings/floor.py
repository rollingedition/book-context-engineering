"""The 0.6B floor probe for chapter 3 (editorial section 10, item 2). This enqueues calls and runs none.

25 dev policy items (the pilot's own draw, lib.pilot's label), the chapter 3 baseline instruction (the short
no-tools text, context.INSTRUCTIONS_NO_TOOLS), each with BM25's top five clauses over both tariff versions, and no tools.
Each item is asked twice: with no shots (setting "shots-0") and with three train shots drawn once by a named
generator and rendered as prior user/assistant turns (setting "shots-3", lib.shots). 50 calls.

    python recordings/floor.py
    python recordings/queue.py run floor-0-6b --model 0.6b --limit-seconds 480

Enqueueing appends to the queue file and skips a prompt already queued; an older queue file is moved aside first, as
recordings/pilot.py does.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import context, retrieval, shots, stats, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

NAME = "floor-0-6b"
MODEL = "0.6b"
TOP_K = 5
ITEMS_LABEL = "build-a-context/pilot-v0/policy"          # the pilot's policy draw: the same 25 items
SHOTS_LABEL = "build-write-instructions/floor/shots-3"   # one draw of three train shots, for the whole arm
SHOT_COUNTS = (0, 3)


def pilot_policy_items() -> list[dict]:
    """The pilot's 25 dev policy items, drawn exactly as recordings/pilot.py draws them."""
    pool = context.eligible(context.load_items("policy", split="dev"))
    picks = stats.rng(ITEMS_LABEL).choice(len(pool), size=25, replace=False)
    return [pool[i] for i in sorted(picks.tolist())]


def floor_messages(item: dict, index: retrieval.ClauseIndex, demonstrations: list[dict]) -> list[dict]:
    """System (instructions, then the top five clauses; no tools), the shots as prior turns, then the question."""
    question = context.question_of(item)
    kept = index.top_k(question, TOP_K)
    system = "\n\n".join([
        context.INSTRUCTIONS_NO_TOOLS,
        "Tariff clauses:\n" + "\n".join(context.clause_line(c) for c in kept),
    ])
    return [{"role": "system", "content": system}] + shots.turns(demonstrations) + [
        {"role": "user", "content": question}]


def floor_jobs(tk: tokens.Tokens, index: retrieval.ClauseIndex) -> list[dict]:
    items = pilot_policy_items()
    jobs = []
    for count in SHOT_COUNTS:
        demonstrations = shots.draw(count, SHOTS_LABEL)
        setting = f"shots-{count}"
        for item in items:
            prompt = tk.render(floor_messages(item, index, demonstrations))
            jobs.append({
                "job_id": f"{NAME}/{setting}/{item['item_id']}",
                "item_id": item["item_id"],
                "kind": item["kind"],
                "split": item["split"],
                "setting": setting,
                "max_tokens": rq.MAX_TOKENS["short"],
                "prompt": prompt,
            })
    return jobs


def main() -> None:
    index = retrieval.ClauseIndex(context.load_clauses())
    tk = tokens.Tokens(MODEL)
    old = rq.queue_file(NAME)
    if old.exists():
        superseded = old.parent / "superseded"
        superseded.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(superseded / old.name))
    rq.enqueue(NAME, MODEL, floor_jobs(tk, index))
    queued = rq.read_jobs(NAME)
    for count in SHOT_COUNTS:
        rows = [j for j in queued if j["setting"] == f"shots-{count}"]
        total = sum(j["prompt_tokens"] for j in rows)
        print(f"{NAME} shots-{count}: {len(rows)} calls, {total:,} prompt tokens "
              f"(mean {total / max(len(rows), 1):,.0f})")
    total = sum(j["prompt_tokens"] for j in queued)
    print(f"{NAME} total: {len(queued)} calls, {total:,} prompt tokens")


if __name__ == "__main__":
    main()
