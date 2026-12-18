"""The chapter 3 queues: the instruction variants on the 4B and on the 0.6B, on the same 20 dev policy items. This enqueues
calls and runs none.

instructions-4b (60 calls): the chapter 3 instruction (prose, decline line last), the same without the decline line, and
the same rules as JSON. Its main claims: false answers on the 10 unanswerable items with and without the decline line,
false declines over the 10 answerable items, and accuracy over 20, each paired with its interval.

instructions-0-6b (120 calls): prose, XML and JSON; the decline line first (the prose is the "last" arm, so it is shared);
short and long forms. The 0.6B is under the 0.3 floor, so these calls give form errors and no accuracy claim.

    python recordings/instructions.py
    python recordings/queue.py run instructions-4b --model 4b --limit-seconds 480
    python recordings/queue.py run instructions-0-6b --model 0.6b --limit-seconds 480

Enqueueing appends to each queue file and skips a prompt already queued; an older queue file is moved aside first, as
recordings/floor.py does. Every 4B prompt must fit in 4,096 tokens (editorial section 10); the largest is printed.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import instructions, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

QUEUES = (("instructions-4b", "4b", instructions.ARMS_4B),
          ("instructions-0-6b", "0.6b", instructions.ARMS_06B))
PROMPT_LIMIT_4B = 4096


def jobs_for(name: str, model: str, arms: dict[str, str], items: list[dict]) -> list[dict]:
    """One job per item and arm: the rendered prompt, the item's kind and split, and the arm's name as its setting."""
    tk = tokens.Tokens(model)
    jobs = []
    for setting, text in arms.items():
        for item in items:
            jobs.append({
                "job_id": f"{name}/{setting}/{item['item_id']}",
                "item_id": item["item_id"],
                "kind": item["kind"],
                "split": item["split"],
                "setting": setting,
                "max_tokens": rq.MAX_TOKENS["short"],
                "prompt": tk.render(instructions.messages(item, text)),
            })
    return jobs


def enqueue_queue(name: str, model: str, arms: dict[str, str], items: list[dict]) -> None:
    old = rq.queue_file(name)
    if old.exists():
        superseded = old.parent / "superseded"
        superseded.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(superseded / old.name))
    rq.enqueue(name, model, jobs_for(name, model, arms, items))
    queued = rq.read_jobs(name)
    for setting in arms:
        rows = [j for j in queued if j["setting"] == setting]
        total = sum(j["prompt_tokens"] for j in rows)
        print(f"{name} {setting}: {len(rows)} calls, {total:,} prompt tokens (mean {total / max(len(rows), 1):,.0f})")
    print(f"{name} total: {len(queued)} calls")
    if model == "4b":
        largest = max(j["prompt_tokens"] for j in queued)
        print(f"{name} largest prompt: {largest:,} tokens (limit {PROMPT_LIMIT_4B:,})")
        if largest > PROMPT_LIMIT_4B:
            raise SystemExit(f"{name}: a 4B prompt is over {PROMPT_LIMIT_4B:,} tokens")


def main() -> None:
    items = instructions.items()
    for name, model, arms in QUEUES:
        enqueue_queue(name, model, arms, items)


if __name__ == "__main__":
    main()
