"""The chapter 8 queues: the 0.6B's format arms and reason-then-answer (formats-0-6b), and the 4B's three format arms
(formats-4b). This enqueues calls and runs none. retry_jobs builds the third queue, formats-retry-0-6b, from the 0.6B's
recorded invalid JSON replies; main() does not enqueue it, because it needs those replies first.

formats-0-6b (120 calls), on the 20 items of lib.formats.items():
- free text, JSON with the schema in the prompt, JSON constrained by the grammar, XML-style tags (80 calls);
- reason then answer: reasoning-first against answer-first, both as JSON (40 calls).
formats-4b (60 calls): free text, JSON with the schema in the prompt, and JSON constrained by the grammar. No XML arm on
the 4B (chapter 10 has it).

    python recordings/formats.py
    python recordings/queue.py run formats-0-6b --model 0.6b --limit-seconds 480
    python recordings/queue.py run formats-4b --model 4b --limit-seconds 480

Enqueueing appends to each queue file and skips a prompt already queued; an older queue file is moved aside first, as
recordings/passages.py does. It loads no model. Every prompt must fit its model's context with its output limit, and
enqueue asserts that.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import formats, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

SMALL = "formats-0-6b"
FOUR = "formats-4b"
RETRY = "formats-retry-0-6b"
SMALL_SETTINGS = ("free", "json", "grammar", "xml")
REASON_SETTINGS = ("reason-first", "answer-first")
FOUR_SETTINGS = ("free", "json", "grammar")
PROMPT_LIMIT_4B = 4096   # the 4B's ceiling for every prompt except the whole tariff (plan 5)


def _job(name: str, setting: str, item: dict, prompt: str, grammar: str | None = None, **extra) -> dict:
    job = {
        "job_id": f"{name}/{setting}/{item['item_id']}",
        "item_id": item["item_id"],
        "kind": item["kind"],
        "split": item["split"],
        "setting": setting,
        "max_tokens": formats.MAX_TOKENS[setting.removeprefix("retry-")],
        "prompt": prompt,
    }
    if grammar is not None:
        job["grammar"] = grammar
    job.update(extra)
    return job


def setting_jobs(name: str, tk: tokens.Tokens, items: list[dict], settings: tuple[str, ...]) -> list[dict]:
    """One call per item per setting, each with its setting's messages and, for the grammar arm, its grammar."""
    return [_job(name, setting, item, tk.render(formats.messages(item, setting)), formats.grammar(setting))
            for setting in settings for item in items]


def retry_jobs(tk: tokens.Tokens, items: list[dict], bad_replies: dict[str, str], setting: str = "json") -> list[dict]:
    """The retry calls: for each item whose recorded reply under `setting` was invalid, the first call's messages, that
    reply, and the reason. Items whose reply was valid get no call. Not enqueued by main(): it needs the replies first."""
    jobs = []
    for item in items:
        bad = bad_replies.get(item["item_id"])
        if bad is None or formats.parse(setting, bad) is not None:
            continue
        jobs.append(_job(RETRY, f"retry-{setting}", item, tk.render(formats.retry_messages(item, setting, bad)),
                         max_tokens=formats.MAX_TOKENS[setting]))
    return jobs


def enqueue_queue(name: str, model: str, jobs: list[dict], limit_tokens: int) -> None:
    old = rq.queue_file(name)
    if old.exists():
        superseded = old.parent / "superseded"
        superseded.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(superseded / old.name))
    rq.enqueue(name, model, jobs)
    queued = rq.read_jobs(name)
    for setting in sorted({j["setting"] for j in queued}):
        rows = [j for j in queued if j["setting"] == setting]
        total = sum(j["prompt_tokens"] for j in rows)
        print(f"{name} {setting}: {len(rows)} calls, {total:,} prompt tokens (largest {max(j['prompt_tokens'] for j in rows):,})")
    largest = max(j["prompt_tokens"] for j in queued)
    print(f"{name} total: {len(queued)} calls; largest prompt {largest:,} tokens (limit {limit_tokens:,})")
    if largest > limit_tokens:
        raise SystemExit(f"{name}: a prompt is over {limit_tokens:,} tokens")


def main() -> None:
    items = formats.items()
    small_tk = tokens.Tokens("0.6b")
    small = setting_jobs(SMALL, small_tk, items, SMALL_SETTINGS) + setting_jobs(SMALL, small_tk, items, REASON_SETTINGS)
    enqueue_queue(SMALL, "0.6b", small, limit_tokens=rq.N_CTX["0.6b"] - max(rq.MAX_TOKENS.values()))
    four_tk = tokens.Tokens("4b")
    four = setting_jobs(FOUR, four_tk, items, FOUR_SETTINGS)
    enqueue_queue(FOUR, "4b", four, limit_tokens=PROMPT_LIMIT_4B)
    print(f"{RETRY}: built by retry_jobs after {SMALL} is recorded; not enqueued.")


if __name__ == "__main__":
    main()
