"""The chapter 5 queues: the 4B's passage arms (passages-4b) and the whole tariff (whole-tariff-4b). This enqueues calls and runs none.

passages-4b (121 calls), on the 20 dev policy items of lib.passages.items():
- top-k: BM25's top 1, 3 and 5 clauses (60 calls). The top-five calls are also the top-five arm of the whole tariff.
- position: the gold clauses as one block first, middle or last among whole filler clauses, the full prompt at 2,048 tokens
  (60 calls). "Not measured at 4,096 or longer on the 4B" is the chapter's line; no 4,096 arm is queued.
- stale versions: both versions of each gold clause ID, with the dates in the headers (1 call). The plan asked for 20;
  the dev split has one amendment-dependent item, so that is the whole set, and the example says so.

whole-tariff-4b (20 calls): one tariff version's clauses as one prefix, then each item's question. Call 1 is cold; calls 2 to
20 carry "warm": true, so recordings/queue.py skips its reset and the runtime reuses the prefix the call before left. The
whole queue must run in ONE process, in the background and without --limit-seconds: a reused prefix lives only in the
process that ran the call before it. The 4B's window is 32,768 tokens; the prompt and its output limit must fit it, and
enqueue asserts that for every job.

    python recordings/passages.py
    python recordings/queue.py run passages-4b --model 4b --limit-seconds 480
    python recordings/queue.py run whole-tariff-4b --model 4b          # one process, background, no limit

Enqueueing appends to each queue file and skips a prompt already queued; an older queue file is moved aside first, as
recordings/instructions.py does. It loads no model. Every 4B prompt except the whole tariff must fit in 4,096 tokens; the
largest is printed and asserted.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import passages, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

PASSAGES = "passages-4b"
WHOLE = "whole-tariff-4b"
PROMPT_LIMIT_4B = 4096
MAX_TOKENS = rq.MAX_TOKENS["short"]


def _job(name: str, setting: str, item: dict, prompt: str, **extra) -> dict:
    return dict({
        "job_id": f"{name}/{setting}/{item['item_id']}",
        "item_id": item["item_id"],
        "kind": item["kind"],
        "split": item["split"],
        "setting": setting,
        "max_tokens": MAX_TOKENS,
        "prompt": prompt,
    }, **extra)


def passage_jobs(tk: tokens.Tokens) -> list[dict]:
    """Every passages-4b call: top-k 1, 3, 5, the three positions at 2,048 tokens, and the stale items' both versions."""
    jobs = []
    for item in passages.items():
        for k in passages.TOP_K:
            jobs.append(_job(PASSAGES, f"top-{k}", item, tk.render(passages.top_k_messages(item, k))))
        filler = passages.filler_for(item, tk)
        for position in passages.POSITIONS:
            prompt = tk.render(passages.position_messages(item, position, tk, filler))
            jobs.append(_job(PASSAGES, f"position-{position}", item, prompt))
    for item in passages.stale_items():
        jobs.append(_job(PASSAGES, "stale-both", item, tk.render(passages.stale_messages(item))))
    return jobs


def whole_jobs(tk: tokens.Tokens) -> list[dict]:
    """Every whole-tariff call: the first cold, the rest warm (they reuse the prefix the call before left)."""
    items = passages.items()
    passages.prefix_check(tk, items)
    jobs = []
    for n, item in enumerate(items):
        extra = {} if n == 0 else {"warm": True}
        jobs.append(_job(WHOLE, "whole-tariff", item, tk.render(passages.whole_messages(item)), **extra))
    return jobs


def enqueue_queue(name: str, model: str, jobs: list[dict]) -> None:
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
    print(f"{name} total: {len(queued)} calls")


def main() -> None:
    tk = tokens.Tokens("4b")
    passage = passage_jobs(tk)
    enqueue_queue(PASSAGES, "4b", passage)
    largest = max(j["prompt_tokens"] for j in rq.read_jobs(PASSAGES))
    print(f"{PASSAGES} largest prompt: {largest:,} tokens (limit {PROMPT_LIMIT_4B:,})")
    if largest > PROMPT_LIMIT_4B:
        raise SystemExit(f"{PASSAGES}: a 4B prompt is over {PROMPT_LIMIT_4B:,} tokens")
    print(f"{WHOLE} prefix: {passages.prefix_check(tk, passages.items()):,} tokens")
    whole = whole_jobs(tk)
    enqueue_queue(WHOLE, "4b", whole)
    window = passages.windows()["4b"]
    largest_whole = max(j["prompt_tokens"] for j in rq.read_jobs(WHOLE))
    print(f"{WHOLE} largest prompt: {largest_whole:,} tokens plus {MAX_TOKENS} output (window {window:,})")
    assert largest_whole + MAX_TOKENS <= window, "the whole tariff does not fit the 4B's window"


if __name__ == "__main__":
    main()
