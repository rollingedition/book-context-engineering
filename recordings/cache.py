"""The chapter 9 queue: the 0.6B's cache-off and cache-on arms, on the same 20 dev policy items (cache-0-6b). This enqueues
calls and runs none. It loads no model; the tokenizer and chat template load in about a second.

cache-0-6b (40 calls), each prompt in the stable-first layout (lib.cache.stable_first), on the 20 items of lib.formats.items():
- arm "off": 20 cold calls, each reset first, so no prefix from the call before is reused;
- arm "on": the same 20 prompts in the same order with "warm": true, after the arm "off" calls. Each warm call reuses the
  cache the call before it left, so the first one reuses the last cold call's prefix. The queue must run in one process
  with no --limit-seconds, or the warm calls lose the prefix they were recorded with.

    python recordings/cache.py
    python recordings/queue.py run cache-0-6b --model 0.6b

Enqueueing appends to the queue file and skips a key already queued; an older queue file is moved aside first, as
recordings/formats.py does. Every prompt must fit the 0.6B's 16,384-token context with its output limit, and enqueue asserts
that. The hour estimate uses plan-resize's 0.6B rates (lib.cache.seconds_of_prefill) and each warm call's reuse as the
longest common prefix with the call before in queue order: an estimate, not a measurement.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import cache, formats, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

NAME = "cache-0-6b"
MODEL = "0.6b"
OUTPUT = rq.MAX_TOKENS["short"]          # the short-answer limit the chapter 6 and 8 queues use (32 tokens)
DECODE_RATE = 19.4                       # tokens a second, the 0.6B's decode rate in plan-resize


def jobs(tk: tokens.Tokens, items: list[dict]) -> list[dict]:
    """Forty jobs: the cold arm for each item, then the warm arm for each item, in the same item order."""
    out = []
    for arm in cache.ARMS:
        for item in items:
            prompt = tk.render(cache.stable_first(cache.policy_parts(item)))
            out.append({
                "job_id": f"{NAME}/{arm}/{item['item_id']}",
                "item_id": item["item_id"],
                "kind": item["kind"],
                "split": item["split"],
                "setting": f"cache-{arm}",
                "max_tokens": OUTPUT,
                "prompt": prompt,
                "arm": arm,
                "warm": arm == "on",
            })
    return out


def estimate_hours(ids: list[list[int]], warm: list[bool]) -> float:
    """Plan-resize's 0.6B timing: each call prefills the tokens it does not reuse, then decodes its output. A warm call
    reuses the longest common prefix with the call before it in queue order; a cold call reuses nothing."""
    seconds = 0.0
    for i, (row, is_warm) in enumerate(zip(ids, warm)):
        reused = cache.lcp(ids[i - 1], row) if (is_warm and i > 0) else 0
        seconds += cache.seconds_of_prefill(len(row) - reused, len(row)) + OUTPUT / DECODE_RATE
    return seconds / 3600


def main() -> None:
    items = formats.items()
    tk = tokens.Tokens(MODEL)
    new = jobs(tk, items)
    old = rq.queue_file(NAME)
    if old.exists():
        superseded = old.parent / "superseded"
        superseded.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(superseded / old.name))
    print(rq.enqueue(NAME, MODEL, new))
    queued = rq.read_jobs(NAME)
    for arm in cache.ARMS:
        rows = [j for j in queued if j["arm"] == arm]
        total = sum(j["prompt_tokens"] for j in rows)
        print(f"{NAME} arm {arm}: {len(rows)} calls, {total:,} prompt tokens (largest {max(j['prompt_tokens'] for j in rows):,})")
    largest = max(j["prompt_tokens"] for j in queued)
    total = sum(j["prompt_tokens"] for j in queued)
    print(f"{NAME} total: {len(queued)} calls, {total:,} prompt tokens; largest prompt {largest:,} tokens "
          f"(recording window {rq.N_CTX[MODEL]:,})")
    ids = [tk.encode(j["prompt"]) for j in queued]
    print(f"{NAME} estimated run time: {estimate_hours(ids, [j['warm'] for j in queued]):.2f} hours "
          "(plan-resize's 0.6B rates; an estimate)")
    if len({j["key"] for j in queued}) != len(queued):
        raise SystemExit(f"{NAME}: two jobs share a key")


if __name__ == "__main__":
    main()
