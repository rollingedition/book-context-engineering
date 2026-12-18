"""The chapter 7 queues: the probe, the length arm, the summary writes, the three policies and the memory arm. This enqueues
calls and runs none. It loads no model; it writes only the queue files under scratch.

history-probe-4b (10 calls): 5 early conversations at 2,048 and at 4,096 tokens, the changed fact early. Enqueued first; the
managing editor runs it and reads it before the rest is run (plan-resize decision 4).
history-length-4b (40 calls): the 20 early conversations at 2,048 and at 4,096 tokens. The probe's 10 calls (the first five
conversations at each length) are among these, and cost about 0.25 h again if both are run; they are not dropped here.
history-summaries-4b (20 calls): one running summary per late conversation, written at its checkpoint (160 output tokens).
history-policies-4b (60 calls): the 20 late conversations under three policies: full history at 4,096 tokens, the running
summary (read from the recorded summaries above), and the trip state built in code. Enqueued only once
history-summaries-4b is in the book: its prompts need the summaries' text.
memory-4b (20 calls): the 20 dev travellers' memory store, read by key.

Every prompt is asserted at or under 4,096 tokens, and the largest is printed. The hours are estimated with the formulas of
plan-resize lines 7 to 10 (4B cold prefill t(n) = 0.01635 n + 3.12e-6 n^2 seconds; decode 5 tokens a second).

    python recordings/history.py
    python recordings/queue.py run history-probe-4b --model 4b --limit-seconds 480
    python recordings/queue.py run history-length-4b --model 4b --limit-seconds 480   # after the probe is read
    python recordings/queue.py run history-summaries-4b --model 4b --limit-seconds 480
    python recordings/queue.py run history-policies-4b --model 4b --limit-seconds 480  # after the summaries are in the book
    python recordings/queue.py run memory-4b --model 4b --limit-seconds 480

Enqueueing moves an older queue file aside first, as recordings/passages.py does.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import history as H  # noqa: E402  (lib's __init__ fixes threads and seeds first)
from lib.replay import RECORDED  # noqa: E402
import queue as rq  # noqa: E402  (this folder's queue.py)

PROBE = "history-probe-4b"
LENGTH = "history-length-4b"
SUMMARIES = "history-summaries-4b"
POLICIES = "history-policies-4b"
MEMORY = "memory-4b"


def _job(name: str, setting: str, item: dict, prompt: str, max_tokens: int) -> dict:
    return {"job_id": f"{name}/{setting}/{item['item_id']}", "item_id": item["item_id"], "kind": item["kind"],
            "split": item["split"], "setting": setting, "max_tokens": max_tokens, "prompt": prompt}


def _render(messages: list[dict]) -> str:
    return H.tokens().render(messages)


def probe_jobs() -> list[dict]:
    return [_job(PROBE, f"full-{n}", item, _render(H.full_messages(item)), rq.MAX_TOKENS["short"])
            for n in H.LENGTHS for item in H.probe_items(n)]


def length_jobs() -> list[dict]:
    return [_job(LENGTH, f"full-{n}", item, _render(H.full_messages(item)), rq.MAX_TOKENS["short"])
            for n in H.LENGTHS for item in H.early_items(n)]


def summary_jobs() -> list[dict]:
    return [_job(SUMMARIES, "summary-write", item, _render(H.summary_messages(item)), H.SUMMARY_OUT)
            for item in H.late_items()]


def policy_jobs() -> list[dict]:
    """The full, summary and state prompts of each late conversation. The summary prompts read the recorded summaries."""
    items = H.late_items()
    summaries = H.answers([H.summary_messages(item) for item in items], SUMMARIES)
    jobs = []
    for item, summary in zip(items, summaries):
        jobs.append(_job(POLICIES, "full-4096", item, _render(H.full_messages(item)), rq.MAX_TOKENS["short"]))
        jobs.append(_job(POLICIES, "summary", item, _render(H.running_summary_messages(item, summary)),
                         rq.MAX_TOKENS["short"]))
        jobs.append(_job(POLICIES, "state", item, _render(H.trip_state_messages(item)), rq.MAX_TOKENS["short"]))
    return jobs


def memory_jobs() -> list[dict]:
    return [_job(MEMORY, "read-by-key", item, _render(H.memory_messages(item)), rq.MAX_TOKENS["short"])
            for item in H.memory_items()]


def hours(prompt_tokens: list[int], output: int) -> float:
    """Estimated hours for cold calls: prefill t(n) plus output at 5 tokens a second (plan-resize lines 7 to 10)."""
    seconds = sum(0.01635 * n + 3.12e-6 * n * n + output / 5 for n in prompt_tokens)
    return seconds / 3600


def enqueue_queue(name: str, jobs: list[dict]) -> None:
    """Replace the queue file with these jobs, after checking every prompt against the ceiling. Prints the sizes."""
    old = rq.queue_file(name)
    if old.exists():
        superseded = old.parent / "superseded"
        superseded.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(superseded / old.name))
    rq.enqueue(name, "4b", jobs)
    queued = rq.read_jobs(name)
    sizes = [j["prompt_tokens"] for j in queued]
    assert max(sizes) <= H.FULL, f"{name}: a prompt has {max(sizes)} tokens, over {H.FULL}"
    for setting in sorted({j["setting"] for j in queued}):
        rows = [j for j in queued if j["setting"] == setting]
        print(f"{name} {setting}: {len(rows)} calls, {sum(j['prompt_tokens'] for j in rows):,} prompt tokens, "
              f"largest {max(j['prompt_tokens'] for j in rows):,}")
    output = max(j["max_tokens"] for j in queued)
    print(f"{name} total: {len(queued)} calls, {sum(sizes):,} prompt tokens (largest {max(sizes):,}), "
          f"about {hours(sizes, output):.2f} h at the plan-resize formulas")


def main() -> None:
    enqueue_queue(PROBE, probe_jobs())   # the probe first: the managing editor runs it and reads it before the rest
    enqueue_queue(LENGTH, length_jobs())
    enqueue_queue(SUMMARIES, summary_jobs())
    enqueue_queue(MEMORY, memory_jobs())
    if (RECORDED / SUMMARIES / "calls").is_dir():
        enqueue_queue(POLICIES, policy_jobs())
    else:
        print(f"{POLICIES}: not enqueued. Its summary prompts need the replies of {SUMMARIES}, which is not in the book yet.")


if __name__ == "__main__":
    main()
