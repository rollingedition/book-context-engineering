"""The chapter 4 shots queues: the 0.6B at 1 and 8 shots on the floor probe's 25 dev policy items (`shots-0-6b`), and the
4B at 0 and 3 shots on 20 of those 25 (`shots-4b`). This enqueues calls and runs none; the 0.6B's 0 and 3 shots are the
recorded `floor-0-6b` (recordings/floor.py), so they are not queued again.

    python recordings/shots.py
    python recordings/queue.py run shots-0-6b --model 0.6b --limit-seconds 480
    python recordings/queue.py run shots-4b --model 4b --limit-seconds 1800

Prompts are built by lib.shotsweep, the same functions the examples read the recordings with. Enqueueing appends to
the queue file and skips a prompt already queued; an older queue file is moved aside first, as recordings/floor.py does.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import shotsweep, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

# (queue name, model label, shot counts queued, items: "all" 25 or "4b" the 20 the 4B runs). The 0.6B's 0 and 3 shots
# are the recorded floor-0-6b, so its queue holds 1 and 8 only.
QUEUES = (
    ("shots-0-6b", "0.6b", (1, 8), "all"),
    ("shots-4b", "4b", shotsweep.ARMS_4B, "4b"),
)


def jobs_for(name: str, arms: tuple[int, ...], items: list[dict], tk: tokens.Tokens, index) -> list[dict]:
    out = []
    for count in arms:
        shot_items = shotsweep.demonstrations(count)
        setting = f"shots-{count}"
        for item in items:
            prompt = tk.render(shotsweep.messages(item, index, shot_items))
            out.append({
                "job_id": f"{name}/{setting}/{item['item_id']}",
                "item_id": item["item_id"],
                "kind": item["kind"],
                "split": item["split"],
                "setting": setting,
                "max_tokens": rq.MAX_TOKENS["short"],
                "prompt": prompt,
            })
    return out


def main() -> None:
    index = shotsweep.build_index()
    items25 = shotsweep.policy_items_25()
    items4 = shotsweep.items_4b(items25)
    for name, model, arms, which in QUEUES:
        items = items25 if which == "all" else items4
        tk = tokens.Tokens(model)
        old = rq.queue_file(name)
        if old.exists():
            superseded = old.parent / "superseded"
            superseded.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(superseded / old.name))
        rq.enqueue(name, model, jobs_for(name, arms, items, tk, index))
        queued = rq.read_jobs(name)
        for count in arms:
            rows = [j for j in queued if j["setting"] == f"shots-{count}"]
            total = sum(j["prompt_tokens"] for j in rows)
            print(f"{name} shots-{count}: {len(rows)} calls, {total:,} prompt tokens (largest "
                  f"{max(j['prompt_tokens'] for j in rows):,})")
        total = sum(j["prompt_tokens"] for j in queued)
        print(f"{name} total: {len(queued)} calls, {total:,} prompt tokens")


if __name__ == "__main__":
    main()
