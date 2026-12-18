"""The budget recording for chapter 2 (plan section 8.2): the 40 pilot items, each v0 prompt packed to 4,096 tokens with
lib.budget, for the 4B. This enqueues calls and runs none, as recordings/pilot.py does. The prompts are the pilot's
items, so the replies can be compared with pilot-v0-4b item by item; only the context changes.

Enqueueing appends to a queue file and skips a prompt already queued, so a queue built from an older packer is moved
aside first; `main` moves the old file into a `superseded` folder beside it. To record it:

    python recordings/budget.py
    python recordings/queue.py run budget-v0-4b --model 4b --limit-seconds 480
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import budget, context, pilot, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

BUDGET = 4096
RECORDING = "budget-v0"
SETTING = f"v0-budget-{BUDGET}"
MODEL = "4b"
MODEL_LABEL = {"0.6b": "0-6b", "4b": "4b"}


def budget_jobs(tk: tokens.Tokens, clauses, tools) -> tuple[list[dict], dict]:
    """The calls for the 40 pilot items packed to the budget, and the IDs of the items whose gold clause it dropped."""
    jobs, dropped_gold = [], []
    for item in pilot.pilot_items():
        packed = budget.pack(item, tk, BUDGET, clauses=clauses, tools=tools)
        if context.gold_present(item, packed) is False and context.gold_present(item, context.build(item, clauses, tools)):
            dropped_gold.append(item["item_id"])
        prompt = tk.render(packed.messages)
        jobs.append({
            "job_id": f"{RECORDING}/{item['item_id']}",
            "item_id": item["item_id"],
            "kind": item["kind"],
            "split": item["split"],
            "setting": SETTING,
            "max_tokens": rq.MAX_TOKENS["json"] if item["kind"] == "tools" else rq.MAX_TOKENS["short"],
            "prompt": prompt,
        })
    return jobs, {"dropped_gold": dropped_gold}


def main() -> None:
    clauses, tools = context.load_clauses(), context.load_tools()
    tk = tokens.Tokens(MODEL)
    name = f"{RECORDING}-{MODEL_LABEL[MODEL]}"
    old = rq.queue_file(name)
    if old.exists():
        superseded = old.parent / "superseded"
        superseded.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(superseded / old.name))
    jobs, counts = budget_jobs(tk, clauses, tools)
    rq.enqueue(name, MODEL, jobs)
    queued = rq.read_jobs(name)
    prompt_tokens = sum(j["prompt_tokens"] for j in queued)
    print(f"{name}: {len(queued)} calls, {prompt_tokens:,} prompt tokens "
          f"(mean {prompt_tokens / max(len(queued), 1):,.0f}), packed to {BUDGET:,}; "
          f"gold clauses dropped by the packing: {len(counts['dropped_gold'])} "
          f"({', '.join(counts['dropped_gold']) or 'none'})")


if __name__ == "__main__":
    main()
