"""The 4B quiet re-timing for chapter 3 (editorial section 10, item 1; plan 2.7). This enqueues calls and runs none.

Five 4B calls, each with a 32-token budget:
- two v0 contexts near 12,288 prompt tokens and two near 16,384: the dev history items whose v0 prompts (context.build,
  keyword filter, all 12 tools, whole conversation) are nearest each target, ties by item ID. Nothing is padded: the
  chosen lengths are printed, and the nearest two are taken for each target, so no item is used twice.
- one whole-tariff prefix: every clause of both tariff versions, under the no-tools instruction, and the first dev
  policy question in item-ID order. It is left out when it does not fit the 4B's 32,768-token context (it does not
  fit with both versions; the enqueue step would refuse it).

    python recordings/retime.py
    python recordings/queue.py run retime-4b --model 4b --limit-seconds 480
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import context, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

NAME = "retime-4b"
MODEL = "4b"
TARGETS = (12288, 16384)
PER_TARGET = 2


def v0_history_choices(tk: tokens.Tokens) -> dict[int, list[tuple[dict, int]]]:
    """For each target, the PER_TARGET dev history items whose v0 prompt is nearest it, with their prompt tokens."""
    clauses, tools = context.load_clauses(), context.load_tools()
    sized = []
    for item in context.load_items("history", split="dev"):
        ctx = context.build(item, clauses=clauses, tools=tools)
        sized.append((item, tk.count_chat(ctx.messages)))
    chosen = {}
    for target in TARGETS:
        ranked = sorted(sized, key=lambda pair: (abs(pair[1] - target), pair[0]["item_id"]))
        chosen[target] = ranked[:PER_TARGET]
    return chosen


def job(job_id: str, item: dict, setting: str, prompt: str) -> dict:
    return {"job_id": job_id, "item_id": item["item_id"], "kind": item["kind"], "split": item["split"],
            "setting": setting, "max_tokens": rq.MAX_TOKENS["short"], "prompt": prompt}


def retime_jobs(tk: tokens.Tokens) -> list[dict]:
    clauses, tools = context.load_clauses(), context.load_tools()
    jobs = []
    for target, pairs in v0_history_choices(tk).items():
        for item, _ in pairs:
            ctx = context.build(item, clauses=clauses, tools=tools)
            jobs.append(job(f"{NAME}/v0-{target}/{item['item_id']}", item, f"v0-{target}", tk.render(ctx.messages)))
    policy = context.load_items("policy", split="dev")[0]
    whole = "\n\n".join([
        context.INSTRUCTIONS_NO_TOOLS,
        "Tariff clauses:\n" + "\n".join(context.clause_line(c) for c in clauses),
    ])
    messages = [{"role": "system", "content": whole}, {"role": "user", "content": context.question_of(policy)}]
    prompt = tk.render(messages)
    if tk.count(prompt) + rq.MAX_TOKENS["short"] > rq.N_CTX[MODEL]:
        print(f"left out, does not fit the {rq.N_CTX[MODEL]:,}-token context: whole-tariff prefix of "
              f"{tk.count(prompt):,} prompt tokens (both tariff versions, {len(clauses)} clause records)")
    else:
        jobs.append(job(f"{NAME}/whole-tariff/{policy['item_id']}", policy, "whole-tariff", prompt))
    return jobs


def main() -> None:
    tk = tokens.Tokens(MODEL)
    old = rq.queue_file(NAME)
    if old.exists():
        superseded = old.parent / "superseded"
        superseded.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(superseded / old.name))
    rq.enqueue(NAME, MODEL, retime_jobs(tk))
    for row in rq.read_jobs(NAME):
        print(f"{row['job_id']}: {row['prompt_tokens']:,} prompt tokens, max_tokens {row['max_tokens']}")
    total = sum(row["prompt_tokens"] for row in rq.read_jobs(NAME))
    print(f"{NAME} total: {len(rq.read_jobs(NAME))} calls, {total:,} prompt tokens")


if __name__ == "__main__":
    main()
