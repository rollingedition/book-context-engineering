"""The pilots for chapters 1, 5 and 7 (plan section 2.7 and 5.3). This enqueues calls and runs none.

Chapter 1 (v0, the first context): 40 dev items, 25 policy, 10 tools, 5 history. Its context is v0: the keyword
filter, all 12 tools, the whole conversation.
Chapter 5 (top k): the chapter 1 set's 25 policy items, each with BM25's top five clauses (lib.retrieval.ClauseIndex,
both tariff versions) in place of the keyword filter. The plan's "15 more when needed" is not drawn: no prompt is left
out at five clauses.
Chapter 7 (history): 40 dev history items. Its context is v0, so its calls are the same prompts as chapter 1's history
items, and the queue keeps one call for each prompt.

History items come only from conversations the 8K flag marks at most 8,000 tokens (context.eligible): 42 of the 50
dev history items qualify, so the chapter 7 pilot draws 40 of those 42.

Enqueueing appends to a queue file and skips a prompt already queued, so a queue built from an older filter is moved
aside first; `main` moves the old file into a `superseded` folder beside it. Each pilot runs on both models. To
record one:

    python recordings/pilot.py
    python recordings/queue.py run pilot-topk-4b --model 4b --limit-seconds 480
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import context, retrieval, stats, tokens  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

MODEL_LABEL = {"0.6b": "0-6b", "4b": "4b"}
TOP_K = 5
# Recording name -> [(kind, count, sample label)]. The label fixes each draw; chapter 5 reuses chapter 1's policy draw.
PILOTS = {
    "pilot-v0": [("policy", 25, "build-a-context/pilot-v0/policy"), ("tools", 10, "build-a-context/pilot-v0/tools"),
                 ("history", 5, "build-a-context/pilot-v0/history")],
    "pilot-topk": [("policy", 25, "build-a-context/pilot-v0/policy")],
    "pilot-history": [("history", 40, "build-a-context/pilot-history/history")],
}
# Quiet re-timing (plan 2.7): prefill tokens a second by prompt length. Between points the rate is interpolated;
# below 1,000 the 1k rate holds, and above 8,000 the 8k rate holds (optimistic for the 12k-plus prompts of the 0.6B,
# which were not measured quietly).
PREFILL = {
    "4b": [(1000, 78.0), (2000, 64.0), (4000, 50.0), (8000, 34.0)],
    "0.6b": [(1000, 350.0), (2000, 264.0), (4000, 183.0), (8000, 102.0)],
}
# Decode tokens a second (plan row 35, the rates every sweep uses): 4B 6.6, 0.6B 19.4.
DECODE = {"4b": 6.6, "0.6b": 19.4}


def prefill_rate(model: str, n: int) -> float:
    points = PREFILL[model]
    if n <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if n <= x1:
            return y0 + (y1 - y0) * (n - x0) / (x1 - x0)
    return points[-1][1]


def call_seconds(model: str, prompt_tokens: int, output_tokens: int) -> float:
    return prompt_tokens / prefill_rate(model, prompt_tokens) + output_tokens / DECODE[model]


def dev_sample(kind: str, count: int, label: str) -> list[dict]:
    """count dev items of one kind that the pilots may use, drawn without replacement by a named generator, in
    item-ID order."""
    pool = context.eligible(context.load_items(kind, split="dev"))
    chosen = stats.rng(label).choice(len(pool), size=count, replace=False)
    return [pool[i] for i in sorted(chosen.tolist())]


def pilot_jobs(recording: str, model: str, tk: tokens.Tokens, clauses, tools, index) -> tuple[list[dict], list[str]]:
    """The calls for one pilot, and the item IDs left out because the prompt does not fit the model's context."""
    jobs, too_long = [], []
    picker = retrieval.top_k_picker(index, TOP_K) if recording == "pilot-topk" else None
    for kind, count, label in PILOTS[recording]:
        max_tokens = rq.MAX_TOKENS["json"] if kind == "tools" else rq.MAX_TOKENS["short"]
        for item in dev_sample(kind, count, label):
            ctx = context.build(item, clauses=clauses, tools=tools, pick=picker)
            prompt = tk.render(ctx.messages)
            if tk.count(prompt) + max_tokens > rq.N_CTX[model]:
                too_long.append(item["item_id"])
                continue
            jobs.append({
                "job_id": f"{recording}/{item['item_id']}",
                "item_id": item["item_id"],
                "kind": item["kind"],
                "split": item["split"],
                "setting": f"top{TOP_K}" if picker else "v0",
                "max_tokens": max_tokens,
                "prompt": prompt,
            })
    return jobs, too_long


def main() -> None:
    clauses, tools = context.load_clauses(), context.load_tools()
    index = retrieval.ClauseIndex(clauses)
    for model in ("0.6b", "4b"):
        tk = tokens.Tokens(model)
        for recording in PILOTS:
            name = f"{recording}-{MODEL_LABEL[model]}"
            old = rq.queue_file(name)
            if old.exists():
                superseded = old.parent / "superseded"
                superseded.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old), str(superseded / old.name))
            jobs, too_long = pilot_jobs(recording, model, tk, clauses, tools, index)
            rq.enqueue(name, model, jobs)
            queued = rq.read_jobs(name)
            prompt_tokens = sum(j["prompt_tokens"] for j in queued)
            seconds = sum(call_seconds(model, j["prompt_tokens"], j["max_tokens"]) for j in queued)
            print(f"{name}: {len(queued)} calls, {prompt_tokens:,} prompt tokens "
                  f"(mean {prompt_tokens / max(len(queued), 1):,.0f}), about {seconds / 3600:.2f} hours at the quiet "
                  f"rates; left out for context size: {len(too_long)} ({', '.join(too_long) or 'none'})")


if __name__ == "__main__":
    main()
