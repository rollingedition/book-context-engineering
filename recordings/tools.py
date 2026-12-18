"""The chapter 6 queues: tools-4b (the 4B's tool counts) and tools-0-6b (the 0.6B's arms). This enqueues calls and runs none.

tools-4b (40 calls), on the 20 dev items of lib.tools.items(), the station directory and the chapter 3 tool rule in
every prompt:
- list-6 and list-24: the 6-tool arm's per-item list (lib.tools.item_tool_list: the item's tool and five others, no
  near-miss partner) and the case's 24-tool list (the 12- and 48-tool arms are not on the 4B: the 48-tool prompt is
  past the 4,096-token ceiling, and 12 adds nothing the 6 and 24 do not show).

tools-0-6b (260 calls):
- count-6, count-12, count-24, count-48 (80 calls): the per-item lists at 6 and 12 (lib.tools.item_tool_list), the
  case's fixed lists at 24 and 48.
- near-miss-wording-1 and -2 (38 calls): each item with a near-miss partner (19 of the 20), in a two-tool list of the
  tool and its partner; wording 1 is the item's request, wording 2 the same arguments in another frame.
- retrieve-all-48 (20 calls) and retrieve-top-k (20 calls): all 48 tools against the top k by BM25 over names and
  descriptions; k is the smallest whose recall on these items reaches lib.tools.RETRIEVE_RECALL, printed.
- mask-free, mask-masked, mask-removed (60 calls): the 24-tool list free; the same prompt with a grammar that restricts
  the tool name to the item's allowed names (masked); the allowed names alone (removed).
- project-full and project-projected (40 calls): a journey search's result, full or cut to the fields the next step
  needs, then a request to book one option (book_ticket's arguments are scored).

    python recordings/tools.py
    python recordings/queue.py run tools-4b --model 4b --limit-seconds 480
    python recordings/queue.py run tools-0-6b --model 0.6b --limit-seconds 480

Enqueueing appends to each queue file and skips a prompt already queued; an older queue file is moved aside first, as
recordings/passages.py does. It loads no model. It prints each setting's calls, prompt tokens and an estimate of
the hours by plan-resize's timing (lines 7 to 10; output assumed 40 tokens a call), and asserts the 4B's ceiling.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE)]

from lib import stats, tokens, tools, world  # noqa: E402  (lib's __init__ fixes threads and seeds first)
import queue as rq  # noqa: E402  (this folder's queue.py)

T4B = "tools-4b"
T06 = "tools-0-6b"
PROMPT_LIMIT_4B = 4096
MAX_TOKENS = rq.MAX_TOKENS["json"]        # a tool call is one JSON object: 256 tokens, not the short answer's 32
OUTPUT_TOKENS = 40                        # the estimate's assumed reply length (a call with its arguments)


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


def queue_4b(tk: tokens.Tokens) -> list[dict]:
    jobs = []
    for item in tools.items():
        for n in (6, 24):
            jobs.append(_job(T4B, f"list-{n}", item, tk.render(tools.messages(item, tools.item_tool_list(item, n)))))
    return jobs


def queue_06(tk: tokens.Tokens) -> list[dict]:
    items = tools.items()
    cat = tools.catalogue()
    names = {s["station_id"]: s["name"] for s in world.network()["stations"]}
    jobs = []
    for item in items:                                   # counts
        for n in tools.LIST_SIZES:
            jobs.append(_job(T06, f"count-{n}", item, tk.render(tools.messages(item, tools.item_tool_list(item, n)))))
    for item in items:                                   # near-miss wordings, in a list of the pair
        partners = sorted(tools.near_misses(item["tool"]))
        if not partners:
            continue
        pair = [t for t in tools.tool_list(48) if t["name"] in {item["tool"], partners[0]}]
        frame = world.tool_request(stats.rng(f"{tools.CHAPTER}/wording/{item['item_id']}"), item["tool"],
                                   item["arguments"], names)
        jobs.append(_job(T06, "near-miss-wording-1", item, tk.render(tools.messages(item, pair))))
        jobs.append(_job(T06, "near-miss-wording-2", item, tk.render(tools.messages(item, pair, frame))))
    pool = tools.tool_list(48)                           # retrieval
    index = tools.bm25_index(pool)
    k = tools.chosen_k(tools.recall_table(items, pool))
    for item in items:
        picked = tools.top_k(index, pool, item["request"], k)
        jobs.append(_job(T06, "retrieve-all-48", item, tk.render(tools.messages(item, pool))))
        jobs.append(_job(T06, f"retrieve-top-{k}", item, tk.render(tools.messages(item, picked))))
    pool24 = tools.tool_names(24)                        # masks
    for item in items:
        allowed = tools.allowed_names(item, pool24)
        grammar = tools.name_grammar(allowed)
        full = tk.render(tools.messages(item, tools.tool_list(24)))
        jobs.append(_job(T06, "mask-free", item, full))
        jobs.append(_job(T06, "mask-masked", item, full, grammar=grammar, allowed=allowed))
        jobs.append(_job(T06, "mask-removed", item, tk.render(tools.messages(item, [cat[n] for n in allowed]))))
    for item in items:                                   # projected results
        scenario = tools.journey_scenario(item)
        six = tools.tool_list(6)
        for form in ("full", "projected"):
            prompt = tk.render(tools.journey_messages(scenario, six, form))
            jobs.append(_job(T06, f"project-{form}", item, prompt))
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


def hours(model: str, rows: list[dict]) -> float:
    """plan-resize's timing: 4B prefill t(n) = 0.01635 n + 3.12e-6 n^2 s, decode 5 tok/s; 0.6B prefill 170 tok/s to
    4,096 falling linearly to 102 at 8,192 (extended linearly beyond), decode 19.4 tok/s. Every call is cold."""
    seconds = 0.0
    for row in rows:
        n = row["prompt_tokens"]
        if model == "4b":
            seconds += 0.01635 * n + 3.12e-6 * n * n + OUTPUT_TOKENS / 5
        else:
            rate = 170.0 if n <= 4096 else 170.0 - 68.0 * (n - 4096) / 4096
            seconds += n / rate + OUTPUT_TOKENS / 19.4
    return seconds / 3600


def main() -> None:
    tk4 = tokens.Tokens("4b")
    enqueue_queue(T4B, "4b", queue_4b(tk4))
    jobs4 = rq.read_jobs(T4B)
    largest = max(j["prompt_tokens"] for j in jobs4)
    print(f"{T4B} largest prompt: {largest:,} tokens (limit {PROMPT_LIMIT_4B:,}); {hours('4b', jobs4):.2f} h estimated")
    if largest > PROMPT_LIMIT_4B:
        raise SystemExit(f"{T4B}: a 4B prompt is over {PROMPT_LIMIT_4B:,} tokens")
    tk06 = tokens.Tokens("0.6b")
    enqueue_queue(T06, "0.6b", queue_06(tk06))
    jobs06 = rq.read_jobs(T06)
    largest06 = max(j["prompt_tokens"] for j in jobs06)
    print(f"{T06} largest prompt: {largest06:,} tokens (window {rq.N_CTX['0.6b']:,}); {hours('0.6b', jobs06):.2f} h estimated")


if __name__ == "__main__":
    main()
