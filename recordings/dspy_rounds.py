"""Chapter 10's DSPy runs, one round at a time: collect the calls a run still needs, and queue them.

    python recordings/dspy_rounds.py RUN              # one round: enqueue the missing calls, print "missing N"
    python recordings/dspy_rounds.py RUN --until-done # rounds until a round is missing nothing; then write NAME.stop

It runs the program in collect mode with the examples venv (it imports dspy and lib) and never loads a model: a call
that is not recorded is appended to ~/scratch/queue/NAME.jsonl, and the queue (recordings/queue.py serve NAME) answers
it. An adaptive run (bootstrap, GEPA) asks one question at a time, so each round adds one call. A non-adaptive run
collects every miss in one pass. Held-out runs (heldout-4b, heldout-0-6b) are in the table, but they are not run here: building their prompts is the
held-out read, and the managing editor decides when it is made. Their item draws are fixed (lib.optimise).
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent
# The script's own folder leaves sys.path first: it holds queue.py, which shadows the standard library's queue module.
sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != HERE]
sys.path[:0] = [str(BOOK / "examples")]

from lib import replay, tokens, pilot  # noqa: E402  (lib first: threads and seeds are fixed before dspy loads)
from lib import context, dspylm, heldout, optimise  # noqa: E402

# recordings/queue.py is loaded by path: its file name is the standard library's, which dspy imports.
_spec = importlib.util.spec_from_file_location("recqueue", HERE / "queue.py")
rq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rq)

MODELS = {"bootstrap-0-6b": "0.6b", "gepa-4b": "4b", "adapter-swap-4b": "4b", "dev-4b": "4b", "final-dev-4b": "4b",
          "heldout-4b": "4b", "heldout-0-6b": "0.6b"}
ADAPTIVE = ("bootstrap-0-6b", "gepa-4b")
RESULTS = Path(os.path.expanduser("~/scratch/ch10-examples"))  # the optimised program of a finished GEPA run


def tk_for(model: str) -> tokens.Tokens:
    return tokens.Tokens(model)


def context_v0(item: dict) -> list[dict]:
    """v0's messages for one item (lib.context.build), as the pilot's recordings were made."""
    return context.build(item).messages


def collect(name: str) -> list[dict]:
    """Run NAME in collect mode; return the jobs it found missing (in this order)."""
    model = MODELS[name]
    rep = replay.Replay(folder=rq.recording_folder(name))
    found: list[dict] = []
    lm = dspylm.replay_lm(model, rep, collect=found, adaptive=name in ADAPTIVE)
    eng = lm.engine
    try:
        if name == "bootstrap-0-6b":
            eng.tag = {"run": name, "split": "train", "setting": "bootstrap"}
            optimise.run_bootstrap(lm, optimise.to_examples(optimise.train_items()))
        elif name == "gepa-4b":
            eng.tag = {"run": name, "split": "train", "setting": "gepa"}
            train = optimise.to_examples(optimise.train_items())
            dev = optimise.to_examples(optimise.dev_items())
            program = optimise.run_gepa(lm, lm, train, dev)
            if not found:  # no miss: the run finished, so its program is kept for the dev run
                RESULTS.mkdir(parents=True, exist_ok=True)
                (RESULTS / "gepa-4b.json").write_text(json.dumps({"instructions": program.answer.signature.instructions},
                                                                 indent=1), encoding="utf-8")
        elif name == "adapter-swap-4b":
            dev = optimise.to_examples(optimise.dev_items())
            optimise.run_adapter_swap(lm, dev, {"run": name, "split": "dev"})
        elif name == "dev-4b":
            dev = optimise.to_examples(optimise.dev_items())
            optimise.run_dev(lm, dev, optimise.Policy(), {"run": name, "split": "dev", "setting": "hand-tuned"})
            path = RESULTS / "gepa-4b.json"
            if path.exists():  # GEPA has finished: its optimised program is run on the same dev items
                text = json.loads(path.read_text(encoding="utf-8"))["instructions"]
                optimise.run_dev(lm, dev, optimise.Policy(text), {"run": name, "split": "dev", "setting": "optimised"})
        elif name == "heldout-4b":  # the held-out read: run only when the managing editor says so
            held = optimise.heldout_items(20)
            tag = {"run": name, "split": "held-out", "kind": "policy"}
            for item in held:
                dspylm.collect_chat(rep, found, tk_for(model), optimise.spec_messages(item, tool_request=False),
                                    dict(tag, item_id=item["item_id"], setting="final-spec"))
            held_ex = optimise.to_examples(held)
            optimise.run_dev(lm, held_ex, optimise.Policy(), dict(tag, setting="hand-tuned"))
            # No optimised arm: GEPA kept the hand-tuned instruction (gepa-replayed), so it would repeat this one.
        elif name == "heldout-0-6b":  # the 0.6B: tokens and form only, no accuracy claim (below the floor)
            tk = tokens.Tokens(model)
            for item in optimise.heldout_pool():
                dspylm.collect_chat(rep, found, tk, optimise.spec_messages(item, tool_request=False),
                                    {"run": name, "item_id": item["item_id"], "kind": "policy", "split": "held-out",
                                     "setting": "final-spec"})
                dspylm.collect_chat(rep, found, tk, context_v0(item),
                                    {"run": name, "item_id": item["item_id"], "kind": "policy", "split": "held-out",
                                     "setting": "v0"})
        elif name == "final-dev-4b":
            tk = tokens.Tokens(model)
            skipped = 0
            for item in pilot.pilot_items():  # the 40 pilot items; history items are not in the spec's builder
                if item["kind"] == "history":
                    skipped += 1
                    continue
                msgs = optimise.spec_messages(item, tool_request=item["kind"] == "tools")
                dspylm.collect_chat(rep, found, tk, msgs, {"run": name, "item_id": item["item_id"], "kind": item["kind"],
                                                           "split": "dev", "setting": "final-spec"})
            print(f"{name}: {skipped} history items not in the spec's builder, not collected")
            for item in optimise.dev_items():  # the 20 dev policy items hand-tuned ran on (dev-4b): a paired dev comparison
                dspylm.collect_chat(rep, found, tk, optimise.spec_messages(item, tool_request=False),
                                    {"run": name, "item_id": item["item_id"], "kind": "policy", "split": "dev",
                                     "setting": "final-spec"})
    except (dspylm.Halt, replay.ReplayMiss):
        pass  # an adaptive run's round ends at its first missing call
    return found


HELDOUT_CLAIMS = {
    "heldout-4b": ("final-spec-against-v0", "final spec and hand-tuned program on held-out, 4B, paired", "4B",
                   lambda: optimise.heldout_items(20)),
    "heldout-0-6b": ("token-bill-final-against-v0", "final spec and v0 on held-out, 0.6B, tokens and form", "0.6B",
                     optimise.heldout_pool),
}


def log_heldout(name: str) -> None:
    """Log the held-out read once, when its recording is complete (lib.heldout refuses a second read)."""
    from datetime import date
    example, claim, model, draw = HELDOUT_CLAIMS[name]
    ids = [item["item_id"] for item in draw()]
    heldout.log_read("10", example, claim, model, ids, f"recorded in {name}; results printed by {example}",
                     date=date.today().isoformat())
    print(f"{name}: held-out read logged in notes/heldout-log.md")


def round_once(name: str) -> int:
    missing = collect(name)
    if missing:
        result = rq.enqueue(name, MODELS[name], missing)
        print(f"{name}: queued {result['added']} new of {len(missing)} missing; queue holds {result['queued']}")
    print(f"missing {len(missing)}")
    return len(missing)


def wait_for_queue(name: str) -> None:
    calls = rq.recording_folder(name) / "calls"
    while rq.pending(rq.read_jobs(name), calls):
        time.sleep(30)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", choices=sorted(MODELS))
    parser.add_argument("--until-done", action="store_true")
    args = parser.parse_args(argv)
    if not args.until_done:
        round_once(args.run)
        return
    while True:
        if round_once(args.run) == 0:
            if args.run in HELDOUT_CLAIMS:  # the held-out read is made here, once, and logged; the examples only replay it
                log_heldout(args.run)
            rq.stop_file(args.run).write_text("", encoding="utf-8")
            print(f"{args.run}: no call missing; wrote the stop file")
            return
        wait_for_queue(args.run)


if __name__ == "__main__":
    main()
