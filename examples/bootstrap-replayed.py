"""Chapter 10's bootstrap, replayed: BootstrapFewShot on the 0.6B over the train items, from its recording
(bootstrap-0-6b). It prints the demonstrations the bootstrap kept, which is a trace, not a claim: the 0.6B is below the
floor, so no accuracy is printed or claimed here. No model runs."""
from lib import optimise, dspylm  # lib first: threads and seeds are fixed before any library loads

rep = optimise.open_recording("bootstrap-0-6b")
lm = dspylm.replay_lm("0.6b", rep)
train = optimise.to_examples(optimise.train_items())
print(f"bootstrap train items: {len(train)} answerable policy items of the train split, in item-ID order")
program = optimise.run_bootstrap(lm, train)
assert lm.engine.misses == 0, "bootstrap-0-6b is missing calls for this run"

ids = {(ex.context, ex.question): ex.item_id for ex in train}
demos = program.answer.demos
kept = [ids.get((d.context, d.question), "unmatched") for d in demos]
print(f"demonstrations kept: {len(demos)} (at most 2; the 0.6B is below the floor, so this is a trace, not a claim)")
print("item IDs of the kept demonstrations:", ", ".join(kept) if kept else "none")
print(f"calls answered from the recording: {lm.engine.answered}")
print(f"prompt tokens: {lm.engine.prompt_tokens:,}")
