"""Chapter 10's optimiser, replayed: GEPA on the 4B with 40 metric calls, seed 0, one thread, from its recording
(gepa-4b). It prints what GEPA changed in the instruction as a short diff, its dev score per candidate as GEPA logs it
(the 20 dev policy items), the metric calls used and the prompt tokens spent. The claim is a small-budget result: 40 metric
calls is one run of a small search, not a tuned optimum. No model runs."""
from lib import optimise  # lib first: threads and seeds are fixed before any library loads
import difflib

program, engine = optimise.replay_gepa("gepa-4b")
before = optimise.INSTRUCTION
after = program.answer.signature.instructions
print("instruction, what GEPA changed (sentences, '-' removed, '+' added; unchanged lines left out):")
steps = difflib.unified_diff(before.split(". "), after.split(". "), lineterm="", n=0)
changed = [line for line in steps if line[:1] in "+-" and line[:3] not in ("+++", "---")]
print("\n".join(changed[:12]) if changed else "no change: GEPA kept the hand-tuned instruction")
log = program.detailed_results
for idx, score in enumerate(log.val_aggregate_scores):
    print(f"candidate {idx}: dev score {score:.3f} (n = 20 dev policy items)")
print(f"metric calls used: {log.total_metric_calls} of 40 (max_metric_calls = 40); seed 0; one thread")
print(f"calls answered from the recording: {engine.answered}")
print(f"prompt tokens spent by the optimiser: {engine.prompt_tokens:,}")
print(f"prompt tokens per call, mean over the calls answered: {engine.prompt_tokens / engine.answered:,.0f}")
