"""Chapter 10's final spec against the hand-tuned program on held-out, and its figure: the 4B's accuracy on 20 answerable
policy items drawn for the one held-out read (heldout-4b), for the final spec (lib.spec's messages) and for the hand-tuned
program (DSPy's rendering of the same instruction and context; also what GEPA returned at 40 metric calls). The figure's
dev points are the same 20 dev policy items for both contexts (dev-4b and final-dev-4b). v0 was not run on the 4B
held-out (its prompts are long; decision 1 of plan-resize); its tokens are in token-bill-final-against-v0. The held-out
read was made once, when heldout-4b was recorded, and is logged in notes/heldout-log.md; this example replays it."""
from lib import context, dspylm, optimise, pilot, spec as specs, stats  # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens
import re, statistics

SPEC = specs.check(specs.load())
rep = optimise.open_recording("heldout-4b")  # checked before any held-out read
kinds = {k: len(context.load_items(k, split="held-out")) for k in ("policy", "tools", "history", "memory")}
print("held-out items by kind:", ", ".join(f"{k} {v}" for k, v in kinds.items()))
held = optimise.heldout_items(20)
print(f"held-out subset: 20 answerable policy items; n = {len(held)}")
tk = Tokens("4b")
final_msgs = [optimise.spec_messages(item, tool_request=False) for item in held]
final_replies = [rep.answer(tk.encode(tk.render(m))) for m in final_msgs]
final_scores = pilot.score_pilot(held, final_replies)
lm = dspylm.replay_lm("4b", rep)
hand = optimise.run_dev(lm, optimise.to_examples(held), optimise.Policy(), {"run": "heldout-4b", "split": "held-out",
                                                                           "setting": "hand-tuned"})
assert lm.engine.misses == 0, "heldout-4b is missing calls for this run"
final_ok, hand_ok = [s["correct"] for s in final_scores], [r["correct"] for r in hand]
for name, tag, ok in (("final spec", "final", final_ok), ("hand-tuned", "hand", hand_ok)):
    rate, lo, hi = stats.rate_interval(ok, f"final-spec-against-v0/{tag}")
    print(f"{name}, held-out accuracy:", stats.fmt_rate(rate, lo, hi, len(held), "recorded 4B", "held-out"))
diff, dlo, dhi = stats.paired_difference(final_ok, hand_ok, "final-spec-against-v0/paired")
print("expected before the number: no difference this run can detect at n = 20 (a paired difference of about 0.3 or more would show)")
print("final spec minus hand-tuned, accuracy:", stats.fmt_diff(diff, dlo, dhi, len(held), "recorded 4B", "held-out"))
def reword(m: re.Match) -> str:
    """The item lines end in 'same value yes/no; final spec reply has words yes/no'; print the words, not the keys."""
    return f"; {'same value' if m[1] == 'yes' else 'different value'}; final spec reply {'adds a unit word' if m[2] == 'yes' else 'adds no unit word'}"


for line in optimise.held_out_lines(held, final_scores, final_replies, hand, lm.engine.answered):
    print(re.sub(r"; same value (yes|no); final spec reply has words (yes|no)$", reword, line))
final_tokens, hand_tokens = [tk.count_chat(m) for m in final_msgs], [row["tokens"] for row in hand]
print(f"final spec, prompt tokens (n = {len(held)}): median {statistics.median_low(final_tokens):,}, largest {max(final_tokens):,}")
print(f"hand-tuned, prompt tokens (n = {len(held)}): median {statistics.median_low(hand_tokens):,}, largest {max(hand_tokens):,}")

# The figure: dev and held-out accuracy by context, 4B only. The dev points are the same 20 dev policy items for both.
dev_hand_ok, dev_final_ok = optimise.dev_points(tk)
for name, tag, ok in (("hand-tuned", "hand-tuned", dev_hand_ok), ("final spec", "final-spec", dev_final_ok)):
    rate, lo, hi = stats.rate_interval(ok, f"chapter10/dev/{tag}")
    print(f"{name}, dev accuracy:", stats.fmt_rate(rate, lo, hi, len(dev_hand_ok), "recorded 4B", "dev"))
optimise.draw_by_context({
    "hand-tuned": {"dev": (dev_hand_ok, "chapter10/dev/hand-tuned"), "held-out": (hand_ok, "final-spec-against-v0/hand")},
    "final spec": {"dev": (dev_final_ok, "chapter10/dev/final-spec"), "held-out": (final_ok, "final-spec-against-v0/final")},
})
