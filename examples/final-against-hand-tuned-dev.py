"""Chapter 10's paired dev comparison of the final spec and the hand-tuned program on the same 20 dev policy items: the
final spec's recorded replies (final-dev-4b, the 4B) against the hand-tuned program's (dev-4b, the 4B). Dev, not held-out:
the held-out read is in final-spec-against-v0. The intervals use the same labels as final-spec-against-v0's dev points,
so the figure and this output agree. No model runs."""
from lib import dspylm, optimise, pilot, stats  # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

tk = Tokens("4b")
dev = optimise.dev_items()
print(f"dev subset: 20 answerable policy items of split dev, in item-ID order; n = {len(dev)}")
lm = dspylm.replay_lm("4b", optimise.open_recording("dev-4b"))
hand = optimise.run_dev(lm, optimise.to_examples(dev), optimise.Policy(), {"run": "dev-4b", "split": "dev",
                                                                          "setting": "hand-tuned"})
assert lm.engine.misses == 0, "dev-4b is missing calls for this run"
final_rep = optimise.open_recording("final-dev-4b")
final = pilot.score_pilot(dev, [final_rep.answer(tk.encode(tk.render(optimise.spec_messages(i, tool_request=False))))
                                for i in dev])
hand_ok, final_ok = [r["correct"] for r in hand], [s["correct"] for s in final]
rate, lo, hi = stats.rate_interval(final_ok, "chapter10/dev/final-spec")
print("final spec, dev accuracy:", stats.fmt_rate(rate, lo, hi, len(dev), "recorded 4B", "dev"))
rate, lo, hi = stats.rate_interval(hand_ok, "chapter10/dev/hand-tuned")
print("hand-tuned, dev accuracy:", stats.fmt_rate(rate, lo, hi, len(dev), "recorded 4B", "dev"))
diff, lo, hi = stats.paired_difference(final_ok, hand_ok, "final-against-hand-tuned-dev/paired")
print("final spec minus hand-tuned, accuracy:", stats.fmt_diff(diff, lo, hi, len(dev), "recorded 4B", "dev"))
