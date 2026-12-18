"""Chapter 10's adapter swap: the hand-tuned program under DSPy's ChatAdapter and under its XMLAdapter, on the same 20 dev
policy items, replayed from the recorded 4B (adapter-swap-4b). It first prints DSPy's default adapter and the start of each
adapter's rendered prompt for one dev item (rendered locally, no model). The claims are prompt tokens and validity (replies
the adapter could parse). Accuracy is expected to show no difference at n = 20, and the paired line says so before its
number. No model runs."""
from lib import optimise, dspylm, stats  # lib first: threads and seeds are fixed before any library loads
import statistics

dev = optimise.to_examples(optimise.dev_items())
print(f"dev subset: 20 answerable policy items of split dev, in item-ID order; n = {len(dev)}")
print("scoring: an unparsed reply counts as wrong")
print("rendered for the first dev item, no model call:")
for line in optimise.rendered_lines(dev[0]):
    print(line)

rep = optimise.open_recording("adapter-swap-4b")
lm = dspylm.replay_lm("4b", rep)
arms = optimise.run_adapter_swap(lm, dev, {"run": "adapter-swap", "split": "dev"})
assert lm.engine.misses == 0, "adapter-swap-4b is missing calls for this run"
for name, label in (("chat", "ChatAdapter"), ("xml", "XMLAdapter")):
    rows = arms[name]
    tokens = [row["tokens"] for row in rows]
    parsed = sum(row["parsed"] is True for row in rows)
    print(f"{label}, prompt tokens: median {statistics.median_low(tokens):,}, largest {max(tokens):,} (n = {len(rows)})")
    print(f"{label}, replies parsed: {parsed} of {len(rows)}")
    rate, lo, hi = stats.rate_interval([row["correct"] for row in rows], f"adapter-swap/{name}")
    print(f"{label}, accuracy:", stats.fmt_rate(rate, lo, hi, len(rows), "recorded 4B", "dev"))

chat, xml = arms["chat"], arms["xml"]
per_item = [b["tokens"] - a["tokens"] for a, b in zip(chat, xml)]
print(f"prompt tokens, XMLAdapter minus ChatAdapter, per item: fewer on {sum(d < 0 for d in per_item)}, "
      f"more on {sum(d > 0 for d in per_item)}, equal on {sum(d == 0 for d in per_item)}; n = {len(per_item)}")
print("expected before the number: a paired difference on 20 items is not expected to show at n = 20 (about 0.3 or more would)")
diff, lo, hi = stats.paired_difference([row["correct"] for row in xml], [row["correct"] for row in chat],
                                       "adapter-swap/paired")
print("accuracy, XMLAdapter minus ChatAdapter:", stats.fmt_diff(diff, lo, hi, len(xml), "recorded 4B", "dev"))
