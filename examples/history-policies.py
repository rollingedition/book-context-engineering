"""Three history policies on the same 20 dev conversations, in which the traveller changes a fact late, after a
running summary has been written at a 2,048-token checkpoint. The full history keeps the change; the summary carries
the old value; the trip state is filled from the generator's record of each change, so it measures the 4B reading a correct
state. Recall and prompt tokens are paired with the full arm. The last lines split recall and the string counts by fact."""
from lib import history as H, stats   # lib first: threads and seeds are fixed before any library loads

CH, REC = H.CHAPTER, "history-policies-4b"
items = H.late_items()
summaries = H.answers([H.summary_messages(item) for item in items], "history-summaries-4b")  # written at the checkpoint
arms = {"full": [H.full_messages(item) for item in items],
        "summary": [H.running_summary_messages(item, s) for item, s in zip(items, summaries)],
        "state": [H.trip_state_messages(item) for item in items]}
correct, sizes = {}, {}
for arm, prompts in arms.items():
    sizes[arm] = H.checked_tokens(prompts)             # every prompt at or under 4,096 tokens
    replies = H.answers(prompts, REC)
    correct[arm] = [int(H.correct(item, reply)) for item, reply in zip(items, replies)]
    stale = [int(H.stale(item, reply)) for item, reply in zip(items, replies)]
    mean, lo, hi = H.mean_interval(sizes[arm], f"{CH}/policies/{arm}/tokens")
    print(f"mean prompt tokens, {arm} (95% interval {lo:,.0f} to {hi:,.0f}; n = {len(items)}; dev, late conversations): "
          f"{mean:,.0f}; largest {max(sizes[arm]):,}")
    print(f"stale answers, {arm}: {sum(stale)} of {len(items)}")
    value, lo, hi = stats.rate_interval(correct[arm], f"{CH}/policies/{arm}/recall")
    print(f"recall of the current value, {arm}:", stats.fmt_rate(value, lo, hi, len(items), "recorded 4B", "dev, late conversations"))
for arm in ("summary", "state"):
    value, lo, hi = stats.paired_difference(correct[arm], correct["full"], f"{CH}/policies/{arm}/recall-diff")
    print(f"recall, {arm} minus full:", stats.fmt_diff(value, lo, hi, len(items), "recorded 4B", "dev, late, paired"))
    value, lo, hi = stats.paired_difference(sizes[arm], sizes["full"], f"{CH}/policies/{arm}/tokens-diff")
    print(f"prompt tokens, {arm} minus full:", f"{value:+,.0f} (95% interval {lo:+,.0f} to {hi:+,.0f}; n = {len(items)} paired)")
# String counts in the full transcripts: how often each value's text appears, not whether a reply quoted it.
old_counts = [H.transcript(item["turns"]).count(str(item["stale"])) for item in items]
new_counts = [H.transcript(item["turns"]).count(str(item["answer"])) for item in items]
print(f"string count, old value, mean per full transcript: {sum(old_counts) / len(items):.2f}")
print(f"string count, new value, mean per full transcript: {sum(new_counts) / len(items):.2f}")
print(f"string count, old value more often than new value: {sum(o > n for o, n in zip(old_counts, new_counts))} of {len(items)}")
# Recall of the current value by fact, for each policy: date items and railcard items, ten conversations each.
for arm in arms:
    for fact in ("date", "railcard"):
        hit = [c for c, item in zip(correct[arm], items) if item["fact"] == fact]
        rate = stats.rate_interval(hit, f"{CH}/policies/{arm}/{fact}")
        print(f"recall of the current value, {arm}, {fact} items:", stats.fmt_rate(*rate, len(hit), "recorded 4B", f"dev, late conversations, {fact} items"))
# String counts by fact, in the conversation before the question (the question lists both railcard values).
for fact in ("date", "railcard"):
    old = [H.transcript(item["turns"][:-1]).count(str(item["stale"])) for item in items if item["fact"] == fact]
    new = [H.transcript(item["turns"][:-1]).count(str(item["answer"])) for item in items if item["fact"] == fact]
    print(f"string count, old value, {fact} items, mean before the question: {sum(old) / len(old):.2f}")
    print(f"string count, new value, {fact} items, mean before the question: {sum(new) / len(new):.2f}")
    print(f"string count, old value more often than new, {fact} items: {sum(o > n for o, n in zip(old, new))} of {len(old)}")
