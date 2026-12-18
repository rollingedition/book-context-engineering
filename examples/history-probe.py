"""Whether the recorded 4B still recalls a changed travel detail in five dev conversations, at 2,048 and at 4,096 tokens.
The change is the second turn, so every later turn sits between it and the question. The printed counts are the
probe's whole result: five items are not a rate, and the chapter says so. The probe's missed items are printed with the
fact each asks, and the new value's string counts after the change, by fact, so the chapter can say what they show."""
from lib import history as H, stats   # lib first: threads and seeds are fixed before any library loads

CH, REC = H.CHAPTER, "history-probe-4b"
FACTS = ("date", "railcard")
missed_ids = {}
for length in H.LENGTHS:
    items = H.probe_items(length)
    prompts = [H.full_messages(item) for item in items]
    sizes = H.checked_tokens(prompts)                  # every prompt at or under the 4,096-token ceiling
    replies = H.answers(prompts, REC)
    correct = [int(H.correct(item, reply)) for item, reply in zip(items, replies)]
    stale = [int(H.stale(item, reply)) for item, reply in zip(items, replies)]
    print(f"prompt tokens at {length:,}, largest: {max(sizes):,}")
    print(f"missed at {length:,}: {len(items) - sum(correct)} of {len(items)}")
    print(f"stale answers at {length:,}: {sum(stale)} of {len(items)}")
    value, lo, hi = stats.rate_interval(correct, f"{CH}/probe/{length}")
    print(f"recall of the current value at {length:,}:",
          stats.fmt_rate(value, lo, hi, len(items), "recorded 4B", "dev, probe conversations"))
    # Which item and which fact each miss is about; the change is turns 1 and 2, so after it is turns[3:-1].
    missed = [item for item, c in zip(items, correct) if not c]
    missed_ids[length] = {item["item_id"] for item in missed}
    print(f"missed at {length:,}, by item: " + (", ".join(f"{i['item_id']} ({i['fact']})" for i in missed) or "none"))
    for fact in FACTS:
        sub = [c for item, c in zip(items, correct) if item["fact"] == fact]
        print(f"missed at {length:,}, {fact} items: {len(sub) - sum(sub)} of {len(sub)}")
    for fact in FACTS:
        sub = [item for item in items if item["fact"] == fact]
        after = [H.transcript(item["turns"][3:-1]).count(str(item["answer"])) for item in sub]
        print(f"new value after the change, string count, {fact} items, mean at {length:,}: {sum(after) / len(sub):.2f}")
print("same items missed at both lengths: " + ("yes" if missed_ids[H.LENGTHS[0]] == missed_ids[H.LENGTHS[1]] else "no"))
