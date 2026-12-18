"""A memory store written across sessions, read by key by the recorded 4B. The store keeps the value written last for
each key, so a changed value replaces the old one. Each traveller's question asks one key; the printed rates name the
subset they are over."""
from lib import history as H, stats   # lib first: threads and seeds are fixed before any library loads

CH, REC = H.CHAPTER, "memory-4b"
items = H.memory_items()
prompts = [H.memory_messages(item) for item in items]
H.checked_tokens(prompts)                              # every prompt at or under the 4,096-token ceiling
replies = H.answers(prompts, REC)
correct = [int(H.correct(item, reply)) for item, reply in zip(items, replies)]
changed = [c for c, item in zip(correct, items) if item["changed"]]
stale = [int(H.stale(item, reply)) for item, reply in zip(items, replies) if item["changed"]]  # unchanged keys have no old value
value, lo, hi = stats.rate_interval(correct, f"{CH}/memory/all")
print("recall of the current value, read by key:", stats.fmt_rate(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
value, lo, hi = stats.rate_interval(changed, f"{CH}/memory/changed")
print("recall, on the keys changed in session 2:", stats.fmt_rate(value, lo, hi, len(changed), "recorded 4B", "dev, changed"))
print(f"old value given, on the keys changed in session 2: {sum(stale)} of {len(stale)}")
