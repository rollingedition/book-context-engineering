"""Exact match against the parsed value, and the normalised match, on recorded replies to chapter 1's 25 dev policy items.
Exact match marks a right value wrong when its case or form differs from the gold; a reply that opens with a clause
header is wrong on both scorers, because the value inside it is never the answer. Both are printed, with each case, and
each header reply the recorded 4B gave is printed with its gold answer."""
from lib import formats, pilot, stats, instructions   # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.tokens import Tokens
from lib import context

LABEL = "ask-for-structured-output/scorer-exact-against-parsed"
items = [item for item in pilot.pilot_items() if item["kind"] == "policy"]
n = len(items)

# The 4B's chapter 1 replies. Each is parsed as a free-text answer (one line), then scored two ways.
replies = pilot.recorded_replies(items)
values = [formats.parse("free", reply) for reply in replies]
exact = [int(value is not None and formats.exact_match(item["answer"], value)) for item, value in zip(items, values)]
normal = [int(value is not None and formats.normalised_match(item["answer"], value, item["answer_type"]))
          for item, value in zip(items, values)]
for name, scores in (("exact match", exact), ("normalised match", normal)):
    rate, lo, hi = stats.rate_interval(scores, f"{LABEL}/{name}")
    print(f"{name}:", stats.fmt_rate(rate, lo, hi, n, "recorded 4B", "dev, chapter 1 policy"))

# Right under the normalised match, marked wrong by exact match: the scorer's own error, shown case by case.
marked = [k for k in range(n) if normal[k] and not exact[k]]
print(f"recorded 4B, right values exact match marks wrong: {len(marked)} of {n}")
for k in marked:
    print(f"  {items[k]['item_id']}: gold {items[k]['answer']!r}, parsed {values[k]!r}")

# A reply that opens with a clause header: the value is inside the header, so both scorers mark it wrong.
headers = [k for k in range(n) if instructions.HEADER.match(replies[k].strip())]
print(f"recorded 4B, replies that open with a clause header, wrong on both scorers: "
      f"{sum(1 for k in headers if not normal[k])} of {n}")
for k in headers:
    print(f"recorded 4B, {items[k]['item_id']}: gold {items[k]['answer']!r}, reply {replies[k].strip()!r}")

# Chapter 1's live 0.6B: the same items, the recording replayed under the 0.6B's own tokenizer (P1-8's instance).
small_tk, small = Tokens("0.6b"), Replay(name="pilot-v0-0-6b")
for item in items:
    reply = small.answer(small_tk.encode_chat(context.build(item).messages))
    if instructions.HEADER.match(reply.strip()):
        value = formats.parse("free", reply)
        print(f"recorded 0.6B, {item['item_id']}: gold {item['answer']!r}, reply {reply!r}, parsed {value!r}, "
              f"normalised right: {formats.normalised_match(item['answer'], value, item['answer_type'])}")
