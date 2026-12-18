"""The recorded 4B with the whole tariff of one version in its prompt, against its own top-five arm on the same 20 dev items.
The whole tariff is one prefix of 26,431 tokens, past the 0.6B's recording window (16,384 tokens, recordings/queue.py), so only
the 4B runs it. The first call reads the prefix cold; each later call reuses the prefix the call before left in the same
process, and the recorded reuse counts show it."""
from lib import passages as P, score, stats   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

CH, EX = P.CHAPTER, "whole-tariff-against-top-five"
items = P.items()
tk = Tokens("4b")
prefix = P.prefix_check(tk, items)
whole = P.calls([P.whole_messages(item) for item in items], "whole-tariff-4b")
top5 = P.answers([P.top_k_messages(item, 5) for item in items], "passages-4b")
print(f"whole tariff prefix, tokens: {prefix:,}")
print(f"whole tariff version: {P.whole_version()}; 4B recording window: {P.windows()['4b']:,} tokens")
assert whole[0]["reused_tokens"] == 0, "the first call is cold"
# A later call reuses the longest token prefix it shares with the call before: the tariff, then the start of the user turn
# that the questions have in common (the chat template's user opening and the first words of each question).
ids = [tk.encode_chat(P.whole_messages(item)) for item in items]
shared = [next((n for n, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))) for x, y in zip(ids, ids[1:])]
assert all(call["reused_tokens"] == s for call, s in zip(whole[1:], shared)), "reuse is not the shared prefix with the call before"
assert all(call["reused_tokens"] >= prefix for call in whole[1:]), "every later call reuses the prefix"
print(f"reused tokens (prefix plus the shared start of the user turn), calls 2 to {len(items)}, min: "
      f"{min(c['reused_tokens'] for c in whole[1:]):,}")
print(f"evaluated tokens, calls 2 to {len(items)}, max: {max(c['evaluated_tokens'] for c in whole[1:]):,}")
whole_ok = [int(score.score_item(item, c["reply"])["correct"]) for item, c in zip(items, whole)]
top_ok = [int(score.score_item(item, reply)["correct"]) for item, reply in zip(items, top5)]
for name, values in (("whole tariff", whole_ok), ("top five", top_ok)):
    value, lo, hi = stats.rate_interval(values, f"{CH}/{EX}/accuracy-{name.replace(' ', '-')}")
    print(f"accuracy, {name}:", stats.fmt_rate(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
value, lo, hi = stats.paired_difference(whole_ok, top_ok, f"{CH}/{EX}/difference")
print("accuracy, whole tariff minus top five:", stats.fmt_diff(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
