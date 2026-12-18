"""Two consecutive calls of the day, and the longest token prefix they share: the part a prefix cache can reuse when the
second call follows the first. The point rests on the reuse line, which counts tokens, not characters."""
from lib import cache, tokens  # lib first: threads and seeds are fixed before any library loads

tk = tokens.Tokens("4b")  # the 4B's tokenizer and chat template: the spec's model (plan 8.9)
calls = cache.day()
# Two policy calls in a row: both carry chapter 3's instruction and the directory, so the prefix is long.
a, b = [(x, y) for x, y in zip(calls, calls[1:]) if x["kind"] == y["kind"] == "policy"][0]
ids_a = cache.layout_ids(tk, cache.policy_parts(a["item"]), "stable-first")
ids_b = cache.layout_ids(tk, cache.policy_parts(b["item"]), "stable-first")
n = cache.lcp(ids_a, ids_b)  # the longest run of identical token IDs from the start, not a text match
assert ids_a[:n] == ids_b[:n] and (n == min(len(ids_a), len(ids_b)) or ids_a[n] != ids_b[n])
print(f"call A at {cache.clock(a['at'])}: {len(ids_a):,} tokens")
print(f"call B at {cache.clock(b['at'])}: {len(ids_b):,} tokens")
print(f"longest common prefix: {n:,} tokens")
print(f"share of call B reusable: {n / len(ids_b):.3f}")
print(f"first differing token: position {n:,}, call A {tk.tokenizer.decode([ids_a[n]])!r}, call B {tk.tokenizer.decode([ids_b[n]])!r}")
print(f"tokens after the prefix: call A {len(ids_a) - n:,}, call B {len(ids_b) - n:,}")
