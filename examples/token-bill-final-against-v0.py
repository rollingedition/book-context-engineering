"""The final spec's token bill against v0's, on every held-out policy item, by part. Counts only: no model runs, and
the held-out items' text is read here for their token counts alone (not a held-out model read, not a log claim)."""
from lib import context, cache, optimise, spec as specs  # lib first: threads and seeds are fixed before any library loads
import statistics

from lib.tokens import Tokens

tk = Tokens("4b")
SPEC = specs.check(specs.load())
kinds = {k: len(context.load_items(k, split="held-out")) for k in ("policy", "tools", "history", "memory")}
print("held-out items by kind:", ", ".join(f"{k} {v}" for k, v in kinds.items()))
items = optimise.answerable("held-out")
print("held-out policy items answerable and eligible (the set the final spec is billed on): n =", len(items))

final_totals, v0_totals, final_parts, v0_parts = [], [], {}, {}
for item in items:
    parts = cache.policy_parts(item)
    messages = specs.messages(SPEC, item)
    final_totals.append(tk.count_chat(messages))
    for name, text in parts.items():
        if text:
            final_parts.setdefault(name, []).append(tk.count(text))
    rows = context.rows(context.build(item), tk)
    v0_totals.append(rows[-1][1])
    for name, count in rows[:-1]:
        v0_parts.setdefault(name, []).append(count)

def line(label, values):
    return f"{label}: median {statistics.median_low(values):,}, largest {max(values):,}"

for name in sorted(final_parts):
    print("final part", name, "-", line("tokens", final_parts[name]))
for name in sorted(v0_parts):
    print("v0 part", name, "-", line("tokens", v0_parts[name]))
print(line("final spec, whole prompt", final_totals))
print(line("v0, whole prompt", v0_totals))
diff = [f - v for f, v in zip(final_totals, v0_totals)]
print(f"final minus v0 per item: fewer on {sum(d < 0 for d in diff)}, more on {sum(d > 0 for d in diff)}, "
      f"equal on {sum(d == 0 for d in diff)}; n = {len(diff)}")
