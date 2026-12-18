"""Context v0's token bill: the tokens in each part of one item's prompt, then the median and largest prompt over the 40
dev items of chapter 1's pilot. Counts only; no model runs, so the bill is the same on every run."""
from lib import context, pilot                  # lib first: threads and seeds are fixed before any library loads
import statistics

from lib.tokens import Tokens

tok = Tokens("4b")
items = pilot.pilot_items()
print("items in the pilot:", len(items))

# One policy item, part by part. The template line is what the chat format adds around the parts.
first = items[0]
for name, tokens in context.rows(context.build(first), tok):
    print(f"{name}, tokens for {first['item_id']}:", f"{tokens:,}")

# The whole prompt for every item. Only the total is kept per item: the parts are shown above for one.
built = [(item, context.build(item)) for item in items]
totals = {item["item_id"]: context.rows(ctx, tok)[-1][1] for item, ctx in built}
# With an even count the median falls between two items. median_low keeps the answer a whole number of tokens.
print("median total prompt over the pilot, tokens:", f"{statistics.median_low(totals.values()):,}")
smallest_id, smallest = min(totals.items(), key=lambda pair: (pair[1], pair[0]))
print("smallest total prompt over the pilot, tokens:", f"{smallest:,}", "for", smallest_id)
largest_id, largest = max(totals.items(), key=lambda pair: (pair[1], pair[0]))
print("largest total prompt over the pilot, tokens:", f"{largest:,}", "for", largest_id)

# Gold clauses: the items with gold clauses (policy and history items with clauses, not tools) whose kept clauses lack
# the gold clause, and of those, the ones that kept the other tariff version's copy of a gold clause instead.
with_gold = [(item, ctx) for item, ctx in built if context.gold_present(item, ctx) is not None]
missing = [(item, ctx) for item, ctx in with_gold if not context.gold_present(item, ctx)]
other_copy = [(item, ctx) for item, ctx in missing
              if any(c["id"] in item["gold_clauses"] and c["version"] != item["gold_version"] for c in ctx.kept_clauses)]
print("items with a gold clause whose kept clauses lack it:", f"{len(missing)} of {len(with_gold)}")
print("of those, items that kept the other version's copy of a gold clause:", f"{len(other_copy)} of {len(missing)}")
