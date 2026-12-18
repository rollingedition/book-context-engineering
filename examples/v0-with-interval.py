"""v0's accuracy on the 40 dev pilot items, with its 95% interval, and the effect of packing v0 to 4,096 tokens on the same
items, as a paired difference. Both are the recorded 4B's replies, scored in code: v0's come from pilot-v0-4b, and the
packed prompts' from budget-v0-4b. No model runs. The interval is over items, and a difference is paired on them."""
from collections import Counter

from lib import budget, context, pilot, stats   # lib first: threads and seeds are fixed before any library loads
from lib.score import score_item

BUDGET = 4096
LABEL = "count-tokens-and-set-a-budget/v0-with-interval"   # one label per figure: each draws from its own generator
items = pilot.pilot_items()
clauses, tools = context.load_clauses(), context.load_tools()

# v0 as recorded, and the same items with v0 packed to the budget: the replay looks each packed prompt up by its token IDs.
v0 = [int(scores["correct"]) for scores in pilot.score_pilot(items, pilot.recorded_replies(items))]
packed, replies = pilot.packed_replies(items, BUDGET)
budgeted = [int(score_item(item, reply)["correct"]) for item, reply in zip(items, replies)]

rate, lo, hi = stats.rate_interval(v0, f"{LABEL}/v0")
print("v0, all kinds:", stats.fmt_rate(rate, lo, hi, len(v0), "recorded 4B", "dev"))
rate, lo, hi = stats.rate_interval(budgeted, f"{LABEL}/budget")
print("v0 packed to 4,096 tokens, all kinds:", stats.fmt_rate(rate, lo, hi, len(budgeted), "recorded 4B", "dev"))
diff, lo, hi = stats.paired_difference(budgeted, v0, f"{LABEL}/difference")   # variant minus baseline (v0), paired
print("packed minus v0, paired:", stats.fmt_diff(diff, lo, hi, len(v0), "recorded 4B", "dev"))

# The items the budget changed, each way: the wins and losses the interval is built from.
print("items right only with the budget:", sum(b and not v for b, v in zip(budgeted, v0)))
lost = [(item, p) for item, p, b, v in zip(items, packed, budgeted, v0) if v and not b]
print("items right only in v0:", len(lost))
print("items right only in v0, gold clause dropped by packing:",
      sum(budget.gold_dropped(item, p, clauses, tools) for item, p in lost))
by_kind = Counter(item["kind"] for item, _ in lost)
for kind in ("policy", "tools", "history"):
    print(f"items right only in v0, {kind}:", by_kind[kind])
