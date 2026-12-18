"""BM25's recall at k on the 20 dev items: the share of each item's gold clauses (in their gold version) that are in the top
k, averaged over the items, as the style sheet defines it. No model runs. The three rates are over the same 20 items."""
from lib import passages as P, stats   # lib first: threads and seeds are fixed before any library loads

CH, EX = P.CHAPTER, "recall-at-k"
items = P.items()
for k in P.TOP_K:
    share = [P.gold_share(item, P.top_k(item, k)) for item in items]
    value, lo, hi = stats.rate_interval(share, f"{CH}/{EX}/recall-at-{k}")
    print(f"recall at {k}:", stats.fmt_rate(value, lo, hi, len(items), "BM25, no model", "dev, answerable"))
