"""BM25 over every statement a traveller made across sessions, with no model. The statement that states the current value
is the target; a stale statement can rank above it, because the store keeps every statement the traveller made. Ties keep
the earlier statement first. The stale count is for these templates: a question that names both answer options ("window or
aisle") and a session-one statement that shares its wording with the question can make the stale statement rank first.
The last two lines say how many of the stale-first rankings are exact score ties, and how many the stale statement outscores."""
import bm25s
from lib import history as H, stats   # lib first: threads and seeds are fixed before any library loads
from lib.retrieval import bm25_tokens

CH = H.CHAPTER
items = H.memory_items()
hits = {1: [], 3: []}
stale_top = []
ties = outscores = 0
for item in items:
    texts = [s["text"] for s in item["statements"]]
    ranked = H.rank_statements(item["question"], texts)
    for k in hits:
        hits[k].append(int(item["gold"] in ranked[:k]))  # the current value's statement is in the top k
    top = item["statements"][ranked[0]] if ranked else None
    is_stale = int(top is not None and top["key"] == item["key"] and top["value"] != item["answer"])
    stale_top.append(is_stale)
    if is_stale:                                          # the same scores rank_statements ranks by
        index = bm25s.BM25()
        index.index([bm25_tokens(t) for t in texts], show_progress=False)
        scores = index.get_scores(bm25_tokens(item["question"]))
        top_score, gold_score = round(float(scores[ranked[0]]), 9), round(float(scores[item["gold"]]), 9)
        ties += int(top_score == gold_score)
        outscores += int(top_score > gold_score)
for k in hits:
    value, lo, hi = stats.rate_interval(hits[k], f"{CH}/retrieve/recall-{k}")
    print(f"recall at {k}, the statement that states the current value:",
          stats.fmt_rate(value, lo, hi, len(items), "BM25, no model", "dev, all 20 travellers"))
print(f"top statement is a stale one: {sum(stale_top)} of {len(items)}")
print(f"stale-first rankings that are exact score ties with the current statement: {ties} of {sum(stale_top)}")
print(f"stale-first rankings where the stale statement outscores the current one: {outscores} of {sum(stale_top)}")
