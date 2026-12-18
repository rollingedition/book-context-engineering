"""The recorded 4B's answers with the top 1, 3 and 5 BM25 clauses, on the same 20 dev items: accuracy over all 20, accuracy
on the items where every gold clause is in the top k, and the prompt's tokens. Differences are paired, against top 1. The
replies come from the passages-4b recording, looked up by each prompt's token IDs: a changed prompt is a miss, not a guess."""
from lib import passages as P, score, stats   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

CH, EX = P.CHAPTER, "top-k-sweep"
items = P.items()
tk = Tokens("4b")
correct, present = {}, {}
for k in P.TOP_K:
    prompts = [P.top_k_messages(item, k) for item in items]
    replies = P.answers(prompts, "passages-4b")
    correct[k] = [int(score.score_item(item, reply)["correct"]) for item, reply in zip(items, replies)]
    present[k] = [int(P.gold_present(item, P.top_k(item, k))) for item in items]
    value, lo, hi = stats.rate_interval(correct[k], f"{CH}/{EX}/accuracy-top-{k}")
    print(f"accuracy, top {k}:", stats.fmt_rate(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
    have = [c for c, p in zip(correct[k], present[k]) if p]
    value, lo, hi = stats.rate_interval(have, f"{CH}/{EX}/present-top-{k}")
    print(f"accuracy, top {k}, every gold clause in the top k:", stats.fmt_rate(value, lo, hi, len(have), "recorded 4B", "dev, present"))
    print(f"prompt tokens, top {k}, mean: {P.mean_tokens(prompts, tk):,}")
for k in P.TOP_K[1:]:
    value, lo, hi = stats.paired_difference(correct[k], correct[1], f"{CH}/{EX}/difference-top-{k}")
    print(f"accuracy, top {k} minus top 1:", stats.fmt_diff(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
