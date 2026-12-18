"""The recorded 4B's answers when the gold clauses sit first, in the middle, or last among whole filler clauses, with every
prompt at 2,048 tokens. The gold block is one or two clauses (a comparison item has two); the filler is BM25's ranking for the
question, with no gold clause ID, so only the gold block's place changes. Replies come from passages-4b, by token IDs."""
from lib import passages as P, score, stats   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

CH, EX = P.CHAPTER, "gold-position-sweep"
items = P.items()
tk = Tokens("4b")
correct = {}
for item in items:
    filler = P.filler_for(item, tk)
    for position in P.POSITIONS:
        messages = P.position_messages(item, position, tk, filler)
        reply = P.answers([messages], "passages-4b")[0]
        correct.setdefault(position, []).append(int(score.score_item(item, reply)["correct"]))
        assert tk.count_chat(messages) == P.POSITION_TOKENS
print(f"full prompt tokens at every position: {P.POSITION_TOKENS:,} (checked on all {3 * len(items)} prompts)")
for position in P.POSITIONS:
    value, lo, hi = stats.rate_interval(correct[position], f"{CH}/{EX}/accuracy-{position}")
    print(f"accuracy, gold {position}:", stats.fmt_rate(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
for position in ("middle", "last"):
    value, lo, hi = stats.paired_difference(correct[position], correct["first"], f"{CH}/{EX}/difference-{position}")
    print(f"accuracy, gold {position} minus first:", stats.fmt_diff(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
value, lo, hi = stats.paired_difference(correct["middle"], correct["last"], f"{CH}/{EX}/difference-middle-last")
print("accuracy, gold middle minus last:", stats.fmt_diff(value, lo, hi, len(items), "recorded 4B", "dev, all 20"))
