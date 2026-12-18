"""Whole clauses against each clause's best sentence, for the top five by BM25 on the 20 dev items, with near-duplicates
removed in both. No model runs. Printed: recall at 5 for each arm (the gold share, as recall-at-k defines it; the arms keep
each clause's ID, so it is the same by construction); whether a number answer's value is in the kept text, over the items
with a number answer (a yes/no answer is a word the clauses do not carry as a value, so those items are left out); and each
prompt's mean tokens on the 4B's tokenizer."""
from lib import context, passages as P, stats   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

CH, EX = P.CHAPTER, "trim-clauses"
items = P.items()
numeric = [item for item in items if item["answer_type"] in ("number", "int")]
tk = Tokens("4b")
arms = {"whole": P.whole_top, "extracted": P.extracted_top}
present, tokens = {}, {}
for name, pick in arms.items():
    kept_by_item = [pick(item) for item in items]
    share = [P.gold_share(item, kept) for item, kept in zip(items, kept_by_item)]
    value, lo, hi = stats.rate_interval(share, f"{CH}/{EX}/recall-{name}")
    print(f"recall at 5, {name} clauses:", stats.fmt_rate(value, lo, hi, len(items), "BM25, no model", "dev, answerable"))
    present[name] = [int(P.answer_present(item, pick(item))) for item in numeric]
    value, lo, hi = stats.rate_interval(present[name], f"{CH}/{EX}/answer-{name}")
    print(f"number answer in the sent text, {name} clauses:", stats.fmt_rate(value, lo, hi, len(numeric), "BM25, no model", "dev, number answers"))
    prompts = [P.messages(context.question_of(item), kept) for item, kept in zip(items, kept_by_item)]
    tokens[name] = P.mean_tokens(prompts, tk)
    print(f"prompt tokens, {name} clauses, mean: {tokens[name]:,}")
value, lo, hi = stats.paired_difference(present["extracted"], present["whole"], f"{CH}/{EX}/answer-difference")
print("number answer in the sent text, extracted minus whole:", stats.fmt_diff(value, lo, hi, len(numeric), "BM25, no model", "dev, number answers"))
