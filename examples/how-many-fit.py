"""What each model's recording window leaves for passages. The passage budget is the window less the reply's output limit
and the prompt with no passages, counted on that model's own tokenizer and template; the windows are the book's recording
settings (recordings/queue.py), not the models' limits. The last line counts the top-ranked clauses whose full prompt fits
the window less the output limit, per item, with the ranking's length beside it."""
from lib import passages as P   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

CH, EX = P.CHAPTER, "how-many-fit"
items = P.items()
for model, name in (("4b", "4B"), ("0.6b", "0.6B")):
    tk = Tokens(model)
    budgets = [P.passage_budget(tk, model, item) for item in items]
    fits = [P.clauses_that_fit(item, tk, P.prompt_room(model)) for item in items]
    ranked = [len(P.ranked(item)) for item in items]
    print(f"{name} recording window, tokens: {P.windows()[model]:,}")
    print(f"{name} passage budget, tokens: {min(budgets):,} to {max(budgets):,}")
    print(f"{name} top-ranked clauses that fit, per item: {min(fits)} to {max(fits)} (of {min(ranked)} to {max(ranked)} ranked)")
    assert max(budgets) < P.windows()[model]
