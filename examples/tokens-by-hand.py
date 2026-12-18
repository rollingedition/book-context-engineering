"""A token is not a word. This splits one sentence by the rule a reader would use by hand (a space ends a word), then
shows the pinned tokenizer's own pieces for it. The traveller's ID alone takes one token per character here, because
this tokenizer splits digits one at a time. The printed counts are the ones the budget uses."""
from lib import tokens                          # lib first: threads and seeds are fixed before any library loads

TEXT = "Traveller t-00042 asks about a child under five."
tk = tokens.Tokens("4b")                        # Qwen3's tokenizer; the 0.6B uses the same one (chapter 2 checks it)

# The rule by hand: split on spaces. A word here is whatever sits between two spaces, punctuation included.
words = TEXT.split(" ")
print("words by the space rule:", len(words))
print("words:", words)

# The pinned tokenizer's pieces, each decoded back to its text. A leading space is part of the piece it belongs to.
ids = tk.encode(TEXT)
print("pinned tokens:", f"{len(ids):,}")
print("pieces:", [tk.tokenizer.decode([i]) for i in ids])
print("tokens for the ID alone:", f"{tk.count('t-00042'):,}", "for", len("t-00042"), "characters")
print("tokens per word on average:", f"{len(ids) / len(words):.2f}")
