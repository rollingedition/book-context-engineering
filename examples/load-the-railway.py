"""The railway case as the book ships it: how many tariff clauses there are, how long each tariff text is in tokens, how
many tools the v0 list offers, and how many task items of each kind fall in each split. Every later example draws from
these, so the counts come first."""
from lib import context                         # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

SPLITS = ("dev", "held-out", "train")
KINDS = ("policy", "tools", "history", "memory")

clauses = context.load_clauses()
tok = Tokens("4b")  # the 4B's tokenizer: the same counts the recorded 4B was given
print("tariff clause records, both versions:", len(clauses))
for version in sorted({c["version"] for c in clauses}):
    print(f"clause records in {version}:", sum(c["version"] == version for c in clauses))
print("distinct clause IDs:", len({c["id"] for c in clauses}))
print("parts:", len({c["part"] for c in clauses}))
for version in sorted({c["version"] for c in clauses}):
    # The tariff as text, the way the prompt holds it; a token is what the tokenizer counts, not a word.
    text = (context.DATA / "tariff" / f"{version}.txt").read_text(encoding="utf-8")
    print(f"tokens in the {version} tariff text:", f"{tok.count(text):,}")
print("tools in the v0 list:", len(context.load_tools()))
for kind in KINDS:
    counts = {split: len(context.load_items(kind, split=split)) for split in SPLITS}
    print(f"{kind} items, dev {counts['dev']}, held-out {counts['held-out']}, train {counts['train']}")
