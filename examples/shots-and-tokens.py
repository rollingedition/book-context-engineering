"""What each shot adds to the prompt on both models, counted from the same prompts the shots queues hold. The 0-to-3 shot
figure is the like-for-like comparison: the same three shots on both models. The 0-to-8 figure is the 0.6B's alone, and
it is higher because shots 4 to 8 are longer. The 4B's largest prompt stays under 4,096. No model runs."""
from lib import shotsweep                                # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

index = shotsweep.build_index()
items25 = shotsweep.policy_items_25()
items4 = shotsweep.items_4b(items25)


def counts(tk, items, arms):
    """Prompt tokens for every item at every arm: {shots: [tokens per item]}."""
    return {k: [shotsweep.prompt_tokens(tk, item, index, shotsweep.demonstrations(k)) for item in items]
            for k in arms}


small = counts(Tokens("0.6b"), items25, shotsweep.ARMS_06)
for k in shotsweep.ARMS_06:
    row = small[k]
    print(f"0.6B, {k} shots, prompt tokens, all {len(row)} items, total: {sum(row):,}")
    print(f"0.6B, {k} shots, prompt tokens, mean per item: {sum(row) / len(row):,.0f}")
print(f"0.6B, tokens each shot adds (0 to 3 shots, mean per item): "
      f"{(sum(small[3]) - sum(small[0])) / (3 * len(items25)):,.0f}")
print(f"0.6B, tokens each shot adds (0 to 8 shots, mean per item): "
      f"{(sum(small[8]) - sum(small[0])) / (8 * len(items25)):,.0f}")

large = counts(Tokens("4b"), items4, shotsweep.ARMS_4B)
for k in shotsweep.ARMS_4B:
    row = large[k]
    print(f"4B, {k} shots, prompt tokens, {len(row)} items, total: {sum(row):,}")
print(f"4B, tokens each shot adds (0 to 3 shots, mean per item): "
      f"{(sum(large[3]) - sum(large[0])) / (3 * len(items4)):,.0f}")
largest = max(max(row) for row in large.values())
print(f"4B, largest prompt in either arm, tokens: {largest:,}")
assert largest <= 4096, "a 4B prompt over 4,096 tokens: the sweep is out of its budget"
