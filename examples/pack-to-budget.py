"""What a 4,096-token budget keeps of chapter 1's v0 prompts, and what it drops, by priority: the instructions and the
question always, then the clauses in order, then the conversation from its newest turn, then the tools. Counts only; no
model runs. It packs the 40 dev pilot items with the 4B's own tokenizer and template, so each packed prompt is
counted the way the runtime counts it."""
from lib import budget, context, pilot          # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

BUDGET = 4096
tk = Tokens("4b")
items = pilot.pilot_items()
clauses, tools = context.load_clauses(), context.load_tools()

# v0 as chapter 1 builds it, unpacked: the spread the budget has to cope with.
built = {item["item_id"]: context.build(item, clauses=clauses, tools=tools) for item in items}
totals = {item_id: tk.count_chat(ctx.messages) for item_id, ctx in built.items()}
small_id, small = min(totals.items(), key=lambda pair: (pair[1], pair[0]))
large_id, large = max(totals.items(), key=lambda pair: (pair[1], pair[0]))
print("v0 prompts over the pilot, smallest:", f"{small:,}", "for", small_id)
print("v0 prompts over the pilot, largest:", f"{large:,}", "for", large_id)

packs = [budget.pack(item, tk, BUDGET, clauses=clauses, tools=tools) for item in items]
print("items packed to", f"{BUDGET:,}", "tokens:", len(packs))
print("largest packed prompt, tokens:", f"{max(p.total for p in packs):,}")
assert all(p.total <= BUDGET for p in packs), "a packed prompt is over the budget"

# What each priority kept and dropped, summed over the items. The instructions and the question are never dropped.
kept_both = sum(p.messages[0]["content"].startswith(context.INSTRUCTIONS)
                and p.messages[-1]["content"] == context.question_of(item)
                for item, p in zip(items, packs))
assert kept_both == len(packs), "the instructions or the question were dropped"
print("instructions and question kept, items:", f"{kept_both} of {len(packs)}")
for tier in budget.TIERS:
    kept = sum(p.kept[tier] for p in packs)
    dropped = sum(p.dropped[tier] for p in packs)
    print(f"{tier} kept: {kept:,} of {kept + dropped:,}")
    print(f"{tier} dropped: {dropped:,}")
print("items with no tool kept:", f"{sum(p.kept['tools'] == 0 for p in packs)} of {len(packs)}")

# Gold clauses, counted: items whose v0 prompt keeps every gold clause at its version (2 of 22 lack them); packing may drop them.
gold = [(item, built[item["item_id"]], p) for item, p in zip(items, packs)
        if context.gold_present(item, built[item["item_id"]]) is not None]
with_gold = [item for item, _, _ in gold]
v0_kept = [item for item, ctx, _ in gold if context.gold_present(item, ctx)]
packed_kept = [item for item, _, p in gold if context.gold_present(item, p)]
lost = [item["item_id"] for item, ctx, p in gold if context.gold_present(item, ctx) and not context.gold_present(item, p)]
print("items with a gold clause:", len(with_gold))
print("v0 kept the gold clause, items:", f"{len(v0_kept)} of {len(with_gold)}")
print("packed to 4,096, kept the gold clause, items:", f"{len(packed_kept)} of {len(with_gold)}")
print(f"items whose gold clause the packing dropped: {len(lost)} items ({', '.join(lost)})")
