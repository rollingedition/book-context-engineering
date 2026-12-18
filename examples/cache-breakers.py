"""Four edits to one tool request in the stable-first layout: a timestamp near the top, a traveller ID near the top, the
tool list reordered, and one tool removed. Each prints the prefix it still reuses; the removal's first differing token
is where the tool sat in the list, the rule chapter 6 stated (P6-1), measured here on this request."""
import json

from lib import cache, context, tokens, tools  # lib first: threads and seeds are fixed before any library loads

tk = tokens.Tokens("4b")
item = tools.dev_items()[0]
names = tools.allowed_names(item, tools.tool_names(24))  # the request's six tools, in list order
listed = [tools.catalogue()[n] for n in names]
parts = cache.tool_parts(item)
base = cache.layout_ids(tk, parts, "stable-first")
# The tool block begins where the prompt stops matching a prompt with no tools: the position a removal can first change.
tool_start = cache.lcp(base, cache.layout_ids(tk, {**parts, "tools": ""}, "stable-first"))
traveller = json.loads((context.DATA / "conversations" / "history.jsonl").read_text(encoding="utf-8").splitlines()[0])
variants = {
    "timestamp at the top": {**parts, "instruction": "Current time: 2026-12-18 09:14\n" + parts["instruction"]},
    "traveller identifier at the top": {**parts, "instruction": f"Traveller: {traveller['traveller_id']}\n" + parts["instruction"]},
    "tools reordered": {**parts, "tools": cache.tools_text(listed[::-1])},
    "one tool removed": {**parts, "tools": cache.tools_text(listed[:3] + listed[4:])},
}
print(f"unedited call, prompt tokens: {len(base):,}")
print(f"tool block starts at token: {tool_start:,}")
reused_by_label = {}
for label, variant in variants.items():
    ids = cache.layout_ids(tk, variant, "stable-first")
    reused_by_label[label] = cache.lcp(base, ids)  # the prefix the edited call still shares with the unedited one
    print(f"{label}, tokens reused: {reused_by_label[label]:,}")
removed = reused_by_label["one tool removed"]
print(f"tool removed: {listed[3]['name']} (fourth of {len(listed)})")
print(f"tokens into the tool list where the removal's change starts: {removed - tool_start:,}")
print(f"tokens evaluated again after the removal: {len(base) - removed:,}")
assert reused_by_label["timestamp at the top"] < 16 and reused_by_label["traveller identifier at the top"] < 16
