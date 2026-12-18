"""Masking or removing a tool, for the 0.6B on the same 20 dev items: the 24-tool list free; the same list masked by a
grammar that restricts the tool name to the item's allowed names (five others and the right tool); and the allowed
names alone (removed). A grammar also forces every reply to be a tool call, so the masked replies are counted as parsed.
Removing changes the prompt from the removed tool's place onward, so the first differing token is printed."""
from lib import tools                                   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

EX, its = "mask-or-remove", tools.items()
tk = Tokens("0.6b")
cat = {t["name"]: t for t in tools.tool_list(48)}
pool24 = tools.tool_names(24)
free, masked, removed, starts = [], [], [], []
for i in its:
    allowed = tools.allowed_names(i, pool24)
    full = tools.messages(i, tools.tool_list(24))
    gone = tools.messages(i, [cat[n] for n in allowed])
    free.append((i, full, pool24, None))
    masked.append((i, full, allowed, tools.name_grammar(allowed)))
    removed.append((i, gone, allowed, None))
    position, _ = tools.first_difference(tk.encode_chat(full), tk.encode_chat(gone))
    starts.append(position)
arms = {"free": tools.run_arm("tools-0-6b", tk, free), "masked": tools.run_arm("tools-0-6b", tk, masked),
        "removed": tools.run_arm("tools-0-6b", tk, removed)}
base = arms["free"]
tool_ok = not tools.below_floor(tools.tool_correct(base))
args_ok = not tools.below_floor(tools.args_correct(base))
for label, arm in arms.items():
    tools.print_arm(EX, label, "recorded 0.6B", arm, tool_ok, args_ok)
for label in ("masked", "removed"):
    if tool_ok and args_ok:
        tools.print_diff(EX, label, arms[label], base, "recorded 0.6B")
parsed = sum(tools.parse_pick(r)[0] is not None for r in arms["masked"]["replies"])
print(f"masked replies that parse as a tool call: {parsed} of {len(its)}")
full_mean, full_largest = tools.mean_prompt(tk, free)
gone_sizes = [tk.count_chat(c[1]) for c in removed]
print(f"full prompt, 24 tools, free and masked: {full_mean:,} tokens on average (largest {full_largest:,})")
print(f"removed prompt, six allowed names: {min(gone_sizes):,} to {max(gone_sizes):,} tokens")
print(f"removed prompt, first differing token: {min(starts):,} to {max(starts):,}")
