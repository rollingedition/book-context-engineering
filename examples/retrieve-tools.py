"""Retrieving tools: all 48 tools against the top k by BM25 over names and descriptions, on the same 20 dev items, for
the 0.6B. k is the smallest whose recall of the right tool reaches the bar, chosen on these items and printed."""
from lib import tools                                   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

EX, its = "retrieve-tools", tools.items()
tk = Tokens("0.6b")
pool = tools.tool_list(48)
index = tools.bm25_index(pool)
table = tools.recall_table(its, pool)
k = tools.chosen_k(table)
for n, value in table.items():
    if n <= 8:
        print(f"recall of the right tool in the top {n}: {value:.3f} (n = {len(its)} dev items)")
print(f"k = {k}: the smallest with recall at least {tools.RETRIEVE_RECALL}, chosen on these items")
missed = len(its) - round(table[k] * len(its))
print(f"top {k} by BM25, items where the needed tool is missed: {missed} of {len(its)}")


def cases(top: bool) -> list[tuple]:
    out = []
    for i in its:
        picked = tools.top_k(index, pool, i["request"], k) if top else pool
        out.append((i, tools.messages(i, picked), [t["name"] for t in picked], None))
    return out


everything = tools.run_arm("tools-0-6b", tk, cases(False))
retrieved = tools.run_arm("tools-0-6b", tk, cases(True))
tool_ok = not tools.below_floor(tools.tool_correct(everything))
args_ok = not tools.below_floor(tools.args_correct(everything))
for label, arm in (("all 48 tools", everything), (f"top {k} by BM25", retrieved)):
    tools.print_arm(EX, label, "recorded 0.6B", arm, tool_ok, args_ok)
if tool_ok and args_ok:
    tools.print_diff(EX, f"top {k}", retrieved, everything, "recorded 0.6B")
for label, arm_cases in (("all 48 tools", cases(False)), (f"top {k} by BM25", cases(True))):
    mean, largest = tools.mean_prompt(tk, arm_cases)
    print(f"{label}, mean prompt: {mean:,} tokens (largest {largest:,})")
