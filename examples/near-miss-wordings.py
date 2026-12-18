"""Two wordings of the same request, each offered with one near-miss partner of the right tool (a two-tool list). The
partner is the first of the item's near-miss partners in sorted order. Items with no partner are left out and counted."""
from lib import context, tools                          # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

EX = "near-miss-wordings"
tk = Tokens("0.6b")
its = [i for i in tools.items() if tools.near_misses(i["tool"])]
print(f"items with a near-miss partner: {len(its)} of {len(tools.items())} (the other items are left out)")
cat = {t["name"]: t for t in tools.tool_list(48)}


def pair(i: dict) -> list[dict]:
    partner = sorted(tools.near_misses(i["tool"]))[0]
    return [cat[n] for n in sorted({i["tool"], partner}, key=lambda n: tools.tool_names(48).index(n))]


def cases(second: bool) -> list[tuple]:
    out = []
    for i in its:
        text = tools.second_wording(i) if second else None
        out.append((i, tools.messages(i, pair(i), text), [t["name"] for t in pair(i)], None))
    return out


same = sum(tools.second_wording(i) == context.question_of(i) for i in its)
print(f"wording 2 identical to wording 1: {same} of {len(its)} items")
first = tools.run_arm("tools-0-6b", tk, cases(False))
second = tools.run_arm("tools-0-6b", tk, cases(True))
tool_ok = not tools.below_floor(tools.tool_correct(first))
args_ok = not tools.below_floor(tools.args_correct(first))
tools.print_arm(EX, "wording 1 (the request as drawn)", "recorded 0.6B", first, tool_ok, args_ok)
tools.print_arm(EX, "wording 2 (same arguments, another frame)", "recorded 0.6B", second, tool_ok, args_ok)
if tool_ok and args_ok:
    tools.print_diff(EX, "wording 2", second, first, "recorded 0.6B")
