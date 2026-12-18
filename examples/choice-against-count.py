"""Tool-selection and argument accuracy against the tool count: the 0.6B at 6, 12, 24 and 48 tools, and the 4B at 6 and
24, on the same 20 dev items. At 6 and 12 tools each item's list holds its needed tool and no near-miss partner
(lib.tools.item_tool_list); at 24 and 48 it is the case's fixed list. Wrong picks are counted by kind. The 0.6B's
accuracy is claimed only if its 6-tool baseline clears the floor on that measure; otherwise its form counts print."""
from lib import tools                                   # lib first: threads and seeds are fixed before any library loads
from lib.figures import ACCENT, MUTED, new_figure, save
from lib.stats import rate_interval
from lib.tokens import Tokens

EX, its = "choice-against-count", tools.items()
tools.coverage_lines(its)
tk6, tk4 = Tokens("0.6b"), Tokens("4b")
cases = {n: tools.item_cases(its, n) for n in tools.LIST_SIZES}
arm6 = {n: tools.run_arm("tools-0-6b", tk6, cases[n]) for n in tools.LIST_SIZES}
means = {n: tools.mean_prompt(tk6, cases[n]) for n in tools.LIST_SIZES}
base = arm6[6]
tool_ok = not tools.below_floor(tools.tool_correct(base))
args_ok = not tools.below_floor(tools.args_correct(base))
print(f"0.6B 6-tool baseline (floor {tools.ACCURACY_FLOOR:.3f}): tool selection {'clears' if tool_ok else 'is below'} "
      f"the floor; argument accuracy {'clears' if args_ok else 'is below'} the floor")
for n in tools.LIST_SIZES:
    tools.print_arm(EX, f"0.6B, {n} tools", "recorded 0.6B", arm6[n], tool_ok, args_ok)
    if n != 6 and tool_ok and args_ok:
        tools.print_diff(EX, f"0.6B, {n} tools", arm6[n], base, "recorded 0.6B")
arm4 = {n: tools.run_arm("tools-4b", tk4, tools.item_cases(its, n)) for n in (6, 24)}
for n in (6, 24):
    tools.print_arm(EX, f"4B, {n} tools", "recorded 4B", arm4[n])
tools.print_diff(EX, "4B, 24 tools", arm4[24], arm4[6], "recorded 4B")
tools.print_panel_means(means)
if tool_ok:
    fig, (top, low) = new_figure(rows=2, height=4.8)   # taller than the default: 12 px labels need the room
    accs = []
    for n in tools.LIST_SIZES:
        v, lo, hi = rate_interval(tools.tool_correct(arm6[n]), f"{tools.CHAPTER}/{EX}/accuracy-and-tokens-by-tool-count/{n}")
        accs.append((n, v, lo, hi))
    top.errorbar([a[0] for a in accs], [a[1] for a in accs],
                 yerr=[[a[1] - a[2] for a in accs], [a[3] - a[1] for a in accs]], marker="o", color=ACCENT)
    top.set_ylabel("tool selection, 0.6B", fontsize=12)
    low.plot(tools.LIST_SIZES, [means[n][0] for n in tools.LIST_SIZES], marker="o", color=MUTED)
    low.set_ylabel("mean prompt tokens", fontsize=12)
    low.set_xlabel("tools offered", fontsize=12)
    low.set_xticks([6, 12, 24, 48]); top.tick_params(labelsize=12); low.tick_params(labelsize=12)  # ticks: 6, 12, 24, 48
    save(fig, "accuracy-and-tokens-by-tool-count")
else:
    print("figure: accuracy-and-tokens-by-tool-count dropped: the 0.6B's tool-selection baseline is below the floor")
