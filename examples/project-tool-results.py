"""A journey search's result, in full or projected to the fields the next step needs (the options' times, changes and
fare classes), then a request to book one option: the 0.6B's book_ticket arguments, on the same 20 dev items."""
from lib import tools                                   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

EX, its = "project-tool-results", tools.items()
tk = Tokens("0.6b")
six = tools.tool_list(6)
names = tools.tool_names(6)
gold = [{"item_id": i["item_id"], "tool": "book_ticket", "arguments": tools.journey_scenario(i)["arguments"]}
        for i in its]


def cases(form: str) -> list[tuple]:
    return [(g, tools.journey_messages(tools.journey_scenario(i), six, form), names, None)
            for i, g in zip(its, gold)]


full = tools.run_arm("tools-0-6b", tk, cases("full"))
projected = tools.run_arm("tools-0-6b", tk, cases("projected"))
tool_ok = not tools.below_floor(tools.tool_correct(full))
args_ok = not tools.below_floor(tools.args_correct(full))
tools.print_arm(EX, "full result", "recorded 0.6B", full, tool_ok, args_ok)
tools.print_arm(EX, "projected result", "recorded 0.6B", projected, tool_ok, args_ok)
if tool_ok and args_ok:
    tools.print_diff(EX, "projected", projected, full, "recorded 0.6B")
for form in ("full", "projected"):
    mean, largest = tools.mean_prompt(tk, cases(form))
    print(f"{form} result, mean prompt: {mean:,} tokens (largest {largest:,})")
