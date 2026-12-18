"""What a tool definition costs: the station directory and the tool rule with no tools, then each case list of 6, 12,
24 and 48 tools, in the prompts every arm of chapter 6 uses (20 dev items). Token counts only; no model runs. The
6- and 12-tool lines price the case's fixed lists; the arms' own per-item lists are priced in choice-against-count."""
from lib import tools                                  # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

CEILING = 4096                                         # the prompt ceiling this book sets for the 4B (chapter 2)
tk = Tokens("4b")
its = tools.items()
base = [tk.count_chat(tools.messages(i, [])) for i in its]
per_tool = [tk.count(tools.context.tool_line(t)) for t in tools.tool_list(48)]
print(f"station directory and tool rule, no tools: {sum(base) // len(base):,} tokens (mean on {len(its)} dev items)")
print(f"one tool definition, mean over the 48 tools: {sum(per_tool) / len(per_tool):.1f} tokens "
      f"(smallest {min(per_tool)}, largest {max(per_tool)})")
print(f"station directory alone: {tk.count(tools.directory()):,} tokens")
print(f"dev items whose needed tool takes a station ID: {sum(tools.takes_station(i) for i in its)} of {len(its)}")
for n in tools.LIST_SIZES:
    sizes = [tk.count_chat(tools.messages(i, tools.tool_list(n))) for i in its]
    print(f"{n} tools, mean prompt: {sum(sizes) // len(sizes):,} tokens (largest {max(sizes):,}; "
          f"{tools.N_ITEMS} dev items, 4B tokenizer)")
    if n in (6, 24):
        assert max(sizes) <= CEILING, f"a {n}-tool prompt is over the {CEILING:,}-token prompt ceiling"
print(f"prompt ceiling this book sets for the 4B: {CEILING:,} tokens (a book limit, not the model's)")
