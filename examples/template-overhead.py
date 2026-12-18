"""What the Qwen3 chat template adds around the content: a fixed amount for the chat, a few tokens for each message, a
few for the reply's opening, and a block for each tool offered. Each figure is a difference between two counts of the
same template, so the template's own tokens are what it prints."""
import json

from lib import budget, context, tokens         # lib first: threads and seeds are fixed before any library loads

tk = tokens.Tokens("4b")                        # the 4B's template has no thinking mode, so nothing is added for it

# A system and a user message with no content: the fixed cost of the chat. Each further message adds the same again.
pair = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
print("empty system and user pair, tokens:", tk.count_chat(pair))
print("one more message, tokens:", tk.count_chat(pair + [{"role": "assistant", "content": ""}]) - tk.count_chat(pair))
print("reply opening, tokens:", tk.count("<|im_start|>assistant\n"))
assert tk.render(pair).endswith("<|im_start|>assistant\n")   # a yes or no is asserted, not printed (W-61)

# The twelve tools v0 offers. Through the template's tool argument they cost a block, split into a fixed part and a
# marginal cost per tool; v0 instead writes each tool into its system message as one JSON line, which is what every call
# pays (the tokens chapter 1 counted). Compact JSON would be cheaper, and v0 does not use it.
tools = context.load_tools()
block, fixed, marginal = budget.template_tools_cost(tk, tools)
print("tools offered:", len(tools))
print("tools block through the template's tool argument, tokens:", f"{block:,}")
print("  fixed part of the block, tokens:", f"{fixed:,.0f}")
print("  marginal per tool, tools 2 to 12, tokens:", f"{marginal:,.1f}")
v0_total = tk.count("\n".join(context.tool_line(t) for t in tools))
print("tools as v0 writes them, tokens:", f"{v0_total:,}")
print("  per tool on average, tokens:", f"{v0_total // len(tools):,}")
compact = [tk.count(json.dumps(f["function"], separators=(",", ":"), sort_keys=True)) for f in budget.tool_functions(tools)]
print("compact JSON per tool on average, tokens:", f"{sum(compact) // len(compact):,}")

# The 0.6B renders with thinking off, which adds an empty thinking block to every prompt: said here once.
hello = [{"role": "user", "content": "hi"}]
small = tokens.Tokens("0.6b")
print("0.6B thinking off, extra tokens per prompt:", small.count_chat(hello) - small.count_chat(hello, enable_thinking=None))
