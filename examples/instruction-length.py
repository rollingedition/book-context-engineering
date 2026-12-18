"""The same rules written short, at the chapter 3 length, and long, on the 0.6B: the prompt's size in tokens and the form
errors its replies make, on the same 20 dev items. The 0.6B is under the accuracy floor, so the example counts form and
size and compares no accuracy."""
from lib import instructions   # lib first: threads and seeds are fixed before any library loads

items = instructions.items()
LENGTHS = (("short", "short"), ("chapter 3 length", "prose"), ("long", "long"))

for length, arm in LENGTHS:
    text = instructions.ARMS_06B[arm]
    replies = instructions.recorded_replies("instructions-0-6b", "0.6b", text, items)
    counts = instructions.form_counts(items, replies)
    print(f"prompt tokens, {length}, mean on the 0.6B tokenizer: {instructions.mean_prompt_tokens('0.6b', text, items):.0f}")
    print(f"recorded 0.6B, {length}, tool-call replies, out of {len(items)}: {counts['tool_call']}")
    print(f"recorded 0.6B, {length}, declines, out of {len(items)}: {counts['declined']}")
