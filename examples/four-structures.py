"""The same rules written as prose, as XML tags and as JSON: each structure's prompt size, the 0.6B's form errors, and the
4B's accuracy on prose against JSON, with its paired interval, on the same 20 dev items. The 0.6B is under the accuracy
floor, so its replies give form and size only; XML is not run on the 4B (the adapter comparison is chapter 10's)."""
from lib import instructions, stats   # lib first: threads and seeds are fixed before any library loads

CH, EX = instructions.CHAPTER, "four-structures"
items = instructions.items()

for name in ("prose", "xml", "json"):
    text = instructions.ARMS_06B[name]
    replies = instructions.recorded_replies("instructions-0-6b", "0.6b", text, items)
    counts = instructions.form_counts(items, replies)
    print(f"prompt tokens, {name}, mean on the 0.6B tokenizer: {instructions.mean_prompt_tokens('0.6b', text, items):.0f}")
    print(f"recorded 0.6B, {name}, tool-call replies, out of {len(items)}: {counts['tool_call']}")
    print(f"recorded 0.6B, {name}, declines, out of {len(items)}: {counts['declined']}")

prose = instructions.arm_scores("instructions-4b", "4b", instructions.ARMS_4B["prose"], items)["correct"]
as_json = instructions.arm_scores("instructions-4b", "4b", instructions.ARMS_4B["json"], items)["correct"]
rate, lo, hi = stats.rate_interval(prose, f"{CH}/{EX}/prose-accuracy")
print("recorded 4B, prose, accuracy:", stats.fmt_rate(rate, lo, hi, len(items), "recorded 4B", "dev"))
rate, lo, hi = stats.rate_interval(as_json, f"{CH}/{EX}/json-accuracy")
print("recorded 4B, JSON, accuracy:", stats.fmt_rate(rate, lo, hi, len(items), "recorded 4B", "dev"))
diff, lo, hi = stats.paired_difference(as_json, prose, f"{CH}/{EX}/json-minus-prose")   # variant minus baseline (prose)
print("recorded 4B, JSON minus prose, paired:", stats.fmt_diff(diff, lo, hi, len(items), "recorded 4B", "dev"))
