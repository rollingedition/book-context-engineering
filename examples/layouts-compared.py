"""The first ten calls of the day in both layouts, with the tokens each call reuses from the call before. Stable-first
reuses more, because the parts that stay the same come before the per-request parts; the counts are exact token counts.
The two labelled lines at the end are the two kinds of break the chapter names: a policy call followed by a tool request
(the instruction changes), and a tool request followed by a tool request (the tool list changes)."""
from lib import cache, tokens  # lib first: threads and seeds are fixed before any library loads

tk = tokens.Tokens("4b")
calls = cache.day()[:10]  # the first ten calls of the day, in time order: a short run of consecutive calls
prompts = {layout: [cache.layout_ids(tk, cache.call_parts(c), layout) for c in calls] for layout in cache.LAYOUTS}
reused = {layout: cache.reuse_series(prompts[layout]) for layout in cache.LAYOUTS}
for i, c in enumerate(calls):
    print(f"call {i + 1} at {cache.clock(c['at'])} ({c['kind']}): reused changing-first {reused['changing-first'][i]:,}, "
          f"stable-first {reused['stable-first'][i]:,} tokens")
# Indices count from zero: index i is call i + 1, and the switch is found by its later call.
switch = next(i for i in range(1, len(calls)) if calls[i - 1]["kind"] == "policy" and calls[i]["kind"] == "tool")  # i - 1 is the call before, counted from zero
tool_pair = next(i for i in range(1, len(calls)) if calls[i - 1]["kind"] == calls[i]["kind"] == "tool")  # i - 1 is the call before
print(f"stable-first, policy call then tool request: {reused['stable-first'][switch]:,} tokens")
print(f"stable-first, tool request then tool request: {reused['stable-first'][tool_pair]:,} tokens")
for layout in cache.LAYOUTS:
    print(f"{layout}, ten calls: reused {sum(reused[layout]):,} of {sum(len(p) for p in prompts[layout]):,} prompt tokens")
assert sum(reused["stable-first"]) > sum(reused["changing-first"]), "stable-first should reuse more on this run"
