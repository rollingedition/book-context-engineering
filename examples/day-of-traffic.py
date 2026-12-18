"""A day of about 500 generated calls, in time order. The day is drawn from the case's own items: single policy questions
and tool requests, one call in five a tool request, items drawn with replacement, times uniform over 24 hours. It is the
whole generated set, not a sample, so it carries no interval. Three figures per layout: the reused share on the book's
runtime (the common prefix with the call before); each vendor's rule on the same prompts (at most that much, after its
minimum and lifetime); and the Anthropic input cost at its multipliers, where 1.000 is no cache."""
from lib import cache, tokens  # lib first: threads and seeds are fixed before any library loads
from lib.figures import ACCENT, MUTED, new_figure, save

import numpy as np  # noqa: E402  (after lib, which fixes threads first)

tk = tokens.Tokens("4b")
calls = cache.day()
kinds = [c["kind"] for c in calls]
print(f"calls in the day: {len(calls)}")
print(f"policy questions in the day: {kinds.count('policy')}")
print(f"tool requests in the day: {kinds.count('tool')}")
prompts = {layout: [cache.layout_ids(tk, cache.call_parts(c), layout) for c in calls] for layout in cache.LAYOUTS}
reused = {layout: np.array(cache.reuse_series(prompts[layout])) for layout in cache.LAYOUTS}
size = {layout: np.array([len(p) for p in prompts[layout]]) for layout in cache.LAYOUTS}
for layout in cache.LAYOUTS:
    for label, value in (("prompt tokens", size[layout].sum()), ("reused tokens", reused[layout].sum()),
                         ("reused share", reused[layout].sum() / size[layout].sum())):
        print(f"{layout}, {label}: {value:.3f}" if label == "reused share" else f"{layout}, {label}: {value:,}")
print(f"largest prompt in the day, either layout: {max(max(s) for s in size.values()):,} tokens")
assert reused["stable-first"].sum() > reused["changing-first"].sum(), "stable-first should reuse more across the day"

gap_s = cache.gaps(calls)
print(f"gaps longer than five minutes: {sum(g > 300 for g in gap_s)} of {len(gap_s) - 1} gaps")
for name, minimum, lifetime, read, write, source in cache.REUSE_RULES:
    for layout in cache.LAYOUTS:
        r = np.array(cache.vendor_reuse(prompts[layout], gap_s, minimum, lifetime))
        if read is not None:  # Anthropic only: the book prices no OpenAI or Google cost
            cost = sum(cache.token_equivalent(int(x), int(n), read, write) * n for x, n in zip(r, size[layout])) \
                / size[layout].sum()
            print(f"{name}, {layout} input cost (no cache is one): {cost:.3f}")
        print(f"{name}, {layout} reused share at most: {r.sum() / size[layout].sum():.3f}")

# The reused share so far at three call numbers (k calls, so index k - 1 is the k-th call), read off the figure.
for k, word in ((100, "one hundred"), (250, "two hundred and fifty"), (500, "five hundred")):
    for layout in cache.LAYOUTS:
        share = np.cumsum(reused[layout])[k - 1] / np.cumsum(size[layout])[k - 1]  # index k - 1 is call k, counted from zero
        print(f"{layout} share so far after {word} calls: {share:.3f}")

# The figure: the reused share so far, call by call. Solid line: stable-first; dashed: changing-first.
fig, ax = new_figure()
n = np.arange(1, len(calls) + 1)
for layout, colour, style in (("changing-first", MUTED, "--"), ("stable-first", ACCENT, "-")):
    ax.plot(n, np.cumsum(reused[layout]) / np.cumsum(size[layout]), color=colour, linestyle=style, label=layout)
ax.set_xlabel("call number in the day")
ax.set_ylabel("reused share so far")
ax.legend(frameon=False)
save(fig, "reused-share-by-layout")
