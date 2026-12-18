"""A rough view of chapter 1's token bill and accuracy in one figure: where v0's tokens go, on average over the 40 dev
pilot items, beside how often the recorded 4B was right by kind. The bill is counted here; the accuracy is read from the
same replay as score-v0-recorded. Prints the part that takes the most tokens."""
import statistics

from lib import pilot, score                   # lib first: threads and seeds are fixed before any library loads
from lib.figures import ACCENT, INK, MUTED, RULE, new_figure, save
from lib.tokens import Tokens

PARTS = ["instructions", "clauses", "tools", "conversation", "question", "template and joins"]
KINDS = ("policy", "tools", "history")

tok = Tokens("4b")
items = pilot.pilot_items()
bills = [pilot.token_bill(item, tok) for item in items]
means = {name: statistics.fmean(b[name] for b in bills) for name in PARTS}
for name in PARTS:
    print(f"mean tokens in {name}, over {len(items)} items:", f"{round(means[name]):,}")
# The conversation is empty for most items, so its mean over all of them understates it on a history item.
history = [b for item, b in zip(items, bills) if item["kind"] == "history"]
print("mean tokens in conversation, over {} history items:".format(len(history)),
      f"{round(statistics.fmean(b['conversation'] for b in history)):,}")
biggest = max(PARTS, key=lambda name: (means[name], name))
print("part with the most tokens, on average:", biggest, f"{round(means[biggest]):,}")
scores = pilot.score_pilot(items, pilot.recorded_replies(items))

# Left: one stacked bar of the mean bill. Right: accuracy by kind, from the same replay as score-v0-recorded.
fig, (bill_ax, acc_ax) = new_figure(columns=2, sharex=False)
bottom = 0.0
# lib.figures has four colours, so the last two bands are tints of two of them, with a hatch that tells them apart.
BANDS = ((MUTED, ""), (ACCENT, ""), (INK, ""), (RULE, ""), (ACCENT, "//"), (MUTED, "//"))
for name, (colour, hatch) in zip(PARTS, BANDS):
    bill_ax.bar(0, means[name], bottom=bottom, color=colour, hatch=hatch, edgecolor=INK, linewidth=0.5, label=name)
    bottom += means[name]
for position, kind in enumerate(KINDS):
    of_kind = [(item, s) for item, s in zip(items, scores) if item["kind"] == kind]
    counts = score.summarise([item for item, _ in of_kind], [s for _, s in of_kind])
    print(f"recorded 4B, v0, dev pilot, {kind}, correct out of {counts['items']}: {counts['correct']}")
    rate = counts["correct"] / counts["items"]  # each bar is labelled with its counts, since colour alone carries nothing
    acc_ax.bar(position, rate, color=ACCENT)
    acc_ax.text(position, rate, f"{counts['correct']} of {counts['items']}", ha="center", va="bottom")
bill_ax.set(ylabel="mean tokens per prompt", xticks=[])
bill_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize="small")
acc_ax.set(xticks=range(len(KINDS)), xticklabels=KINDS, ylim=(0, 1), ylabel="share correct")
save(fig, "token-bill-and-accuracy")
