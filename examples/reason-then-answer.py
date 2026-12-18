"""The 0.6B's validity with the reasoning field first against the answer field first, on the same 20 dev items, and what
the reasoning costs in output tokens. The result is a form count only: this example makes no accuracy claim for the
0.6B, whose floor rule is in chapter 3."""
import json
from collections import Counter

from lib import formats, stats   # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.tokens import Tokens

LABEL = "ask-for-structured-output/reason-then-answer"
items = formats.items()
n = len(items)
replay, tk = Replay(name="formats-0-6b"), Tokens("0.6b")


def number_answer(reply: str) -> bool:
    """True when the reply is a JSON object whose answer holds a number (an int or a float, not a bool)."""
    try:
        value = json.loads(reply.strip())
    except ValueError:
        return False
    answer = value.get("answer") if isinstance(value, dict) else None
    return isinstance(answer, (int, float)) and not isinstance(answer, bool)


invalid = {}
for setting in ("reason-first", "answer-first"):
    replies = formats.recorded(replay, "0.6b", setting, items)
    counts = formats.form_counts(setting, replies, formats.recorded_finishes(replay, "0.6b", setting, items))
    print(f"{setting}, invalid replies: {counts['invalid']} of {n} (cut off {counts['cut_off']}; "
          f"stopped at the limit but valid {counts['cut_off_valid']}; recorded 0.6B; dev, 20 items)")
    print(f"{setting}, output tokens, mean: {round(sum(tk.count(r) for r in replies) / n):,}")
    invalid[setting] = [formats.parse(setting, r) is None for r in replies]
    numbers = sum(1 for r, bad in zip(replies, invalid[setting]) if bad and number_answer(r))
    print(f"{setting}, invalid replies whose answer is a number (int or float): {numbers} of {counts['invalid']}")
    reasons = Counter(formats.invalid_reason(setting, r) for r, bad in zip(replies, invalid[setting]) if bad)
    for reason, count in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{setting}, invalid because {reason}: {count} of {n}")

diff, lo, hi = stats.paired_difference(invalid["answer-first"], invalid["reason-first"], f"{LABEL}/invalid, answer-first minus reason-first")
print("invalid rate, answer-first minus reason-first, 0.6B: " + stats.fmt_diff(diff, lo, hi, n, "recorded 0.6B", "dev, 20 items"))
