"""The 4B's replies to 20 of the 25 dev policy items with no shots and with three shots, the same three the 0.6B's floor
probe used: accuracy, declines and false declines, each arm, and three shots minus no shots as a paired difference.
The replies are recorded (shots-4b); the intervals are over items, and the differences are paired on the 20."""
from lib import instructions, shotsweep, stats                         # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

LABEL = "choose-the-examples/shots-accuracy-4b"          # one label per figure: each draws from its own generator
index = shotsweep.build_index()
items = shotsweep.items_4b(shotsweep.policy_items_25())
tk = Tokens("4b")
n = len(items)

replies, correct, declined, false_flags, answerable = {}, {}, {}, {}, {}
for k in shotsweep.ARMS_4B:
    shot_items = shotsweep.demonstrations(k)
    replies[k] = [shotsweep.recorded_reply(shotsweep.SHOTS_4B, tk, item, index, shot_items) for item in items]
    correct[k] = shotsweep.correct_flags(items, replies[k])
    declined[k], false_flags[k], answerable[k] = shotsweep.decline_flags(items, replies[k])
has_answer = [i for i, a in enumerate(answerable[0]) if a]   # the false-decline denominator: items with an answer
unanswerable = [i for i in range(n) if i not in has_answer]
print(f"unanswerable items, of {n}: {len(unanswerable)}")
print(f"unanswerable items, distinct underlying questions: {instructions.distinct_questions([items[i] for i in unanswerable])}")

for k in shotsweep.ARMS_4B:
    rate, lo, hi = stats.rate_interval(correct[k], f"{LABEL}/accuracy-{k}-shots")
    print(f"accuracy, {k} shots:", stats.fmt_rate(rate, lo, hi, n, "recorded 4B", "dev"))
diff, lo, hi = stats.paired_difference(correct[3], correct[0], f"{LABEL}/accuracy-difference")
print("accuracy, 3 shots minus 0 shots, paired:", stats.fmt_diff(diff, lo, hi, n, "recorded 4B", "dev"))

for k in shotsweep.ARMS_4B:
    print(f"declined, {k} shots, count of {n}: {sum(declined[k])}")
    print(f"declined on unanswerable items, {k} shots, count of {len(unanswerable)}: "
          f"{sum(declined[k][i] for i in unanswerable)}")
    answered = [false_flags[k][i] for i in has_answer]
    print(f"false declines, {k} shots, count of {len(has_answer)}: {sum(answered)}")
    rate, lo, hi = stats.rate_interval(answered, f"{LABEL}/false-decline-{k}-shots")
    print(f"false declines, {k} shots:", stats.fmt_rate(rate, lo, hi, len(has_answer), "recorded 4B", "dev"))
diff, lo, hi = stats.paired_difference([false_flags[3][i] for i in has_answer],
                                       [false_flags[0][i] for i in has_answer], f"{LABEL}/false-decline-difference")
print("false declines, 3 shots minus 0 shots, paired:",
      stats.fmt_diff(diff, lo, hi, len(has_answer), "recorded 4B", "dev"))

largest = max(len(tk.encode_chat(shotsweep.messages(item, index, shotsweep.demonstrations(k)))) for k in
              shotsweep.ARMS_4B for item in items)
print(f"4B, largest prompt in either arm, tokens: {largest:,}")
assert largest <= 4096, "a 4B prompt over 4,096 tokens: the sweep is out of its budget"
