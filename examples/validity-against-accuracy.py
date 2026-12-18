"""The 4B's accuracy under each format on the same 20 dev items, scored by the normalised match on the parsed value. An
invalid reply scores wrong. Differences are paired against free text. The memo expects no difference at n = 20: a
difference whose interval includes zero is printed as no difference this run can detect."""
from lib import formats, stats   # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay

LABEL = "ask-for-structured-output/validity-against-accuracy"
items = formats.items()
n = len(items)
four = Replay(name="formats-4b")
correct = {}
for setting in ("free", "json", "grammar"):
    values = [formats.parse(setting, reply) for reply in formats.recorded(four, "4b", setting, items)]
    correct[setting] = [int(v is not None and formats.normalised_match(item["answer"], v, item["answer_type"]))
                        for item, v in zip(items, values)]
    rate, lo, hi = stats.rate_interval(correct[setting], f"{LABEL}/rate-{setting}")
    print(f"accuracy, {setting}:", stats.fmt_rate(rate, lo, hi, n, "recorded 4B", "dev, 20 items"))
for setting in ("json", "grammar"):
    diff, lo, hi = stats.paired_difference(correct[setting], correct["free"], f"{LABEL}/diff-{setting}")
    print(f"accuracy, {setting} minus free text:", stats.fmt_diff(diff, lo, hi, n, "recorded 4B", "dev, 20 items"))
