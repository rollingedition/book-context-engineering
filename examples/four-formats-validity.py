"""Validity of each format's replies: the 0.6B on all four formats, the 4B on three, on the same 20 dev items. Validity is
a form count, not an accuracy: a reply is invalid when its format does not parse. A reply that stopped at the token limit
is counted as cut off in any format, from the recorded finish_reason; a cut-off reply is invalid unless its format still
parses it. The 0.6B's JSON and grammar arms are compared as paired invalid rates. The grammar arm must have no invalid
reply except a cut-off one, so that is asserted rather than printed as a result."""
from lib import formats, score, stats   # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay

LABEL = "ask-for-structured-output/four-formats-validity"
items = formats.items()
n = len(items)
small, four = Replay(name="formats-0-6b"), Replay(name="formats-4b")
invalid, json_replies = {}, []
for setting in ("free", "json", "grammar", "xml"):
    replies = formats.recorded(small, "0.6b", setting, items)
    counts = formats.form_counts(setting, replies, formats.recorded_finishes(small, "0.6b", setting, items))
    print(f"0.6B, {setting}: invalid replies {counts['invalid']} of {n} (cut off {counts['cut_off']}; "
          f"stopped at the limit but valid {counts['cut_off_valid']}; recorded 0.6B; dev, 20 items)")
    invalid[setting] = [formats.parse(setting, reply) is None for reply in replies]
    if setting == "json":
        json_replies = replies

# The 0.6B's unconstrained JSON arm against its grammar arm, on the same items: each arm's invalid rate, then the difference.
for setting in ("json", "grammar"):
    rate, lo, hi = stats.rate_interval(invalid[setting], f"{LABEL}/0.6B {setting}, invalid rate")
    print(f"0.6B, {setting}, invalid rate: " + stats.fmt_rate(rate, lo, hi, n, "recorded 0.6B", "dev, 20 items"))
diff, lo, hi = stats.paired_difference(invalid["json"], invalid["grammar"], f"{LABEL}/0.6B json minus grammar")
print("0.6B, invalid rate, JSON minus grammar: " + stats.fmt_diff(diff, lo, hi, n, "recorded 0.6B", "dev, 20 items"))

# The first invalid 0.6B JSON reply: its item, how many keys it holds against the schema's one, and the reason the
# check gives. The reply itself is printed last, as it was recorded, for the reader to see.
if True in invalid["json"]:
    first = invalid["json"].index(True)
    bad = json_replies[first]
    obj = score.parse_call(bad)          # the first JSON object in the reply, or None
    keys = len(obj) if obj else 0
    print(f"0.6B, json, first invalid reply: {items[first]['item_id']}, an object with {keys} distinct keys where the "
          f"schema allows 1; invalid because {formats.invalid_reason('json', bad)}")
    print("0.6B, json, first invalid reply, as recorded:")
    print(bad)

for setting in ("free", "json", "grammar"):
    replies = formats.recorded(four, "4b", setting, items)
    counts = formats.form_counts(setting, replies, formats.recorded_finishes(four, "4b", setting, items))
    print(f"4B, {setting}: invalid replies {counts['invalid']} of {n} (cut off {counts['cut_off']}; "
          f"stopped at the limit but valid {counts['cut_off_valid']}; recorded 4B; dev, 20 items)")
    if setting == "grammar":
        # A constrained reply parses by construction; only a reply cut off at the token limit can fail to parse.
        assert counts["invalid"] == counts["cut_off"], "a grammar reply that finished did not parse"
