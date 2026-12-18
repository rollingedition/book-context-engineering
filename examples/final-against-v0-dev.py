"""The final spec against v0 on chapter 1's pilot items, dev and not held-out: the final spec's recorded replies
(final-dev-4b, the 4B) against v0's recorded replies (pilot-v0-4b, the same 4B on v0's prompts), on the items both cover.
The pilot's 5 history items are skipped: the spec's builder carries no conversation, so they have no final-spec reply.
Tokens per call for each, accuracy with its interval, and the paired difference. No model runs."""
from lib import context, pilot, optimise, replay, spec as specs, stats  # lib first: threads and seeds are fixed before any library loads
import statistics

from lib.tokens import Tokens

tk = Tokens("4b")
SPEC = specs.check(specs.load())
items_all = pilot.pilot_items()
items = [item for item in items_all if item["kind"] != "history"]
print(f"pilot items: {len(items_all)}; history items skipped (no final-spec reply exists): {len(items_all) - len(items)}")
print(f"items both cover: n = {len(items)} (policy {sum(i['kind'] == 'policy' for i in items)}, "
      f"tools {sum(i['kind'] == 'tools' for i in items)}); dev, not held-out")

final_rep = optimise.open_recording("final-dev-4b")
final_msgs = [specs.messages(SPEC, item, tool_request=item["kind"] == "tools") for item in items]
final_replies = [final_rep.answer(tk.encode(tk.render(m))) for m in final_msgs]
v0_replies = pilot.recorded_replies(items, recording="pilot-v0-4b")
final_scores, v0_scores = pilot.score_pilot(items, final_replies), pilot.score_pilot(items, v0_replies)

def tokens_line(label, counts):
    return f"{label}, tokens per call: median {statistics.median_low(counts):,}, largest {max(counts):,}"

print(tokens_line("final spec", [tk.count_chat(m) for m in final_msgs]))
print(tokens_line("v0", [tk.count_chat(context.build(item).messages) for item in items]))
final_ok = [s["correct"] for s in final_scores]
v0_ok = [s["correct"] for s in v0_scores]
rate, lo, hi = stats.rate_interval(final_ok, "final-against-v0-dev/final")
print("final spec, dev accuracy:", stats.fmt_rate(rate, lo, hi, len(items), "recorded 4B", "dev, not held-out"))
rate, lo, hi = stats.rate_interval(v0_ok, "final-against-v0-dev/v0")
print("v0, dev accuracy:", stats.fmt_rate(rate, lo, hi, len(items), "recorded 4B", "dev, not held-out"))
diff, lo, hi = stats.paired_difference(final_ok, v0_ok, "final-against-v0-dev/paired")
print("final spec minus v0, accuracy:", stats.fmt_diff(diff, lo, hi, len(items), "recorded 4B", "dev, not held-out"))
