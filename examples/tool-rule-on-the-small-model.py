"""The recorded 0.6B's policy answers with and without the tool rule, on the same 25 dev pilot items and with no tool list:
the replies that are tool calls, and the correct answers. The correct counts are the small model's floor, given once, with
no interval. Replies come from the recordings; no model runs, so the counts are the same on every run."""
from lib import context, instructions, pilot, replay, score   # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

items = [item for item in pilot.pilot_items() if item["kind"] == "policy"]
tok = Tokens("0.6b")   # thinking off, as the recordings rendered it


def replies(recording: str, **build_args) -> list[str]:
    """The recorded reply to each item's prompt, built with context.build's arguments for that recording."""
    recorded = replay.Replay(name=recording)
    return [recorded.answer(tok.encode_chat(context.build(item, **build_args).messages)) for item in items]


with_rule = replies("pilot-notools-0-6b", tools=[])                                    # tool rule, no tools offered
without_rule = replies("pilot-notoolrule-0-6b", tools=[], instructions=context.INSTRUCTIONS_NO_TOOLS)

for label, values in (("tool rule, no tools offered", with_rule),
                      ("no tool rule, no tools offered", without_rule)):
    correct = sum(score.score_item(item, reply)["correct"] for item, reply in zip(items, values))
    print(f"recorded 0.6B, {label}, dev pilot policy, correct out of {len(items)}: {correct}")
for label, values in (("tool rule, no tools offered", with_rule), ("no tool rule, no tools offered", without_rule)):
    calls = sum(instructions.is_tool_call(reply) for reply in values)   # a reply opening a JSON object, as a tool call
    print(f"recorded 0.6B, {label}, replies that are tool calls, out of {len(items)}: {calls}")
