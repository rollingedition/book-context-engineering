"""The 0.6B's replies to the 25 dev policy items at 0, 1, 3 and 8 shots, with each form error counted in code: a decline,
a false decline, a clause ID or header where a value is asked, a value copied from a shot, and tool-call JSON. The
replies are recorded (floor-0-6b for 0 and 3 shots, shots-0-6b for 1 and 8); the counts are not accuracy."""
from lib import shotsweep                                # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

index = shotsweep.build_index()
items = shotsweep.policy_items_25()
tk = Tokens("0.6b")
n = len(items)

for k in shotsweep.ARMS_06:
    shot_items = shotsweep.demonstrations(k)
    replies = [shotsweep.recorded_reply(shotsweep.RECORDING_06[k], tk, item, index, shot_items) for item in items]
    correct = sum(shotsweep.correct_flags(items, replies))
    counts = shotsweep.count_forms(items, replies, shot_items)
    forms = shotsweep.shot_forms(shot_items)
    print(f"0.6B, {k} shots, shot answers a value, of {k}: {forms['value']}")
    print(f"0.6B, {k} shots, shot answers NOT IN TARIFF, of {k}: {forms['declined']}")
    print(f"0.6B, {k} shots, shot answers a clause ID, of {k}: {forms['clause_id']}")
    print(f"0.6B, {k} shots, correct, of {n} (below the 0.3 floor; no accuracy claim): {correct}")
    print(f"0.6B, {k} shots, declined, of {n}: {counts['declined']}")
    print(f"0.6B, {k} shots, false declines, of {n}: {counts['false_decline']}")
    print(f"0.6B, {k} shots, clause ID or header where a value is asked, of {n}: {counts['clause_or_header']}")
    print(f"0.6B, {k} shots, value copied from a shot, of {n}: {counts['copied_value']}")
    print(f"0.6B, {k} shots, tool-call JSON, of {n}: {counts['tool_call_json']}")
