"""Where the decline line sits in the prompt, first or last, and what each place does to the 0.6B's replies on the same 20
dev items: tool-call replies, clause IDs or headers where a value is asked, declines (split by item kind), and the correct
count once, for the prose arm, labelled as below the accuracy floor. A clause ID and a decimal value can look the same,
so the clause-or-header count is a form count."""
from lib import instructions   # lib first: threads and seeds are fixed before any library loads

items = instructions.items()
PLACES = (("last", "prose"), ("first", "rule-first"))   # "prose" is the chapter 3 instruction, with the decline line last
n = len(items)
n_unanswerable = sum(instructions.is_unanswerable(item) for item in items)
n_answerable = n - n_unanswerable

for place, arm in PLACES:
    replies = instructions.recorded_replies("instructions-0-6b", "0.6b", instructions.ARMS_06B[arm], items)
    counts = instructions.form_counts(items, replies)
    by_kind = instructions.declines_by_kind(replies, items)
    print(f"recorded 0.6B, decline line {place}, tool-call replies, out of {n}: {counts['tool_call']}")
    print(f"recorded 0.6B, decline line {place}, clause IDs or headers where a value is asked (clause-ID items "
          f"excluded), out of {n}: {counts['clause_or_header']}")
    print(f"recorded 0.6B, decline line {place}, declines, out of {n}: {counts['declined']}")
    print(f"recorded 0.6B, decline line {place}, declines on unanswerable items, out of {n_unanswerable}: "
          f"{by_kind['unanswerable']}")
    print(f"recorded 0.6B, decline line {place}, declines on answerable items, out of {n_answerable}: "
          f"{by_kind['answerable']}")
    if place == "last":   # printed once: the prose arm, below the floor, with no accuracy claim
        correct = sum(instructions.arm_scores("instructions-0-6b", "0.6b", instructions.ARMS_06B[arm], items)["correct"])
        print(f"recorded 0.6B, decline line last, correct out of {n} (below the 0.3 floor; no accuracy claim): {correct}")
