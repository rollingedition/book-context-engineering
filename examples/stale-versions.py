"""The recorded 4B reads a clause whose two versions are both in its prompt, with the date in each header. Each reply is
given a kind from a fixed set (current figure, superseded figure, clause ID, declined, other) and counted as current when
it gives the current figure, stale when it gives the superseded one. The dev split holds one amendment-dependent item (the
plan asked for 20), so this is a count of one, with no interval: no rate is claimed."""
from lib import passages as P, score   # lib first: threads and seeds are fixed before any library loads

CH, EX = P.CHAPTER, "stale-versions"
items = P.stale_items()
replies = P.answers([P.stale_messages(item) for item in items], "passages-4b")
kinds = [P.reply_kind(item, reply) for item, reply in zip(items, replies)]
print(f"dev amendment-dependent items: {len(items)} (the plan asked for 20; no more exist in dev)")
for item, reply, kind in zip(items, replies, kinds):
    print(f"reply: {score.normalise(reply)}")
    print(f"reply kind: {kind}")
    print(f"current version's answer: {item['answer']}")
    print(f"superseded version's answer: {P.superseded_answer(item)}")
print(f"current answers: {kinds.count('current figure')} of {len(items)}")
print(f"stale answers, superseded version: {kinds.count('superseded figure')} of {len(items)}")
print(f"other replies: {len(items) - kinds.count('current figure') - kinds.count('superseded figure')} of {len(items)}")
