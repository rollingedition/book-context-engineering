"""The recorded 0.6B with no tools and the instructions without the tool rule, on the 25 dev pilot policy items: correct
out of 25, and how many replies give a clause ID or a clause header where a value is asked (clause-ID items excluded).
The replies come from the recording; no model runs, so the counts are the same on every run."""
import re

from lib import context, pilot, replay                  # lib first: threads and seeds are fixed before any library loads
from lib.tokens import Tokens

HEADER = re.compile(r"^\[?\d+\.\d+,\s*tariff-")         # "[4.12, tariff-2027-01, in force from ...]" or "1.4, tariff-2027-01, ..."
CLAUSE_IDS = {clause["id"] for clause in context.load_clauses()}

items = [item for item in pilot.pilot_items() if item["kind"] == "policy"]
tok = Tokens("0.6b")                                     # thinking off, as the recording rendered it
recorded = replay.Replay(name="pilot-notoolrule-0-6b")
replies = [recorded.answer(tok.encode_chat(context.build(item, tools=[], instructions=context.INSTRUCTIONS_NO_TOOLS).messages))
           for item in items]
scores = pilot.score_pilot(items, replies)

print(f"recorded 0.6B, no tools, no tool rule, dev pilot, policy, correct out of {len(items)}:",
      sum(score["correct"] for score in scores))
valued = [reply for item, reply in zip(items, replies) if item["answer_type"] != "clause_id"]
names_clause = [reply for reply in valued if reply.strip() in CLAUSE_IDS or HEADER.match(reply.strip())]
print(f"recorded 0.6B, no tools, no tool rule, dev pilot, clause ID or header where a value is asked, out of {len(valued)}:",
      len(names_clause))
