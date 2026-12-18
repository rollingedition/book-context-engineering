"""Chapter 9's counters on the 0.6B's recorded calls, cache-0-6b (40 calls: 20 cold, 20 warm). Two checks. On every
recorded call, reused plus evaluated tokens equal the prompt's tokens (asserted: the recorder checks the same sum before
it writes a call). On each warm call, the book's reuse is the common prefix with the call before, in the 0.6B's tokens, and the runtime's
reuse is its reused count. They agree on every warm call that has a call before it in the arm. No model runs."""
import json

from lib import cache, formats, replay, tokens  # lib first: threads and seeds are fixed before any library loads

folder = replay.RECORDED / "cache-0-6b"
calls = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("calls/*.json"))]
assert all({"reused_tokens", "evaluated_tokens"} <= c.keys() for c in calls), "cache-0-6b must log both counters"
assert all(c["reused_tokens"] + c["evaluated_tokens"] == c["prompt_tokens"] for c in calls), \
    "a call's reused and evaluated tokens do not add up to its prompt"
print(f"0.6B cache record, recorded calls: {len(calls)} (20 cold, 20 warm), prompt tokens {sum(c['prompt_tokens'] for c in calls):,}, "
      f"reused {sum(c['reused_tokens'] for c in calls):,}, evaluated {sum(c['evaluated_tokens'] for c in calls):,}")

tk = tokens.Tokens("0.6b")  # the same tokenizer and template the queue used
items = formats.items()
prompts = [cache.layout_ids(tk, cache.policy_parts(item), "stable-first") for item in items]
warm = [cache.recorded_call(folder, ids, "on") for ids in prompts]
book = cache.reuse_series(prompts)  # each warm call's common prefix with the call before, in tokens
# The first warm call has no call before it in the arm: the runtime's count there is reuse from the job before the arm.
chained = range(1, len(items))
agree = sum(book[i] == warm[i]["reused_tokens"] for i in chained)
print(f"warm calls with a call before them in the arm, where the book's count equals the runtime's: {agree} of {len(chained)}")
print(f"first warm call, no call before it in the arm: book {book[0]} tokens, runtime {warm[0]['reused_tokens']} tokens")
print(f"book's common-prefix total over the warm calls: {sum(book):,} tokens")
print(f"runtime's reused total over the warm calls: {sum(w['reused_tokens'] for w in warm):,} tokens")
assert agree == len(chained), "the book's count and the runtime's disagree on a warm call with a call before it"
