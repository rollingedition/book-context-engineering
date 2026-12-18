"""The 0.6B's answers on 20 dev policy items, each prompt in the stable-first layout, with the cache off and on: each cache-off
call starts cold, and each cache-on call reuses the call before it. The count is of changed answers at these pins, not a
claim that a cache never changes an answer. It reads the recording cache-0-6b; no model runs."""
from lib import cache, formats, replay, tokens  # lib first: threads and seeds are fixed before any library loads

tk = tokens.Tokens("0.6b")  # the same tokenizer and template the queue used
items = formats.items()
folder = replay.RECORDED / "cache-0-6b"
prompts = [cache.layout_ids(tk, cache.policy_parts(item), "stable-first") for item in items]
off = [cache.recorded_call(folder, ids, "off") for ids in prompts]
on = [cache.recorded_call(folder, ids, "on") for ids in prompts]
assert all(c["reused_tokens"] == 0 for c in off), "a cold call reuses no prefix"
changed = sum(a["reply"].strip() != b["reply"].strip() for a, b in zip(off, on))
print(f"changed answers at the pins: {changed} of {len(items)} (0.6B, dev policy items, stable-first; cache off against on)")
print(f"reused tokens reported by the cache-on calls: {sum(c['reused_tokens'] for c in on):,}")
print(f"prompt tokens of the 20 cache-on calls: {sum(c['prompt_tokens'] for c in on):,}")
print(f"largest prompt: {max(c['prompt_tokens'] for c in on):,} tokens (window 16,384)")
