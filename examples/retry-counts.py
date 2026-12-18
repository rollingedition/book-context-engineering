"""How many of the 0.6B's invalid JSON replies a retry makes valid. The retry is priced first: one call per invalid reply,
its prompt the first call's prompt plus that reply and the reason. Each invalid reply's reason is printed, so the reader
sees what the retry was asked to repair. The retry replies, recorded in formats-retry-0-6b, are then counted: a retry is
counted, not claimed as accuracy."""
from collections import Counter

from lib import formats   # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.tokens import Tokens

items = formats.items()
n = len(items)
tk = Tokens("0.6b")
replies = formats.recorded(Replay(name="formats-0-6b"), "0.6b", "json", items)
invalid = [(item, reply) for item, reply in zip(items, replies) if formats.parse("json", reply) is None]
print(f"invalid JSON replies, 0.6B: {len(invalid)} of {n} (recorded 0.6B; dev, 20 items)")
reasons = Counter(formats.invalid_reason("json", reply) for _, reply in invalid)
for reason, count in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"invalid JSON replies, 0.6B, because {reason}: {count} of {len(invalid)}")
retry_prompts = [tk.count_chat(formats.retry_messages(item, "json", reply)) for item, reply in invalid]
print(f"retry calls to price: {len(retry_prompts)}")
print(f"retry prompt tokens, total: {sum(retry_prompts):,}")
print(f"retry prompt tokens, largest: {max(retry_prompts, default=0):,}")
retry = Replay(name="formats-retry-0-6b")
made_valid = [formats.parse("json", retry.answer(tk.encode_chat(formats.retry_messages(item, "json", reply)))) is not None
              for item, reply in invalid]
print(f"invalid replies a retry made valid: {sum(made_valid)} of {len(invalid)} (recorded 0.6B retries; dev)")
