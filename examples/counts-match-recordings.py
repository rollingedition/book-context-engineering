"""The book's token count equals the recorded runtime's prompt_tokens for every recorded call. Each call's prompt is
rebuilt from the case's data (lib.rebuild), counted with the model's own tokenizer and template, and checked against the
call's key (the SHA-256 of the prompt's token IDs) as well as its prompt_tokens. The budget recording's prompts are packed
to 4,096 tokens, as recordings/budget.py packed them. The mismatch count must be zero."""
from lib import rebuild, replay  # lib first: threads and seeds are fixed before any library loads

calls_total = mismatches = keys_unmatched = 0
for name, ids_of in rebuild.recordings().items():
    calls, count_mismatch, key_unmatched = replay.check_recording(name, ids_of)
    calls_total += calls
    mismatches += count_mismatch
    keys_unmatched += key_unmatched
    print(f"{name}: calls {calls}, count mismatches {count_mismatch}, prompts not rebuilt {key_unmatched}")

print("recorded calls checked:", f"{calls_total:,}")
print("mismatches against prompt_tokens (must be zero):", mismatches)
assert mismatches == 0 and keys_unmatched == 0, "the book's count differs from the runtime's for a recorded call"
