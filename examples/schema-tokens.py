"""What the schema costs on each side of the call: its tokens in the prompt, and the output tokens each format's replies
take. Counted on each model's own tokenizer; the prompt figures are counted on the 4B's tokenizer, with the chat template
around each prompt. The output counts are the recorded replies' tokens, averaged over the same 20 dev items."""
from lib import formats   # lib first: threads and seeds are fixed before any library loads
from lib.replay import Replay
from lib.tokens import Tokens

items = formats.items()
n = len(items)
tk = Tokens("4b")
prompt = {s: sum(tk.count_chat(formats.messages(item, s)) for item in items) / n for s in ("free", "json")}
print(f"schema text, tokens, 4B tokenizer: {tk.count(formats.SCHEMA_TEXT):,}")
print(f"prompt tokens, free text, mean, 4B tokenizer with chat template: {round(prompt['free']):,}")
print(f"prompt tokens, JSON with the schema, mean, 4B tokenizer with chat template: {round(prompt['json']):,}")
print(f"prompt tokens, JSON minus free text, mean, 4B tokenizer: {round(prompt['json'] - prompt['free']):,}")
recordings = {"0.6b": (Replay(name="formats-0-6b"), ("free", "json", "grammar", "xml")),
              "4b": (Replay(name="formats-4b"), ("free", "json", "grammar"))}
for model, (replay, settings) in recordings.items():
    counter = Tokens(model)
    for setting in settings:
        replies = formats.recorded(replay, model, setting, items)
        print(f"output tokens, {model}, {setting}, mean: {round(sum(counter.count(r) for r in replies) / n):,}")
