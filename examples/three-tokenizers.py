"""One text, three tokenizers: the same instructions give three different counts under Qwen3, SmolLM2 and Phi-4-mini. A
budget therefore belongs to one model. The tokenizers are the pinned files, read from the cache and not downloaded."""
from lib import context, tokens                 # lib first: threads and seeds are fixed before any library loads
from tokenizers import Tokenizer

# The pinned tokenizer.json of each model (examples/models.toml holds the same commits and hashes).
PINNED = {
    "Qwen3": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "SmolLM2": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
    "Phi-4-mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083"),
}

text = context.INSTRUCTIONS                    # v0's system instructions: plain ASCII, the same text for all three
print("characters:", f"{len(text):,}")
for name, (repo, revision) in PINNED.items():
    # Each tokenizer counts the text with no added special tokens, as lib.tokens does for Qwen3.
    tokenizer = Tokenizer.from_file(str(tokens.hf_file(repo, revision, "tokenizer.json")))
    print(f"tokens under {name}:", f"{len(tokenizer.encode(text, add_special_tokens=False).ids):,}")
