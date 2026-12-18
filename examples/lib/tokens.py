"""The pinned Qwen3 tokenizer and chat templates, loaded offline.

Counts here are the runtime's counts. A rendered chat is tokenised with its special tokens read as special, and
the result is the prompt_tokens the recorded runtime reports for the same string. Interface frozen by chapter 2.

Files come from the Hugging Face cache at the pinned commits (examples load them the same way online, with the
revision given); a missing file is an error that says how to fetch it, never a download.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

TOKENIZER_REPO = "Qwen/Qwen3-4B-Instruct-2507"
TOKENIZER_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

# One chat template per model, read from that model's own tokenizer_config.json at its pinned commit.
# The 0.6B is rendered with thinking off: the recordings state it, and the empty think block adds 4 tokens.
MODELS = {
    "0.6b": {"template_repo": "Qwen/Qwen3-0.6B",
             "template_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
             "enable_thinking": False},
    "4b": {"template_repo": TOKENIZER_REPO,
           "template_revision": TOKENIZER_REVISION,
           "enable_thinking": None},
}

_DEFAULT = object()


def hf_file(repo: str, revision: str, name: str) -> Path:
    """The path of one file at one commit in a Hugging Face cache.

    HF_HOME names the cache; it may list several, separated by the platform's path separator, and the first that
    holds the file is used. Without HF_HOME, the default cache is used.
    """
    roots = [Path(p) for p in (os.environ.get("HF_HOME") or "").split(os.pathsep) if p]
    roots = roots or [Path.home() / ".cache" / "huggingface"]
    for home in roots:
        path = home / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"{repo} at {revision[:12]}: {name} is not in the cache; "
                            f"fetch it with re-check models --pin, at the pinned commit")


def _raise(message: str):
    raise RuntimeError(message)


class Tokens:
    """Counts and renders for one model. Build once; the tokenizer and template load in about a second."""

    def __init__(self, model: str):
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; the models are {sorted(MODELS)}")
        spec = MODELS[model]
        self.model = model
        self.enable_thinking = spec["enable_thinking"]
        self.tokenizer = Tokenizer.from_file(str(hf_file(TOKENIZER_REPO, TOKENIZER_REVISION, "tokenizer.json")))
        config = json.loads(hf_file(spec["template_repo"], spec["template_revision"],
                                    "tokenizer_config.json").read_text(encoding="utf-8"))
        template = config["chat_template"]
        if not isinstance(template, str):
            raise ValueError("this model's chat template is not a single string")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = _raise
        self._template = env.from_string(template)

    def encode(self, text: str) -> list[int]:
        """Token IDs of a string, with no added special tokens (special tokens in the text are read as special)."""
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def render(self, messages: list[dict], enable_thinking=_DEFAULT) -> str:
        """The chat as the model reads it, ending at the assistant's turn. Pass enable_thinking to override."""
        flag = self.enable_thinking if enable_thinking is _DEFAULT else enable_thinking
        extra = {} if flag is None else {"enable_thinking": flag}
        return self._template.render(messages=messages, add_generation_prompt=True, **extra)

    def encode_chat(self, messages: list[dict], enable_thinking=_DEFAULT) -> list[int]:
        return self.encode(self.render(messages, enable_thinking))

    def count_chat(self, messages: list[dict], enable_thinking=_DEFAULT) -> int:
        return len(self.encode_chat(messages, enable_thinking))
