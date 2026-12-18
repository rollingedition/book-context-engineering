"""The final context spec: examples/spec/context-spec.toml, loaded and turned into a call's messages with the lib helpers.

The file is the one place the spec's parts, budgets, order, tools, history policy, output format and layout are
written down. This module reads it, checks each value against the code that builds the prompt (so the file cannot
drift from what the examples run), and builds a call's messages from the chapter 3 to 9 helpers in lib.cache.
"""
import tomllib
from pathlib import Path

from lib import cache, instructions, passages, tools
from lib.passages import TOP_FIVE

BOOK = Path(__file__).resolve().parents[2]
SPEC_FILE = Path(__file__).resolve().parent.parent / "spec" / "context-spec.toml"  # examples/spec/


class SpecMismatch(ValueError):
    """The TOML file says one thing and the code does another."""


def load(path: Path = SPEC_FILE) -> dict:
    """The spec as a dict. Reads the file each time; callers that loop should keep the result."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _section(spec: dict, dotted: str) -> dict:
    node = spec
    for name in dotted.split("."):
        node = node[name]
    return node


def check(spec: dict) -> dict:
    """Raise SpecMismatch unless each value the file states is the value the lib code uses. Returns the spec.

    Each row is (section, key, value the code uses). A row names the code's value, so the file cannot drift."""
    rows = [
        ("parts.instruction", "policy", "lib.instructions.PROSE"),
        ("parts.instruction", "tool_request", "lib.context.INSTRUCTIONS"),
        ("parts.directory", "header", "lib.tools.STATIONS_HEADER"),
        ("parts.tools", "allowed_extra", tools.ALLOWED_EXTRA),
        ("parts.passages", "top_k", TOP_FIVE),
        ("parts.examples", "count", len(cache.EXAMPLES)),
        ("output", "form", "lib.instructions.FORM"),
        ("layout", "order", "stable-first" if cache.LAYOUT["stable-first"] is cache.stable_first else None),
        ("budget", "output_short", passages.OUTPUT_TOKENS),
    ]
    for section, key, code_value in rows:
        file_value = _section(spec, section)[key]
        if file_value != code_value:
            raise SpecMismatch(f"{section}.{key} is {file_value!r} in the file and {code_value!r} in lib")
    return spec


def messages(spec: dict, item: dict, tool_request: bool = False, layout: str | None = None) -> list[dict]:
    """One call's messages under the spec. A tool request carries its allowed tools and the tool rule; a policy
    call carries the prose instruction and the top five clauses. The layout is the spec's unless one is named."""
    parts = cache.tool_parts(item) if tool_request else cache.policy_parts(item)
    return cache.LAYOUT[layout or spec["layout"]["order"]](parts)


def prompt_ceiling(spec: dict) -> int:
    """The full prompt's ceiling in tokens (chapter 7's 4,096 for the 4B)."""
    return int(spec["budget"]["prompt_ceiling"])


def describe(spec: dict) -> str:
    """A short text of the spec's parts, one line each, for printing in an example."""
    lines = [f"spec {spec['version']}: layout {spec['layout']['order']}, ceiling {prompt_ceiling(spec):,} tokens"]
    for name, part in spec["parts"].items():
        lines.append(f"{name}: " + ", ".join(f"{k}={v}" for k, v in part.items()))
    return "\n".join(lines)


__all__ = ["SPEC_FILE", "SpecMismatch", "load", "check", "messages", "prompt_ceiling", "describe", "program_inputs"]


def program_inputs(spec: dict, item: dict) -> dict:
    """The DSPy program's inputs for a policy item: `context` (every part but the instruction, which the program's
    signature carries, and the question; empty parts left out) and `question`."""
    parts = cache.policy_parts(item)
    context_text = "\n\n".join(text for name, text in parts.items() if name not in ("instruction", "question") and text)
    return {"context": context_text, "question": parts["question"]}
