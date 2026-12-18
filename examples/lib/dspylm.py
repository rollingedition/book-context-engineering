"""A DSPy language model that answers from a recording, or, in collect mode, lists the call it lacks.

DSPy 3.5 hands an engine a request (system text, turns, config) and takes back a response. ReplayEngine renders that
request as the model's chat template does (Tokens.render), keys its token IDs with replay.key_of, and answers from a
Replay folder. A miss raises ReplayMiss. With collect (a list), a miss also appends the job that the recording queue
(recordings/queue.py) expects, so a driver can enqueue every call a run needs. An adaptive run (GEPA, bootstrap) reads
each answer before it asks the next question, so it stops at its first miss: after that every call raises Halt, which
is a BaseException so DSPy's own error handling does not swallow it.
"""
from __future__ import annotations

from dspy._vendor.lm15 import types as T
import dspy

from lib import replay
from lib.tokens import Tokens

DEFAULT_MAX_TOKENS = 256  # the queue's "json" budget: a DSPy answer carries its own short form, so this is never short


class Halt(BaseException):
    """An adaptive run stopped at its first missing call. BaseException: DSPy's handlers catch Exception only."""


def _text(parts) -> str:
    return "".join(getattr(p, "text", "") for p in parts)


def chat_messages(request) -> list[dict]:
    """The request as chat messages: its system text first (if any), then each turn with its text."""
    system = request.system
    system_text = system if system is None or isinstance(system, str) else _text(system)
    messages = [{"role": "system", "content": system_text}] if system_text else []
    return messages + [{"role": m.role, "content": _text(m.parts)} for m in request.messages]


class ReplayEngine:
    """Answers DSPy's requests for one model from a Replay. Set `tag` (a dict) before a call to label collected jobs."""

    def __init__(self, model: str, rep: replay.Replay, collect: list | None = None, adaptive: bool = False):
        self.model = model
        self.tokens = Tokens(model)
        self.replay = rep
        self.collect = collect
        self.adaptive = adaptive
        self.tag: dict = {}
        self.halted = False
        self.answered = 0       # calls answered from the recording
        self.misses = 0         # calls the recording lacked (raised, or collected)
        self.prompt_tokens = 0  # prompt tokens of the answered calls
        self.last_tokens = 0    # prompt tokens of the most recent call, answered or not

    def token_ids(self, messages: list[dict]) -> tuple[str, list[int]]:
        prompt = self.tokens.render(messages)
        return prompt, self.tokens.encode(prompt)

    def complete(self, request):
        if self.halted:
            raise Halt("an adaptive run stops at its first missing call")
        messages = chat_messages(request)
        prompt, ids = self.token_ids(messages)
        self.last_tokens = len(ids)
        max_tokens = request.config.max_tokens or DEFAULT_MAX_TOKENS
        try:
            reply = self.replay.answer(ids)
        except replay.ReplayMiss:
            self.misses += 1
            if self.collect is None:
                raise
            run = self.tag.get("run", "run")
            # The recorder needs every job field; a call with no item (GEPA's reflection, say) gets neutral values.
            job = {"item_id": "-", "kind": "dspy", "split": "-", "setting": run, **self.tag,
                   "job_id": f"{run}-{replay.key_of(ids)[:12]}", "prompt": prompt, "max_tokens": max_tokens}
            self.collect.append(job)
            self.halted = self.adaptive
            raise
        self.answered += 1
        self.prompt_tokens += len(ids)
        return T.Response(id="replay", model=request.model,
                          message=T.Message(role="assistant", parts=(T.text(reply),)),
                          finish_reason="stop", usage=T.Usage(input_tokens=len(ids), output_tokens=0))


def replay_lm(model: str, rep: replay.Replay, collect: list | None = None, adaptive: bool = False) -> dspy.BaseLM:
    """A DSPy language model for one model, answering from rep. Use it with dspy.context(lm=...)."""
    engine = ReplayEngine(model, rep, collect=collect, adaptive=adaptive)
    return dspy.BaseLM(model=f"local/{model}", engine=engine, cache=False, temperature=0.0)  # lm.engine is the engine


def collect_chat(rep: replay.Replay, collect: list, tk: Tokens, messages: list[dict], tag: dict, max_tokens: int = DEFAULT_MAX_TOKENS) -> bool:
    """A plain call (no DSPy): True if the recording has it, else the job is appended to collect and False returned."""
    prompt = tk.render(messages)
    ids = tk.encode(prompt)
    try:
        rep.lookup(ids)
        return True
    except replay.ReplayMiss:
        collect.append(dict(tag, job_id=f"{tag.get('run', 'run')}-{replay.key_of(ids)[:12]}", prompt=prompt,
                            max_tokens=max_tokens))
        return False
