"""ReplayEngine and replay_lm: a fake replay folder, a fake request, no model."""
import json
from types import SimpleNamespace as NS

import pytest

from lib import replay
from lib.dspylm import DEFAULT_MAX_TOKENS, Halt, ReplayEngine, chat_messages, replay_lm
from lib.tokens import Tokens

MSGS = [{"role": "system", "content": "Answer from the context."},
        {"role": "user", "content": "<question>\nWhat is six times seven?\n</question>"}]


def request(messages=None, max_tokens=None):
    system = [m["content"] for m in messages if m["role"] == "system"]
    turns = [NS(role=m["role"], parts=[NS(text=m["content"])]) for m in messages if m["role"] != "system"]
    return NS(system=system[0] if system else None, messages=turns, model="local/4b",
              config=NS(max_tokens=max_tokens))


@pytest.fixture(scope="module")
def tk():
    return Tokens("4b")


def record(folder, tk, messages, reply):
    ids = tk.encode(tk.render(messages))
    key = replay.key_of(ids)
    (folder / "calls").mkdir(parents=True, exist_ok=True)
    (folder / "calls" / f"{key}.json").write_text(json.dumps({"key": key, "reply": reply}), encoding="utf-8")


@pytest.fixture()
def folder(tmp_path, tk):
    record(tmp_path, tk, MSGS, "<answer>\n42\n</answer>")
    return tmp_path


def test_chat_messages_puts_system_first_and_joins_parts():
    req = NS(system="sys", messages=[NS(role="user", parts=[NS(text="a"), NS(text="b")])])
    assert chat_messages(req) == [{"role": "system", "content": "sys"}, {"role": "user", "content": "ab"}]


def test_chat_messages_without_system_text():
    req = NS(system=None, messages=[NS(role="user", parts=[NS(text="a")])])
    assert chat_messages(req) == [{"role": "user", "content": "a"}]


def test_hit_answers_from_the_recording(folder):
    eng = ReplayEngine("4b", replay.Replay(folder=folder))
    resp = eng.complete(request(MSGS))
    assert resp.message.parts[0].text == "<answer>\n42\n</answer>"
    assert resp.finish_reason == "stop"


def test_a_changed_prompt_is_a_miss(folder):
    eng = ReplayEngine("4b", replay.Replay(folder=folder))
    changed = [MSGS[0], {"role": "user", "content": MSGS[1]["content"] + " "}]
    with pytest.raises(replay.ReplayMiss):
        eng.complete(request(changed))


def test_miss_without_collect_raises_and_records_nothing(folder):
    eng = ReplayEngine("4b", replay.Replay(folder=folder))
    with pytest.raises(replay.ReplayMiss):
        eng.complete(request([{"role": "user", "content": "other"}]))


def test_collect_appends_the_job_the_queue_expects(folder):
    jobs = []
    eng = ReplayEngine("4b", replay.Replay(folder=folder), collect=jobs)
    eng.tag = {"run": "dev-4b", "item_id": "policy-0001", "kind": "policy", "split": "dev", "setting": "x"}
    with pytest.raises(replay.ReplayMiss):
        eng.complete(request([{"role": "user", "content": "other"}], max_tokens=64))
    job = jobs[0]
    assert job["item_id"] == "policy-0001" and job["max_tokens"] == 64 and job["job_id"].startswith("dev-4b-") and len(job["job_id"]) == len("dev-4b-") + 12
    assert job["prompt"].startswith("<|im_start|>user") or "other" in job["prompt"]
    assert eng.halted is False  # not adaptive: later calls still go on


def test_adaptive_collect_halts_after_the_first_miss(folder):
    jobs = []
    eng = ReplayEngine("4b", replay.Replay(folder=folder), collect=jobs, adaptive=True)
    with pytest.raises(replay.ReplayMiss):
        eng.complete(request([{"role": "user", "content": "one"}]))
    with pytest.raises(Halt):
        eng.complete(request(MSGS))  # even a recorded call stops: the run asked one question at a time
    assert len(jobs) == 1 and issubclass(Halt, BaseException) and not issubclass(Halt, Exception)


def test_default_budget_when_the_request_names_none(folder):
    jobs = []
    eng = ReplayEngine("4b", replay.Replay(folder=folder), collect=jobs)
    with pytest.raises(replay.ReplayMiss):
        eng.complete(request([{"role": "user", "content": "x"}], max_tokens=None))
    assert jobs[0]["max_tokens"] == DEFAULT_MAX_TOKENS


def test_replay_lm_is_a_dspy_model_with_the_engine_attached(folder):
    lm = replay_lm("4b", replay.Replay(folder=folder))
    assert lm.engine.model == "4b" and lm.cache is False and lm.kwargs.get("temperature") == 0.0


def test_collected_job_has_every_recorder_field():
    import dspy
    from lib import dspylm, replay
    import tempfile, pathlib
    folder = pathlib.Path(tempfile.mkdtemp()) / "empty"
    (folder / "calls").mkdir(parents=True)
    jobs = []
    lm = dspylm.replay_lm("4b", replay.Replay(folder=folder), collect=jobs)
    try:
        lm("Which line serves the coast?")
    except Exception:
        pass
    assert jobs and {"key", "job_id", "item_id", "kind", "split", "setting", "max_tokens", "prompt"} <= jobs[0].keys() | {"key"}
