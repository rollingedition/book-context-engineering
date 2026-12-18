"""The DSPy program, metric and item sets, with DSPy's DummyLM standing in for a model. No recording, no held-out read."""
import dspy
import pytest
from dspy.utils import DummyLM

from lib import optimise, spec as specs
from lib.tokens import Tokens


@pytest.fixture(scope="module")
def dev():
    return optimise.to_examples(optimise.dev_items(3))


def test_item_sets_are_answerable_policy_items_of_their_split():
    train, dev_ = optimise.train_items(), optimise.dev_items()
    assert len(dev_) == 20 and len(train) > 0
    assert all(i["split"] == "dev" and i["kind"] == "policy" for i in dev_)
    assert {i["item_id"] for i in train}.isdisjoint({i["item_id"] for i in dev_})


def test_program_inputs_carry_the_context_and_the_question_without_the_instruction():
    item = optimise.dev_items(1)[0]
    inputs = specs.program_inputs(optimise.SPEC, item)
    assert set(inputs) == {"context", "question"} and inputs["question"]
    assert optimise.INSTRUCTION not in inputs["context"]
    assert "<question>" not in inputs["context"]


def test_metric_is_the_chapter_1_check():
    ok = dspy.Example(answer="1", answer_type="number")
    assert optimise.metric(ok, dspy.Prediction(answer="1.0")) is True
    assert optimise.metric(ok, dspy.Prediction(answer="2")) is False


def test_feedback_metric_scores_and_explains():
    gold = dspy.Example(answer="yes", answer_type="yesno")
    right = optimise.feedback_metric(gold, dspy.Prediction(answer="Yes"))
    wrong = optimise.feedback_metric(gold, dspy.Prediction(answer="no"))
    assert (right.score, wrong.score) == (1.0, 0.0)
    assert "'no'" in wrong.feedback


def test_predict_all_answers_each_item_from_the_model(dev):
    lm = DummyLM([{"answer": "1"}, {"answer": "2"}, {"answer": "3"}])
    rows = optimise.predict_all(optimise.Policy(), dev, lm, {"run": "t"})
    assert [r["item_id"] for r in rows] == [e.item_id for e in dev]
    assert all(r["correct"] is not None for r in rows)


def test_predict_all_keeps_a_miss_as_none(dev, tmp_path):
    from lib import replay
    from lib.dspylm import replay_lm

    lm = replay_lm("4b", replay.Replay(folder=tmp_path))  # an empty recording: every call misses
    rows = optimise.predict_all(optimise.Policy(), dev[:1], lm, {"run": "t"})
    assert rows == [{"item_id": dev[0].item_id, "parsed": None, "correct": None, "reply": None,
                     "tokens": rows[0]["tokens"]}]
    assert rows[0]["tokens"] > 0  # the missed call's prompt is still counted


def test_spec_messages_are_built_for_policy_requests():
    item = optimise.dev_items(1)[0]
    msgs = optimise.spec_messages(item, tool_request=False)
    assert msgs and all("content" in m for m in msgs)
    assert Tokens("4b").count_chat(msgs) > 0
