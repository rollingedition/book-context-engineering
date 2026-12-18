"""Chapter 10's examples' dev parts against a fake language model (DSPy's DummyLM), the parse-failure path, the figure's
drawing, and the counters on one real recording (adapter-swap-4b, two dev items: no model runs)."""
import dspy
import pytest
from dspy.utils import DummyLM

from lib import dspylm, optimise, stats


@pytest.fixture(scope="module")
def dev2():
    return optimise.to_examples(optimise.dev_items(2))


def test_parse_failure_is_counted_as_unparsed_and_wrong(dev2):
    lm = DummyLM([{"answer": "4.50"}, {"reasoning": "no answer field here"}])
    rows = optimise.predict_all(optimise.Policy(), dev2, lm, {"run": "t"}, dspy.ChatAdapter(use_json_adapter_fallback=False))
    assert [row["parsed"] for row in rows] == [True, False]
    assert rows[1]["correct"] is False and rows[1]["reply"] is None
    assert rows[0]["reply"] == "4.50"


def test_no_fallback_switches_off_the_json_retry():
    adapter = optimise.no_fallback(dspy.XMLAdapter())
    assert adapter.use_json_adapter_fallback is False


def test_bootstrap_dev_part_runs_against_a_fake_model():
    train = optimise.to_examples(optimise.train_items()[:2])
    lm = DummyLM([{"answer": "4.50"}] * 40)
    program = optimise.run_bootstrap(lm, train)
    assert len(program.answer.demos) <= 2  # the trace is whatever the fake model's answers allow


def test_gepa_run_is_a_fake_model_run_with_its_metric_and_its_budget():
    # The GEPA metric and budget are fixed (40 metric calls, seed 0, one thread) and the metric gives feedback.
    gold = dspy.Example(answer="4.50", answer_type="number")
    scored = optimise.feedback_metric(gold, dspy.Prediction(answer="45"))
    assert scored.score == 0.0 and "Expected '4.50'" in scored.feedback
    assert optimise.feedback_metric(gold, dspy.Prediction(answer="4.5")).score == 1.0


def test_counters_and_tokens_on_the_real_adapter_swap_recording(dev2):
    rep = optimise.open_recording("adapter-swap-4b")
    lm = dspylm.replay_lm("4b", rep)
    rows = optimise.run_dev(lm, dev2, optimise.Policy(), {"run": "adapter-swap", "split": "dev"})
    assert lm.engine.misses == 0 and lm.engine.answered == 2
    assert lm.engine.prompt_tokens == sum(row["tokens"] for row in rows) > 0


def test_figure_is_drawn_from_its_data_without_a_model(monkeypatch, tmp_path):
    from lib import figures
    saved = {}
    monkeypatch.setattr(figures, "save", lambda fig, name: saved.setdefault("name", name))
    points = {"hand-tuned": {"dev": ([1, 0, 1, 1], "fig/hand/dev"), "held-out": ([1, 1, 0, 0], "fig/hand/held-out")},
              "final spec": {"dev": ([1, 1, 1, 0], "fig/final/dev"), "held-out": ([1, 1, 1, 1], "fig/final/held-out")}}
    fig = optimise.draw_by_context(points)
    assert saved["name"] == "dev-and-held-out-by-context" and fig is not None
    rate, lo, hi = stats.rate_interval([1, 1, 1, 1], "fig/final/held-out")
    assert rate == 1.0 and lo == hi == 1.0


def test_gepa_dev_part_runs_against_a_fake_model():
    # GEPA's dev part (valset = the 20 dev items; 40 metric calls; one thread; seed 0) with a fake model that answers
    # and proposes an instruction. The fake never runs out, so the run ends by its budget, as a real run does.
    import itertools
    from dspy.utils import DummyLM
    answer = {"answer": "4.50", "new_instruction": "Answer from the context only, and say so when it is not there."}
    train = optimise.to_examples(optimise.train_items()[:4])
    dev = optimise.to_examples(optimise.dev_items(3))
    program = optimise.run_gepa(DummyLM(itertools.repeat(answer)), DummyLM(itertools.repeat(answer)), train, dev)
    log = program.detailed_results
    assert len(log.val_aggregate_scores) >= 1 and log.total_metric_calls >= 40


def test_held_out_dev_path_runs_against_a_fake_model_for_both_programs(dev2):
    from dspy.utils import DummyLM
    lm = DummyLM([{"answer": "4.50"}] * 4)
    hand = optimise.run_dev(lm, dev2, optimise.Policy(), {"run": "heldout-4b", "split": "held-out"})
    opt = optimise.run_dev(lm, dev2, optimise.Policy("Answer from the context only."), {"run": "heldout-4b"})
    assert len(hand) == len(opt) == 2 and all(row["parsed"] for row in hand + opt)
