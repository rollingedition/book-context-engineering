"""Chapter 3's instruction variants and the 20 dev items: the draw, the rules each variant keeps, the prompt, the form
counts, and the scores. The 4B's prompt-length check reads the tokenizer only."""
import json

import pytest

from lib import context, instructions as I, score, stats
from lib.tokens import Tokens


@pytest.fixture(scope="module")
def items():
    return I.items()


def test_twenty_dev_policy_items_with_all_ten_unanswerable_and_ten_answerable(items):
    assert len(items) == 20
    assert len({item["item_id"] for item in items}) == 20
    assert all(item["kind"] == "policy" and item["split"] == "dev" for item in items)
    unanswerable = [item for item in items if I.is_unanswerable(item)]
    assert len(unanswerable) == 10
    assert len(items) - len(unanswerable) == 10
    # Every unanswerable dev item is in the 20, and the answerable ones are drawn from the eligible answerable items.
    all_dev = context.load_items("policy", split="dev")
    assert {i["item_id"] for i in all_dev if I.is_unanswerable(i)} == {i["item_id"] for i in unanswerable}
    eligible = {i["item_id"] for i in context.eligible(all_dev) if not I.is_unanswerable(i)}
    assert {i["item_id"] for i in items} - {i["item_id"] for i in unanswerable} <= eligible


def test_the_answerable_draw_is_the_named_generator_and_the_same_on_every_call(items):
    pool = [i for i in context.eligible(context.load_items("policy", split="dev")) if not I.is_unanswerable(i)]
    picks = stats.rng(I.ITEMS_LABEL).choice(len(pool), size=10, replace=False)
    expected = [pool[i] for i in sorted(picks.tolist())]
    got = [i for i in items if not I.is_unanswerable(i)]
    assert [i["item_id"] for i in got] == [i["item_id"] for i in expected]
    assert [i["item_id"] for i in I.items()] == [i["item_id"] for i in items]


def test_prose_is_the_chapter_three_instruction_and_the_decline_line_is_its_last_line():
    assert I.PROSE == context.INSTRUCTIONS_NO_TOOLS
    assert I.PROSE.split("\n")[-1] == I.DECLINE
    assert I.DECLINE not in I.NO_DECLINE
    assert I.NO_DECLINE == "\n".join([I.ROLE, I.FORM])


def test_every_variant_with_the_rule_carries_the_decline_wording_and_the_answer_form():
    for name in ("prose", "xml", "json", "rule-first", "short", "long"):
        text = I.ARMS_06B[name]
        assert "NOT IN TARIFF" in text, name
        assert "Do not explain" in text, name
    assert I.DECLINE in I.XML_RULE and I.DECLINE in I.SHORT and I.DECLINE in I.LONG
    assert I.DECLINE in I.RULE_FIRST


def test_json_is_valid_and_keeps_the_same_rules():
    obj = json.loads(I.JSON_RULE)
    assert obj["role"] == I.ROLE
    assert obj["answer_form"] == I.FORM
    assert obj["when_the_tariff_is_silent"] == "reply exactly: NOT IN TARIFF"


def test_the_placements_and_lengths_differ_only_where_they_should():
    assert I.RULE_FIRST.split("\n")[0] == I.DECLINE
    assert I.RULE_FIRST.split("\n")[1:] == I.NO_DECLINE.split("\n")
    assert I.XML_RULE.count("<") == 6 and I.XML_RULE.count("</") == 3
    assert len(I.SHORT) < len(I.PROSE) < len(I.LONG)


def test_messages_hold_the_instruction_five_clauses_and_the_question_only(items):
    item = items[0]
    messages = I.messages(item, I.PROSE)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == context.question_of(item)
    system = messages[0]["content"]
    assert system.startswith(I.PROSE + "\n\nTariff clauses:\n")
    kept = I.clause_index().top_k(context.question_of(item), I.TOP_K)
    lines = system.split("Tariff clauses:\n")[1].split("\n")
    assert lines == [context.clause_line(c) for c in kept]
    assert len(lines) == 5
    assert "Tools:" not in system


def test_form_errors_count_tool_calls_clause_headers_and_declines():
    value_item = {"answer_type": "number"}
    clause_item = {"answer_type": "clause_id"}
    assert I.form_error(value_item, '{"name": "12", "arguments": {}}')["tool_call"]
    assert I.form_error(value_item, '{"name": "tariff-2027-01", "arguments": {"date": "2027-09-23')["tool_call"]
    assert not I.form_error(value_item, "42")["tool_call"]
    assert I.form_error(value_item, "[4.12, tariff-2027-01, in force from 2027-01-04]")["clause_or_header"]
    assert I.form_error(value_item, "4.12")["clause_or_header"]   # a bare clause ID, where a value is asked, counts too
    assert I.form_error(value_item, "NOT IN TARIFF.")["declined"]
    # A clause-ID item asks for a clause ID, so naming one is not a form error for it.
    assert not I.form_error(clause_item, "4.12")["clause_or_header"]


def test_form_counts_add_up_over_the_items(items):
    replies = ["NOT IN TARIFF"] * len(items)
    counts = I.form_counts(items, replies)
    assert counts == {"tool_call": 0, "clause_or_header": 0, "declined": len(items)}


def test_arm_scores_are_paired_with_the_gold_answers(items, monkeypatch):
    # An oracle that answers each item as the item's gold answer says (a decline for the unanswerable ones).
    oracle = [item["answer"] for item in items]
    monkeypatch.setattr(I, "recorded_replies", lambda recording, model, text, its: oracle)
    scores = I.arm_scores("unused", "4b", I.PROSE, items)
    assert scores["correct"] == [1] * 20
    assert scores["false_answer"] == [0] * 20 and scores["false_decline"] == [0] * 20
    # A reply that answers every unanswerable item is a false answer there, and only there.
    answered = ["1" if I.is_unanswerable(item) else item["answer"] for item in items]
    monkeypatch.setattr(I, "recorded_replies", lambda recording, model, text, its: answered)
    scores = I.arm_scores("unused", "4b", I.NO_DECLINE, items)
    assert sum(scores["false_answer"]) == 10
    assert I.subset(scores["false_answer"], items, True) == [1] * 10
    assert I.subset(scores["false_answer"], items, False) == [0] * 10


def test_every_4b_prompt_fits_in_4096_tokens(items):
    tk = Tokens("4b")
    largest = max(tk.count_chat(I.messages(item, text)) for text in I.ARMS_4B.values() for item in items)
    assert largest <= 4096


def test_the_ten_unanswerable_items_are_five_underlying_questions(items):
    unanswerable = [item for item in items if I.is_unanswerable(item)]
    assert I.distinct_questions(unanswerable) == 5
    taxi = [item for item in unanswerable if "arrive by taxi" in item["question"]]
    assert len(taxi) == 5 and I.distinct_questions(taxi) == 1


def test_underlying_question_drops_the_date_and_refuses_a_question_without_one():
    item = {"item_id": "x", "question": "On 2027-01-02, is there a discount for children?"}
    assert I.underlying_question(item) == "is there a discount for children?"
    with pytest.raises(ValueError):
        I.underlying_question({"item_id": "y", "question": "is there a discount for children?"})


def test_declines_by_kind_split_the_declines_over_each_kind(items):
    declined = ["NOT IN TARIFF"] * len(items)
    assert I.declines_by_kind(declined, items) == {"unanswerable": 10, "answerable": 10}
    replies = ["NOT IN TARIFF" if I.is_unanswerable(item) else "1" for item in items]
    assert I.declines_by_kind(replies, items) == {"unanswerable": 10, "answerable": 0}


def test_gold_in_top_k_is_false_without_gold_clauses_and_true_for_a_clause_in_the_prompt(items):
    unanswerable = next(item for item in items if I.is_unanswerable(item))
    assert I.gold_in_top_k(unanswerable) is False
    answerable = next(item for item in items if not I.is_unanswerable(item))
    top = [c["id"] for c in I.clause_index().top_k(context.question_of(answerable), I.TOP_K)]
    assert I.gold_in_top_k(dict(answerable, gold_clauses=[top[0]])) is True
    assert I.gold_in_top_k(dict(answerable, gold_clauses=["no-such-clause"])) is False
