"""The chapter 4 shots sweep: its items, its arms, and the form counts. The floor probe's recorded prompts are the check that
the rebuilt prompts are the ones that were run."""
import json
from pathlib import Path

from lib import context, replay, shots, shotsweep
from lib.tokens import Tokens

FLOOR_CALLS = Path(replay.RECORDED) / "floor-0-6b" / "calls"


def _floor_setting_items(setting: str) -> set[str]:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(FLOOR_CALLS.glob("*.json"))]
    return {r["item_id"] for r in rows if r["setting"] == setting}


def test_the_items_are_the_floor_probes_25_dev_policy_items():
    items = shotsweep.policy_items_25()
    assert len(items) == 25
    assert all(item["kind"] == "policy" and item["split"] == "dev" for item in items)
    assert {item["item_id"] for item in items} == _floor_setting_items("shots-0")


def test_the_4b_runs_20_of_the_25_in_item_order_and_the_same_every_time():
    items = shotsweep.policy_items_25()
    four = shotsweep.items_4b(items)
    ids = [item["item_id"] for item in four]
    assert len(four) == shotsweep.ITEMS_4B == 20
    assert set(ids) <= {item["item_id"] for item in items}
    assert ids == sorted(ids)
    assert ids == [item["item_id"] for item in shotsweep.items_4b(items)]


def test_the_shot_arms_nest_on_the_floor_probes_draw():
    one, three, eight = (shotsweep.demonstrations(k) for k in (1, 3, 8))
    ids = lambda rows: {r["item_id"] for r in rows}  # noqa: E731
    assert ids(one) <= ids(three) <= ids(eight)
    assert len(one) == 1 and len(three) == 3 and len(eight) == 8


def test_rebuilt_prompts_are_the_recorded_floor_prompts():
    # The floor probe ran 25 items with no shots and with three shots. Each rebuilt prompt must find its recorded call.
    tk = Tokens("0.6b")
    index = shotsweep.build_index()
    items = shotsweep.policy_items_25()
    for k, setting in ((0, "shots-0"), (3, "shots-3")):
        recorded = _floor_setting_items(setting)
        for item in items:
            assert item["item_id"] in recorded
            reply = shotsweep.recorded_reply(shotsweep.FLOOR, tk, item, index, shotsweep.demonstrations(k))
            assert isinstance(reply, str)


def test_a_prompt_has_the_instruction_five_clauses_then_shots_then_the_question():
    index = shotsweep.build_index()
    item = shotsweep.policy_items_25()[0]
    shot_items = shotsweep.demonstrations(3)
    msgs = shotsweep.messages(item, index, shot_items)
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"].startswith(context.INSTRUCTIONS_NO_TOOLS)
    assert msgs[0]["content"].count("\n[") == 5
    assert msgs[1:-1] == shots.turns(shot_items)
    assert msgs[-1] == {"role": "user", "content": context.question_of(item)}


def _item(answer, answer_type="number"):
    return {"item_id": "t", "kind": "policy", "split": "dev", "answer": answer, "answer_type": answer_type}


def test_a_right_reply_shows_no_form_error():
    forms = shotsweep.form_of(_item("3"), "3", [])
    assert not any(forms.values())


def test_a_decline_on_an_answerable_item_is_a_false_decline():
    forms = shotsweep.form_of(_item("3"), "NOT IN TARIFF", [])
    assert forms["declined"] and forms["false_decline"]
    assert not forms["copied_value"]


def test_a_decline_on_an_unanswerable_item_is_not_a_false_decline():
    forms = shotsweep.form_of(_item("NOT IN TARIFF", "declined"), "NOT IN TARIFF", [])
    assert forms["declined"] and not forms["false_decline"]


def test_a_header_where_a_value_is_wanted_is_counted():
    reply = "[4.12, tariff-2027-01, in force from 2027-01-01] Pets are carried."
    assert shotsweep.form_of(_item("3"), reply, [])["clause_or_header"]


def test_a_clause_id_is_right_where_it_is_the_answer():
    item = _item("4.12", "clause_id")
    assert not shotsweep.form_of(item, "4.12", [])["clause_or_header"]


def test_a_wrong_value_copied_from_a_shot_is_counted():
    shot_items = [{"answer": "7"}]
    forms = shotsweep.form_of(_item("3"), "7", shot_items)
    assert forms["copied_value"] and not forms["declined"]


def test_a_value_equal_to_the_gold_is_not_a_copy():
    shot_items = [{"answer": "3"}]
    assert not shotsweep.form_of(_item("3"), "3", shot_items)["copied_value"]


def test_tool_call_json_on_a_plain_question_is_counted():
    reply = '{"name": "lookup_fare", "arguments": {"from": "Quennel"}}'
    assert shotsweep.form_of(_item("3"), reply, [])["tool_call_json"]


def test_count_forms_sums_each_form_over_the_replies():
    items = [_item("3"), _item("NOT IN TARIFF", "declined"), _item("3")]
    replies = ["NOT IN TARIFF", "NOT IN TARIFF", "3"]
    counts = shotsweep.count_forms(items, replies, [])
    assert counts["declined"] == 2
    assert counts["false_decline"] == 1
    assert set(counts) == set(shotsweep.FORMS)


def test_shot_forms_count_each_shots_answer_form():
    shot_items = [
        {"answer": "82.90", "answer_type": "number"},
        {"answer": "NOT IN TARIFF", "answer_type": "declined"},
        {"answer": "8.7", "answer_type": "clause_id"},
        {"answer": "9.5", "answer_type": "clause_id"},
    ]
    assert shotsweep.shot_forms(shot_items) == {"value": 1, "declined": 1, "clause_id": 2}


def test_each_shot_set_classifies_every_shot_into_one_form():
    for k in (1, 3, 8):
        forms = shotsweep.shot_forms(shotsweep.demonstrations(k))
        assert sum(forms.values()) == k
        assert set(forms) == set(shotsweep.SHOT_FORMS)
