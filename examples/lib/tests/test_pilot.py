"""Chapter 1's pilot: its 40 dev items, the recorded 4B's replies to them, and their scores."""
import json
from collections import Counter

from lib import context, pilot
from lib.tokens import Tokens
from lib.replay import RECORDED


def recorded_item_ids() -> set[str]:
    calls = (RECORDED / pilot.RECORDING / "calls").glob("*.json")
    return {json.loads(path.read_text(encoding="utf-8"))["item_id"] for path in calls}


def test_forty_dev_items_split_25_10_5_and_ids_are_unique():
    items = pilot.pilot_items()
    assert len(items) == 40
    assert Counter(item["kind"] for item in items) == {"policy": 25, "tools": 10, "history": 5}
    assert all(item["split"] == "dev" for item in items)
    assert len({item["item_id"] for item in items}) == 40


def test_the_forty_items_are_the_recorded_pilot_calls():
    assert {item["item_id"] for item in pilot.pilot_items()} == recorded_item_ids()


def test_the_draw_is_the_same_on_every_call():
    assert [i["item_id"] for i in pilot.pilot_items()] == [i["item_id"] for i in pilot.pilot_items()]


def test_each_kind_comes_in_item_id_order():
    items = pilot.pilot_items()
    for kind in ("policy", "tools", "history"):
        ids = [item["item_id"] for item in items if item["kind"] == kind]
        assert ids == sorted(ids)


def test_recorded_replies_come_back_one_per_item_and_are_text():
    items = pilot.pilot_items()
    replies = pilot.recorded_replies(items)
    assert len(replies) == len(items)
    assert all(isinstance(reply, str) and reply.strip() for reply in replies)


def test_score_pilot_gives_one_score_per_item_with_the_kind_keys():
    items = pilot.pilot_items()
    scores = pilot.score_pilot(items, pilot.recorded_replies(items))
    assert len(scores) == 40
    for item, score_row in zip(items, scores):
        assert "correct" in score_row
        assert ("tool" in score_row) == (item["kind"] == "tools")


def test_token_bill_sums_to_the_total_and_counts_a_history_question_once():
    tok = Tokens("4b")
    for item in pilot.pilot_items():
        bill = pilot.token_bill(item, tok)
        assert bill["template and joins"] == bill["total prompt"] - sum(bill[name] for name in pilot.PARTS)
        assert bill["template and joins"] > 0
        if item["kind"] == "history":
            turns = context.turns_of(item)
            assert turns[-1]["text"] == item["question"]
            assert bill["question"] == tok.count(item["question"])
            assert bill["conversation"] == tok.count("\n".join(t["text"] for t in turns[:-1]))
        else:
            assert bill["conversation"] == 0
