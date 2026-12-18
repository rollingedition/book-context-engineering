"""Shots: train-only draws by a named generator, nested across k, rendered as user/assistant turns."""
import pytest

from lib import context, shots


def test_draws_are_train_only_unique_and_sized():
    for k in (0, 1, 3, 8):
        drawn = shots.draw(k, "build-a-context/shots-test")
        assert len(drawn) == k
        assert all(item["split"] == "train" for item in drawn)
        assert len({item["item_id"] for item in drawn}) == k


def test_a_draw_is_fixed_by_its_label_and_returned_in_item_order():
    first = [i["item_id"] for i in shots.draw(3, "build-a-context/shots-test")]
    again = [i["item_id"] for i in shots.draw(3, "build-a-context/shots-test")]
    assert first == again == sorted(first)


def test_smaller_draws_are_subsets_of_larger_ones_under_one_label():
    three = {i["item_id"] for i in shots.draw(3, "build-a-context/shots-nested")}
    one = {i["item_id"] for i in shots.draw(1, "build-a-context/shots-nested")}
    eight = {i["item_id"] for i in shots.draw(8, "build-a-context/shots-nested")}
    assert one <= three <= eight


def test_a_different_label_gives_a_different_draw():
    a = [i["item_id"] for i in shots.draw(8, "build-a-context/shots-label-a")]
    b = [i["item_id"] for i in shots.draw(8, "build-a-context/shots-label-b")]
    assert a != b


def test_zero_shots_is_empty_and_too_many_is_refused():
    assert shots.draw(0, "build-a-context/shots-test") == []
    with pytest.raises(ValueError):
        shots.draw(len(shots.train_pool()) + 1, "build-a-context/shots-test")


def test_turns_alternate_user_then_assistant_with_the_answer_as_text():
    drawn = shots.draw(3, "build-a-context/shots-test")
    rendered = shots.turns(drawn)
    assert [t["role"] for t in rendered] == ["user", "assistant"] * 3
    assert rendered[1]["content"] == str(drawn[0]["answer"])
    assert rendered[0]["content"] == drawn[0]["question"]
    assert all(isinstance(t["content"], str) for t in rendered)


def test_no_demonstration_is_a_dev_or_held_out_item():
    dev_or_held = {i["item_id"] for kind in ("policy",) for split in ("dev", "held-out")
                   for i in context.load_items(kind, split=split)}
    assert not dev_or_held & {i["item_id"] for i in shots.draw(8, "build-a-context/shots-test")}
