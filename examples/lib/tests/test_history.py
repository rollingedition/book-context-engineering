"""Chapter 7's helpers: the generated conversations (the change, the current value, the lengths, the checkpoint), the
arms' prompts, the memory store and its BM25 ranking, and the interval over a mean."""
import json

import pytest

from lib import history as H


@pytest.fixture(scope="module")
def early_2048():
    return H.early_items(2048)


@pytest.fixture(scope="module")
def early_4096():
    return H.early_items(4096)


@pytest.fixture(scope="module")
def late():
    return H.late_items()


def test_twenty_dev_items_each_way_with_both_facts_alternating(early_4096, late):
    assert len(early_4096) == len(late) == H.N_ITEMS == 20
    assert {i["split"] for i in early_4096 + late} == {"dev"}
    assert [i["fact"] for i in early_4096[:4]] == ["date", "railcard", "date", "railcard"]
    assert [i["fact"] for i in late[:4]] == ["date", "railcard", "date", "railcard"]


def test_the_change_is_the_second_turn_and_the_answer_is_the_new_value(early_4096):
    for item in early_4096:
        assert item["turns"][1]["text"].endswith("instead?") or item["turns"][1]["text"].startswith("My railcard is now")
        assert item["answer"] != item["stale"]
        assert item["answer"] in item["turns"][1]["text"]
        assert item["turns"][-1]["text"] == item["question"]


def test_the_question_is_the_last_user_turn_and_the_system_message_is_the_instruction(early_4096, late):
    for item in early_4096 + late:
        messages = H.full_messages(item)
        assert messages[0] == {"role": "system", "content": H.INSTRUCTION}
        assert messages[-1] == {"role": "user", "content": item["question"]}


def test_early_arms_share_their_start_and_their_answer_across_lengths(early_2048, early_4096):
    for short, long in zip(early_2048, early_4096):
        assert short["item_id"] == long["item_id"]
        assert short["turns"][:2] == long["turns"][:2]
        assert short["answer"] == long["answer"] and short["stale"] == long["stale"]


def test_prompts_fit_the_ceiling_and_are_near_their_target(early_2048, early_4096, late):
    short = [H.tokens().count_chat(H.full_messages(i)) for i in early_2048]
    long = [H.tokens().count_chat(H.full_messages(i)) for i in early_4096]
    full = [H.tokens().count_chat(H.full_messages(i)) for i in late]
    assert max(short) <= 2048 and min(short) >= 2048 - 80
    assert max(long) <= H.FULL and min(long) >= H.FULL - 80
    assert max(full) <= H.FULL and min(full) >= H.FULL - 80


def test_probe_is_the_first_five_early_items(early_4096):
    assert [i["item_id"] for i in H.probe_items(4096)] == [i["item_id"] for i in early_4096[:H.PROBE_ITEMS]]


def test_late_checkpoint_comes_before_the_change_and_the_summary_has_the_old_value(late):
    for item in late:
        change = next(n for n, t in enumerate(item["turns"]) if t["role"] == "user"
                      and (t["text"].endswith("instead?") or t["text"].startswith("My railcard is now")))
        assert item["checkpoint"] < change
        before = H.transcript(item["turns"][:item["checkpoint"]])
        if item["fact"] == "date":
            assert item["stale"] in before and item["answer"] not in before
        elif item["stale"] != "none":
            assert f"I hold a {item['stale']} railcard." in before
            assert f"a {item['answer']} railcard" not in before


def test_summary_prompt_covers_only_turns_before_the_checkpoint(late):
    for item in late:
        text = H.summary_messages(item)[1]["content"]
        assert text == "Conversation so far:\n" + H.transcript(item["turns"][:item["checkpoint"]])
        change = next(t["text"] for t in item["turns"][item["checkpoint"]:] if t["role"] == "user"
                      and (t["text"].endswith("instead?") or t["text"].startswith("My railcard is now")))
        assert change not in text


def test_running_summary_and_state_prompts_end_with_the_question(late):
    item = late[0]
    assert H.running_summary_messages(item, "x")[-1]["content"] == item["question"]
    state_prompt = H.trip_state_messages(item)
    assert json.loads(state_prompt[0]["content"].split("\n")[-1])["railcard"] == item["state"]["railcard"]
    assert set(json.loads(state_prompt[0]["content"].split("\n")[-1])) == set(H.STATE_FIELDS)


def test_no_traveller_profile_fields_reach_any_prompt(late):
    for item in late:
        text = json.dumps(H.full_messages(item) + H.trip_state_messages(item), ensure_ascii=False)
        assert "step_free_access" not in text and "quiet_carriage" not in text
        assert set(item["state"]) == set(H.STATE_FIELDS)


def test_memory_store_keeps_the_latest_value_per_key():
    for item in H.memory_items():
        for key in H.MEMORY_KEYS:
            written = [s["value"] for s in item["statements"] if s["key"] == key]
            assert item["store"][key] == written[-1]
        assert item["answer"] == item["store"][item["key"]]
        assert (item["answer"] != item["stale"]) == item["changed"]


def test_memory_gold_statement_states_the_current_value():
    for item in H.memory_items():
        gold = item["statements"][item["gold"]]
        assert gold["key"] == item["key"] and gold["value"] == item["answer"]


def test_memory_prompt_reads_the_store_by_key():
    item = H.memory_items()[0]
    text = H.memory_messages(item)[0]["content"]
    for key in H.MEMORY_KEYS:
        assert f"{key}: {item['store'][key]}" in text


def test_bm25_ranking_is_fixed_and_leaves_out_zero_scores():
    texts = ["I always pick a window seat.", "Any delays today?", "From now on I want an aisle seat."]
    first = H.rank_statements("Which seat type do I usually prefer?", texts)
    assert first == H.rank_statements("Which seat type do I usually prefer?", texts)
    assert set(first) <= {0, 2} and 1 not in first


def test_mean_interval_is_fixed_by_its_label_and_brackets_the_mean():
    values = [1, 0, 1, 1, 0, 1]
    a = H.mean_interval(values, "test/mean")
    assert a == H.mean_interval(values, "test/mean")
    assert a[1] <= a[0] <= a[2]


def test_checked_tokens_refuses_a_prompt_over_the_limit():
    with pytest.raises(AssertionError):
        H.checked_tokens([[{"role": "user", "content": "word " * 200}]], limit=50)


def test_tool_turns_render_as_tool_responses(early_4096):
    rendered = H.tokens().render(H.full_messages(early_4096[0]))
    assert "<tool_response>" in rendered
