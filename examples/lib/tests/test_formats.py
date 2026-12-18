"""The chapter 8 formats: the items are fixed and answerable, each format's parser accepts what its format allows and no
more, the scorer's two matches differ where they should, and recorded replies are looked up by their own keys."""
import json

import pytest

from lib import formats, instructions
from lib.replay import Replay, key_of, grammar_key
from lib.tokens import Tokens


@pytest.fixture(scope="module")
def items():
    return formats.items()


def test_items_are_twenty_distinct_answerable_dev_policy_items(items):
    ids = [item["item_id"] for item in items]
    assert len(items) == formats.N_ITEMS == 20
    assert len(set(ids)) == 20
    assert all(item["split"] == "dev" and item["kind"] == "policy" for item in items)
    assert not any(instructions.is_unanswerable(item) for item in items)


def test_the_draw_is_the_same_on_every_call(items):
    assert [item["item_id"] for item in formats.items()] == [item["item_id"] for item in items]


def test_json_parses_one_answer_key_and_nothing_else():
    assert formats.parse("json", '{"answer": "2.4"}') == "2.4"
    assert formats.parse("json", '{"answer": "2.4", "note": "x"}') is None
    assert formats.parse("json", '{"answer": 2.4}') is None          # the schema says a string
    assert formats.parse("json", '{"answer": "2.4"} and more') is None
    assert formats.parse("json", '{"answer": "2.4"') is None           # cut off at the token limit


def test_reasoning_settings_need_both_keys():
    both = '{"reasoning": "r", "answer": "1"}'
    assert formats.parse("reason-first", both) == "1"
    assert formats.parse("answer-first", both) == "1"
    assert formats.parse("reason-first", '{"answer": "1"}') is None


def test_free_text_is_one_line_and_loses_a_trailing_full_stop():
    assert formats.parse("free", " 2.4. ") == "2.4"
    assert formats.parse("free", "Answer: 2.4") == "Answer: 2.4"      # parsed, and scored wrong later
    assert formats.parse("free", "2.4\nbecause") is None
    assert formats.parse("free", "  ") is None


def test_xml_needs_exactly_one_answer_element():
    assert formats.parse("xml", " <answer>no</answer>\n") == "no"
    assert formats.parse("xml", "<answer>no</answer> <answer>yes</answer>") is None
    assert formats.parse("xml", "The answer is <answer>no</answer>") is None


def test_invalid_reason_names_the_problem():
    assert "not valid JSON" in formats.invalid_reason("json", '{"answer": ')
    assert "exactly the keys" in formats.invalid_reason("reason-first", '{"answer": "1"}')
    assert formats.invalid_reason("json", '{"answer": 1}') == "the answer must be a string"


def test_form_counts_separate_invalid_from_cut_off():
    counts = formats.form_counts("json", ['{"answer": "1"}', '{"answer": "1"', "1"])
    assert counts == {"invalid": 2, "cut_off": 1, "cut_off_valid": 0, "replies": 3}


def test_the_exact_match_and_the_normalised_match_differ_on_case_and_number_form():
    assert not formats.exact_match("no", "NO")
    assert formats.normalised_match("no", "NO", "yesno")
    assert formats.normalised_match("2.4", "2.40", "number")
    assert not formats.exact_match("2.4", "2.40")
    assert not formats.normalised_match("1", "1.12, tariff-2027-01", "number")


def test_the_json_prompt_holds_the_schema_and_the_free_prompt_does_not(items):
    json_text = formats.messages(items[0], "json")[0]["content"]
    free_text = formats.messages(items[0], "free")[0]["content"]
    assert formats.SCHEMA_TEXT in json_text
    assert formats.SCHEMA_TEXT not in free_text
    assert free_text.startswith(instructions.NO_DECLINE)


def test_the_grammar_arm_is_the_json_prompt_with_a_grammar(items):
    assert formats.messages(items[0], "grammar") == formats.messages(items[0], "json")
    assert formats.grammar("grammar") == formats.ANSWER_GRAMMAR
    assert formats.grammar("json") is None


def test_the_grammar_parses_under_llama_cpp():
    llama_cpp = pytest.importorskip("llama_cpp")
    llama_cpp.LlamaGrammar.from_string(formats.ANSWER_GRAMMAR)


@pytest.fixture(scope="module")
def tk():
    try:
        return Tokens("4b")
    except FileNotFoundError as error:
        pytest.skip(f"pinned files not in the cache: {error}")


def test_recorded_looks_up_grammar_arms_by_their_grammar_key(tmp_path, items, tk):
    item = items[0]
    ids = tk.encode_chat(formats.messages(item, "grammar"))
    (tmp_path / "calls").mkdir()
    key = grammar_key(ids, formats.ANSWER_GRAMMAR)
    (tmp_path / "calls" / f"{key}.json").write_text(json.dumps({"key": key, "reply": '{"answer": "1"}'}))
    replies = formats.recorded(Replay(folder=tmp_path), "4b", "grammar", [item])
    assert replies == ['{"answer": "1"}']
    with pytest.raises(formats.ReplayMiss):
        formats.recorded(Replay(folder=tmp_path), "4b", "json", [item])  # the free key is not recorded


def test_a_changed_prompt_is_a_miss_not_an_old_reply(tmp_path, items, tk):
    item = items[0]
    (tmp_path / "calls").mkdir()
    key = key_of(tk.encode_chat(formats.messages(item, "free")))
    (tmp_path / "calls" / f"{key}.json").write_text(json.dumps({"key": key, "reply": "1"}))
    assert formats.recorded(Replay(folder=tmp_path), "4b", "free", [item]) == ["1"]
    with pytest.raises(formats.ReplayMiss):
        formats.recorded(Replay(folder=tmp_path), "4b", "json", [item])


def test_a_retry_names_the_reply_and_the_reason(items):
    messages = formats.retry_messages(items[0], "json", '{"answer": ')
    assert messages[-2] == {"role": "assistant", "content": '{"answer": '}
    assert "not valid JSON" in messages[-1]["content"]


def test_form_counts_uses_finish_reason():
    replies = ["1", '{"answer": "1"}', '{"answer": "1 is the']
    counts = formats.form_counts("free", replies[:1], ["length"])
    assert counts == {"invalid": 0, "cut_off": 0, "cut_off_valid": 1, "replies": 1}
    counts = formats.form_counts("json", replies[1:], ["stop", "length"])
    assert counts["invalid"] == 1 and counts["cut_off"] == 1 and counts["cut_off_valid"] == 0
