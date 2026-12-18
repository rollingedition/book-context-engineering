"""The checks in code: normalised answers, the declined form, and tool calls."""
from lib import score


def test_declined_form_trims_one_full_stop_and_is_case_sensitive():
    assert score.declined(" NOT IN TARIFF. ")
    assert not score.declined("not in tariff")


def test_numbers_compare_as_decimals():
    assert score.answer_correct("13.20", "13.2", "number")
    assert not score.answer_correct("13.20", "\u00a313.20", "number")


def test_yes_no_ignores_case_and_ids_do_not():
    assert score.answer_correct("yes", "Yes.", "yesno")
    assert not score.answer_correct("st-034", "ST-034", "id")


def test_a_decline_is_correct_only_on_an_unanswerable_item():
    assert score.score_item({"kind": "policy", "answer": "NOT IN TARIFF", "answer_type": "declined"},
                            "NOT IN TARIFF")["correct"]
    s = score.score_item({"kind": "policy", "answer": "1", "answer_type": "number"}, "NOT IN TARIFF")
    assert s["declined"] and s["false_decline"] and not s["correct"]


def test_tool_reply_with_prose_around_the_call():
    item = {"kind": "tools", "tool": "quote_fare", "arguments": {"origin": "st-001", "passengers": 2}}
    reply = 'Here you go: {"name": "quote_fare", "arguments": {"origin": "ST-001", "passengers": "2", "x": 1}}'
    s = score.score_item(item, reply)
    assert s == {"correct": True, "tool": True, "args": True, "parsed": True, "declined": False}


def test_wrong_tool_or_missing_argument_fails_the_right_checks():
    item = {"kind": "tools", "tool": "quote_fare", "arguments": {"origin": "st-001", "passengers": 2}}
    wrong_tool = score.score_item(item, '{"name": "book_ticket", "arguments": {"origin": "st-001", "passengers": 2}}')
    assert not wrong_tool["tool"] and not wrong_tool["args"]
    missing = score.score_item(item, '{"name": "quote_fare", "arguments": {"origin": "st-001"}}')
    assert missing["tool"] and not missing["args"]
    assert not score.score_item(item, "no call here")["parsed"]


def test_summary_counts_with_denominators():
    items = [{"kind": "policy", "answer": "1", "answer_type": "number"},
             {"kind": "policy", "answer": "NOT IN TARIFF", "answer_type": "declined"}]
    scores = [score.score_item(items[0], "1"), score.score_item(items[1], "2")]
    out = score.summarise(items, scores)
    assert out == {"items": 2, "correct": 1, "false_declines": 0, "answerable": 1,
                   "false_answers": 1, "unanswerable": 1}
