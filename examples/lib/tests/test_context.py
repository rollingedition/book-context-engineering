"""Context v0: its parts, the keyword filter, the conversation, and the token bill."""
from lib import context


def test_parts_come_in_the_v0_order():
    item = context.load_items("policy", split="dev")[0]
    ctx = context.build(item)
    assert [p.name for p in ctx.parts] == ["instructions", "clauses", "tools", "conversation", "question"]
    assert ctx.messages[0]["role"] == "system" and ctx.messages[-1]["content"] == item["question"]


def test_all_twelve_tools_and_no_conversation_for_policy():
    assert len(context.load_tools()) == 12
    item = context.load_items("policy", split="dev")[0]
    assert context.turns_of(item) == []


def test_filter_matches_on_a_shared_subject_word_and_keeps_id_order():
    clauses = [
        {"id": "2.1", "version": "v", "subject": "the validity of a single ticket", "effective": "x", "text": "a"},
        {"id": "1.3", "version": "v", "subject": "refund fees for ferries", "effective": "x", "text": "b"},
        {"id": "1.10", "version": "v", "subject": "a single railcard", "effective": "x", "text": "c"},
    ]
    kept = context.keyword_filter("How long is a single day ticket valid?", clauses)
    assert [c["id"] for c in kept] == ["2.1", "1.10"]


def test_stopwords_do_not_match():
    clauses = [{"id": "1.1", "version": "v", "subject": "of the and", "effective": "x", "text": "a"}]
    assert context.keyword_filter("what is of the way?", clauses) == []


def test_each_history_conversation_ends_with_its_question_once():
    for item in context.load_items("history", split="dev"):
        ctx = context.build(item)
        assert ctx.messages[-1]["content"] == item["question"]
        assert ctx.messages[-2]["content"] != item["question"]


def test_gold_present_is_none_for_tools_and_bool_for_policy():
    tool = context.load_items("tools", split="dev")[0]
    assert context.gold_present(tool, context.build(tool)) is None
    policy = context.load_items("policy", split="dev")[0]
    assert isinstance(context.gold_present(policy, context.build(policy)), bool)


def test_instructions_keyword_replaces_the_system_text_and_the_default_stays_v0():
    item = context.load_items("policy", split="dev")[0]
    no_tools = context.build(item, tools=[], instructions=context.INSTRUCTIONS_NO_TOOLS)
    assert no_tools.parts[0].text == context.INSTRUCTIONS_NO_TOOLS
    assert no_tools.messages[0]["content"].startswith(context.INSTRUCTIONS_NO_TOOLS)
    assert "JSON" not in no_tools.messages[0]["content"]
    assert context.build(item).parts[0].text == context.INSTRUCTIONS
