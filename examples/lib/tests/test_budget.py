"""The budget packer: a budget that holds everything changes nothing, every packed prompt fits, and the priority holds."""
import pytest

from lib import budget, context, pilot
from lib.retrieval import keyword_filter
from lib.tokens import Tokens


@pytest.fixture(scope="module")
def tk():
    try:
        return Tokens("4b")
    except FileNotFoundError as error:
        pytest.skip(f"pinned files not in the cache: {error}")


@pytest.fixture(scope="module")
def items():
    return pilot.pilot_items()


@pytest.fixture(scope="module")
def clauses():
    return context.load_clauses()


def _one_of_each(items):
    picked = {}
    for item in items:
        picked.setdefault(item["kind"], item)
    return list(picked.values())


def test_a_budget_that_holds_everything_gives_the_builder_messages(tk, items, clauses):
    for item in _one_of_each(items):
        packed = budget.pack(item, tk, 10**9, clauses=clauses)
        assert packed.messages == context.build(item, clauses=clauses).messages
        assert packed.dropped == {"clauses": 0, "conversation": 0, "tools": 0}


def test_the_packed_total_is_the_full_prompt_count_and_fits(tk, items, clauses):
    for budget_tokens in (2048, 4096, 8192):
        for item in items[:12]:
            packed = budget.pack(item, tk, budget_tokens, clauses=clauses)
            assert packed.total == tk.count_chat(packed.messages)
            assert packed.total <= budget_tokens


def test_instructions_and_question_are_always_kept(tk, items, clauses):
    item = items[0]
    earlier, final = budget._split(item)
    base = tk.count_chat(budget.messages_for(context.INSTRUCTIONS, [], [], [], final))
    packed = budget.pack(item, tk, base, clauses=clauses)
    assert packed.kept == {"clauses": 0, "conversation": 0, "tools": 0}
    assert packed.messages[-1]["content"] == context.question_of(item)
    assert context.INSTRUCTIONS in packed.messages[0]["content"]
    with pytest.raises(budget.BudgetTooSmall):
        budget.pack(item, tk, base - 1, clauses=clauses)


def test_clauses_are_a_prefix_of_the_picker_order(tk, items, clauses):
    for item in items[:12]:
        packed = budget.pack(item, tk, 4096, clauses=clauses)
        full = keyword_filter(context.question_of(item), clauses)
        assert packed.kept_clauses == full[:len(packed.kept_clauses)]
        assert packed.kept["clauses"] + packed.dropped["clauses"] == len(full)


def test_a_dropped_clause_has_no_kept_clause_after_it(tk, items, clauses):
    for item in items[:12]:
        packed = budget.pack(item, tk, 4096, clauses=clauses)
        if packed.dropped["clauses"]:
            # the first dropped clause would not fit: adding it to the packed prompt goes over the budget
            ordered = keyword_filter(context.question_of(item), clauses)
            longer = ordered[:len(packed.kept_clauses) + 1]
            earlier, final = budget._split(item)
            messages = budget.messages_for(context.INSTRUCTIONS, [context.clause_line(c) for c in longer],
                                           [context.tool_line(t) for t in context.load_tools()][:packed.kept["tools"]],
                                           earlier[len(earlier) - packed.kept["conversation"]:], final)
            assert tk.count_chat(messages) > 4096


def test_conversation_keeps_the_newest_turns(tk, items, clauses):
    history = [item for item in items if item["kind"] == "history"]
    assert history, "the pilot has history items"
    for item in history:
        turns = context.turns_of(item)
        packed = budget.pack(item, tk, 2048, clauses=clauses)
        kept = packed.kept["conversation"]
        earlier = turns[:-1] if turns[-1]["text"] == context.question_of(item) else turns
        assert kept == len(earlier) or packed.dropped["conversation"] > 0
        # the kept turns are the newest ones: the message after the system message is the oldest kept turn
        kept_texts = [m["content"] for m in packed.messages[1:-1]]
        assert kept_texts == [t["text"] for t in earlier[len(earlier) - kept:]]


def test_each_unit_is_whole(tk, items, clauses):
    item = items[0]
    packed = budget.pack(item, tk, 4096, clauses=clauses)
    system = packed.messages[0]["content"]
    for c in packed.kept_clauses:
        assert context.clause_line(c) in system
    tool_block = system.split("Tools:\n", 1)[1]
    for tool in context.load_tools()[:packed.kept["tools"]]:
        assert context.tool_line(tool) in tool_block


def test_a_budget_that_holds_everything_drops_no_gold_clause(tk, items, clauses):
    for item in items:
        packed = budget.pack(item, tk, 10**9, clauses=clauses)
        assert budget.gold_dropped(item, packed, clauses, context.load_tools()) is False


def test_template_tools_cost_splits_into_a_fixed_part_and_a_per_tool_part(tk):
    tools = context.load_tools()
    block, fixed, marginal = budget.template_tools_cost(tk, tools)
    assert fixed > 0 and marginal > 0
    assert abs(fixed + marginal * len(tools) - block) < 1e-6
