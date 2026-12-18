"""Tests for lib/tools.py (chapter 6), and for the grammar field of recordings/queue.py."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from lib import replay, tools
from lib.tokens import Tokens

BOOK = Path(__file__).resolve().parents[3]


def test_items_are_twenty_fixed_dev_tool_items():
    first = tools.items()
    assert len(first) == tools.N_ITEMS == 20
    assert [i["item_id"] for i in first] == [i["item_id"] for i in tools.items()]
    assert all(i["split"] == "dev" and i["kind"] == "tools" for i in first)
    assert [i["item_id"] for i in first] == sorted(i["item_id"] for i in first)


def test_lists_have_their_sizes_and_nest():
    names = {n: tools.tool_names(n) for n in tools.LIST_SIZES}
    assert all(len(v) == n for n, v in names.items())
    assert set(names[6]) <= set(names[12]) <= set(names[24]) <= set(names[48])


def test_near_misses_are_symmetric_and_exclude_the_tool():
    for tool in tools.catalogue():
        for other in tools.near_misses(tool):
            assert tool in tools.near_misses(other)
            assert other != tool


def test_grammar_names_exactly_the_allowed_tools():
    grammar = tools.name_grammar(["search_journeys", "quote_fare"])
    name_rule = [line for line in grammar.splitlines() if line.startswith("name ::=")][0]
    assert name_rule == 'name ::= "\\"search_journeys\\"" | "\\"quote_fare\\""'
    assert "root ::=" in grammar and "object ::=" in grammar


def test_grammar_key_differs_from_the_free_key_and_by_grammar():
    ids = [1, 2, 3]
    free = replay.key_of(ids)
    masked = tools.grammar_key(ids, tools.name_grammar(["quote_fare"]))
    other = tools.grammar_key(ids, tools.name_grammar(["search_journeys"]))
    assert len({free, masked, other}) == 3
    assert masked == tools.grammar_key(ids, tools.name_grammar(["quote_fare"]))


def test_same_arguments_are_exact_on_keys_and_loose_on_types():
    want = {"origin": "st-001", "passengers": 2}
    assert tools.same_arguments({"origin": "ST-001", "passengers": "2"}, want)
    assert not tools.same_arguments({"origin": "st-001"}, want)
    assert not tools.same_arguments({"origin": "st-001", "passengers": 2, "extra": 1}, want)
    assert not tools.same_arguments(None, want)


def test_grade_splits_the_errors():
    item = {"item_id": "x", "tool": "quote_fare", "arguments": {"origin": "st-001"}}
    listed = ["quote_fare", "quote_group_fare", "search_journeys"]
    right = '{"name": "quote_fare", "arguments": {"origin": "st-001"}}'
    assert tools.grade(item, right, listed)["args_right"]
    assert tools.grade(item, '{"name": "quote_group_fare", "arguments": {}}', listed)["error"] == "near-miss"
    assert tools.grade(item, '{"name": "search_journeys", "arguments": {}}', listed)["error"] == "unrelated"
    assert tools.grade(item, '{"name": "book_ticket", "arguments": {}}', listed)["error"] == "name not in the list"
    assert tools.grade(item, "NOT IN TARIFF", listed)["error"] == "no tool call"
    wrong_args = tools.grade(item, '{"name": "quote_fare", "arguments": {"origin": "st-002"}}', listed)
    assert wrong_args["tool_right"] and not wrong_args["args_right"]


def test_form_counts_and_floor():
    listed = ["quote_fare"]
    counts = tools.form_counts(["plain", '{"name": "quote_fare", "arguments": {}}', '{"name": "x", "arguments": {}}'],
                               [listed, listed, listed])
    assert counts == {"plain text": 1, "tool call, a name from the list": 1,
                      "tool call, a name not in the list": 1}
    assert tools.below_floor([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert not tools.below_floor([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])


def test_first_difference_and_chosen_k():
    assert tools.first_difference([1, 2, 3], [1, 2, 9, 4]) == (2, 3)
    assert tools.first_difference([1, 2], [1, 2, 3]) == (2, 2)
    assert tools.chosen_k({1: 0.5, 2: 0.9, 3: 0.96, 4: 1.0}) == 3
    assert tools.chosen_k({1: 0.1, 2: 0.2}) == 2


def test_allowed_set_holds_the_tool_and_five_others():
    pool = tools.tool_names(24)
    for item in tools.items():
        allowed = tools.allowed_names(item, pool)
        assert item["tool"] in allowed and len(allowed) == 6
        assert allowed == [n for n in pool if n in allowed]


def test_projection_keeps_the_next_step_fields_only():
    result = {"origin": "st-001", "destination": "st-002", "date": "2027-01-05", "passengers": 1,
              "options": [{"option_id": "op-1", "departs": "09:00", "arrives": "10:00", "changes": 0,
                           "fare_classes": ["standard"], "step_free": True, "seats_available": 4,
                           "ticket_ids": ["tk-1"]}]}
    cut = tools.projected(result)
    assert cut["options"] == [{"option_id": "op-1", "departs": "09:00", "changes": 0, "fare_classes": ["standard"]}]
    assert "ticket_ids" not in json.dumps(cut)


def test_journey_scenario_is_deterministic_and_books_a_listed_option():
    item = tools.items()[0]
    first, again = tools.journey_scenario(item), tools.journey_scenario(item)
    assert first["arguments"] == again["arguments"]
    assert first["arguments"]["ticket_class"] in ("standard", "first")


class FakeLlama:
    """Stands in for llama_cpp.Llama: tokenises as the book does and records the keyword arguments of each call."""

    def __init__(self, tk, reply):
        self.tk, self.reply, self.calls = tk, reply, []

    def tokenize(self, data, special=True):
        return self.tk.encode(data.decode("utf-8"))

    def reset(self):
        pass

    def create_completion(self, **kwargs):
        self.calls.append(kwargs)
        ids = self.tk.encode(kwargs["prompt"])
        return {"usage": {"prompt_tokens": len(ids), "completion_tokens": 3},
                "choices": [{"text": self.reply, "finish_reason": "stop"}]}


def load_queue(monkeypatch):
    """recordings/queue.py with a stub llama_cpp (the package is not installed here)."""
    class FakeGrammar:
        @staticmethod
        def from_string(text):
            return ("grammar", text)

    stub = type(sys)("llama_cpp")
    stub.LlamaGrammar = FakeGrammar
    monkeypatch.setitem(sys.modules, "llama_cpp", stub)
    spec = importlib.util.spec_from_file_location("queue_under_test", BOOK / "recordings" / "queue.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_queue_passes_a_grammar_only_when_the_job_has_one(monkeypatch, tmp_path):
    rq = load_queue(monkeypatch)
    tk = Tokens("0.6b")
    prompt = tk.render([{"role": "user", "content": "Book it."}])
    base = {"job_id": "j", "item_id": "i", "kind": "tools", "split": "dev", "setting": "s", "max_tokens": 8,
            "prompt": prompt, "key": "k"}
    llm = FakeLlama(tk, '{"name": "quote_fare"}')
    rq.run_call(llm, dict(base), tk, tmp_path / "err.txt")
    assert "grammar" not in llm.calls[-1]
    rq.run_call(llm, dict(base, grammar=tools.name_grammar(["quote_fare"])), tk, tmp_path / "err.txt")
    assert llm.calls[-1]["grammar"][0] == "grammar"


def test_masked_and_free_twins_get_different_keys():
    """recordings/queue.py keys a job with a grammar by tools.grammar_key, so the free and masked calls of one prompt
    do not collide when they are enqueued or replayed."""
    tk = Tokens("0.6b")
    ids = tk.encode(tk.render([{"role": "user", "content": "Book it."}]))
    free = replay.key_of(ids)
    masked = tools.grammar_key(ids, tools.name_grammar(["quote_fare"]))
    assert free != masked


def test_item_lists_have_their_size_hold_the_needed_tool_and_no_partner():
    for item in tools.items():
        for n in (6, 12):
            names = tools.item_tool_names(item, n)
            assert len(names) == n == len(set(names))
            assert item["tool"] in names
            assert not (tools.near_misses(item["tool"]) & set(names))
            assert all(name in tools.tool_names(48) for name in names)


def test_item_lists_follow_the_48_list_order_and_are_deterministic():
    order = tools.tool_names(48)
    for item in tools.items():
        for n in (6, 12):
            names = tools.item_tool_names(item, n)
            assert names == [t for t in order if t in set(names)]
            assert names == tools.item_tool_names(dict(item), n)


def test_item_lists_at_24_and_48_are_the_fixed_lists():
    for item in tools.items():
        for n in (24, 48):
            assert tools.item_tool_names(item, n) == tools.tool_names(n)
            assert [t["name"] for t in tools.item_tool_list(item, n)] == tools.tool_names(n)


def test_item_list_records_match_their_names():
    item = tools.items()[0]
    for n in (6, 12):
        records = tools.item_tool_list(item, n)
        assert [t["name"] for t in records] == tools.item_tool_names(item, n)


def test_the_fixed_lists_are_unchanged_by_the_redesign():
    assert [t["name"] for t in tools.tool_list(6)] == tools.tool_names(6)
