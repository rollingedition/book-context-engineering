"""Chapter 9's helpers: the layouts, the common prefix, the day of traffic, and the keys that keep cold and warm calls apart."""
from lib import cache, replay, tools  # lib first: threads and seeds are fixed before any library loads


def _parts(**over):
    base = {"instruction": "INSTRUCTION", "examples": "", "directory": "DIRECTORY", "tools": "TOOLS",
            "passages": "PASSAGES", "state": "", "question": "QUESTION"}
    base.update(over)
    return base


def test_lcp_counts_the_common_prefix_in_tokens():
    assert cache.lcp([1, 2, 3], [1, 2, 4]) == 2
    assert cache.lcp([1, 2], [1, 2, 3]) == 2
    assert cache.lcp([], [1]) == 0
    assert cache.lcp([5, 6], [5, 6]) == 2


def test_reuse_series_starts_cold_and_follows_the_call_before():
    prompts = [[1, 2, 3, 4], [1, 2, 9], [1, 2, 9, 9]]
    assert cache.reuse_series(prompts) == [0, 2, 3]


def test_stable_first_puts_the_stable_parts_before_the_question():
    system = cache.stable_first(_parts())[0]["content"]
    order = [system.index(s) for s in ("INSTRUCTION", "DIRECTORY", "TOOLS", "PASSAGES")]
    assert order == sorted(order)
    assert cache.stable_first(_parts())[1]["content"] == "QUESTION"


def test_changing_first_puts_the_question_at_the_top():
    msgs = cache.changing_first(_parts())
    assert msgs[0]["content"].startswith("Question: QUESTION")
    assert msgs[0]["content"].endswith("DIRECTORY")
    assert msgs[1]["content"] == cache.CLOSING


def test_both_layouts_carry_each_part_once():
    for layout in cache.LAYOUT.values():
        text = " ".join(m["content"] for m in layout(_parts()))
        for word in ("INSTRUCTION", "DIRECTORY", "TOOLS", "PASSAGES", "QUESTION"):
            assert text.count(word) == 1, (layout.__name__, word)


def test_empty_parts_add_no_separator():
    system = cache.stable_first(_parts(tools="", passages=""))[0]["content"]
    assert system == "INSTRUCTION\n\nDIRECTORY"


def test_token_equivalent_reads_and_writes():
    assert cache.token_equivalent(100, 100, 0.1, 1.25) == 0.1
    assert cache.token_equivalent(0, 100, 0.1, 1.25) == 1.25
    assert abs(cache.token_equivalent(50, 100, 0.1, 1.0) - 0.55) < 1e-12


def test_day_is_fixed_and_in_time_order():
    first, again = cache.day(40), cache.day(40)
    assert [c["at"] for c in first] == sorted(c["at"] for c in first)
    assert [c["at"] for c in first] == [c["at"] for c in again]
    assert {c["kind"] for c in first} <= {"policy", "tool"}
    assert len(first) == 40


def test_a_cold_and_a_warm_call_of_one_prompt_get_two_keys():
    ids = [1, 2, 3, 4]
    cold, warm = replay.arm_key(ids, "off"), replay.arm_key(ids, "on")
    assert cold != warm
    assert replay.job_key({"arm": "off"}, ids) != replay.job_key({"arm": "on"}, ids)


def test_a_job_without_an_arm_keeps_its_plain_key():
    ids = [7, 8, 9]
    assert replay.job_key({}, ids) == replay.key_of(ids)


def test_a_grammar_job_keeps_its_grammar_key():
    ids, grammar = [7, 8], 'root ::= "x"'
    assert replay.job_key({"grammar": grammar}, ids) == replay.grammar_key(ids, grammar)


def test_tool_requests_offer_six_tools_of_the_case():
    item = tools.dev_items()[0]
    assert len(tools.allowed_names(item, tools.tool_names(24))) == 6
    assert item["tool"] in tools.allowed_names(item, tools.tool_names(24))


def test_gaps_are_seconds_since_the_call_before():
    calls = [{"at": 10}, {"at": 70}, {"at": 400}]
    assert cache.gaps(calls) == [0, 60, 330]


def test_vendor_reuse_needs_the_minimum_and_the_lifetime():
    prompts = [[1] * 600, [1] * 500 + [2] * 100, [1] * 600]
    # the second call shares 500 tokens with the first: below a 512 minimum, so it reuses nothing
    assert cache.vendor_reuse(prompts, [0, 60, 60], 512, 300) == [0, 0, 0]
    prompts = [[1] * 600, [1] * 600, [1] * 600]
    assert cache.vendor_reuse(prompts, [0, 60, 301], 512, 300) == [0, 600, 0]  # the third gap is past five minutes
    assert cache.vendor_reuse(prompts, [0, 60, 301], 512, 3600) == [0, 600, 600]
    assert cache.vendor_reuse(prompts, [0, 60, 10**6], 512, None) == [0, 600, 600]  # no lifetime given
    assert cache.vendor_reuse(prompts, [0, 60, 301], 512, 300) == [0, 600, 0]  # at most the common prefix
