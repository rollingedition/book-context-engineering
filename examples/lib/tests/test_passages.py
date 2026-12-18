"""Chapter 5's helpers: the 20 items and their version, the prompts each arm places, the 2,048-token position prompts, the
whole tariff's shared prefix, the stale versions, trimming, the budget, and the queue's warm jobs (recordings/queue.py)."""
import importlib.util
from pathlib import Path

import pytest

from lib import context, instructions, passages as P
from lib.tokens import Tokens

QUEUE = Path(__file__).resolve().parents[3] / "recordings" / "queue.py"


@pytest.fixture(scope="module")
def items():
    return P.items()


@pytest.fixture(scope="module")
def tk():
    return Tokens("4b")


def test_twenty_answerable_dev_items_of_the_one_version_with_more(items):
    assert len(items) == 20 and len({i["item_id"] for i in items}) == 20
    assert all(i["split"] == "dev" and i["kind"] == "policy" and i["gold_clauses"] for i in items)
    assert all(not i["amendment_dependent"] for i in items)
    # tariff-2027-01 has 53 answerable dev items, tariff-2027-07 has 36: the first is the whole-tariff version.
    assert P.whole_version() == "tariff-2027-01"
    assert {i["gold_version"] for i in items} == {P.whole_version()}


def test_the_draw_is_fixed_and_in_item_order(items):
    assert [i["item_id"] for i in items] == sorted(i["item_id"] for i in items)
    assert [i["item_id"] for i in P.items()] == [i["item_id"] for i in items]


def test_stale_items_are_every_dev_amendment_dependent_item():
    stale = P.stale_items()
    dev = [i for i in context.load_items("policy", split="dev") if i["amendment_dependent"]]
    assert [i["item_id"] for i in stale] == [i["item_id"] for i in dev]
    assert len(stale) == 1 and stale[0]["gold_version"] == "tariff-2027-07"
    # The superseded clause answers from the older version: 120, not the amended 168.
    assert P.superseded_version(stale[0]) == "tariff-2027-01"
    assert P.superseded_answer(stale[0]) == "120"


def test_windows_are_the_recorder_settings():
    import ast
    tree = ast.parse(QUEUE.read_text(encoding="utf-8"))
    n_ctx = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "N_CTX" for t in n.targets))
    assert P.windows() == n_ctx == {"0.6b": 16384, "4b": 32768}


def test_top_five_prompt_is_chapter_three_s_prompt(items):
    # The top-five arm is the same prompt as chapter 3's prose arm: the instruction, the top five clauses, the question.
    for item in items[:3]:
        assert P.top_k_messages(item, 5) == instructions.messages(item, context.INSTRUCTIONS_NO_TOOLS)


def test_top_k_is_a_prefix_of_the_ranking(items):
    for item in items[:5]:
        assert P.top_k(item, 3) == P.top_k(item, 5)[:3] == P.ranked(item)[:3]


def test_gold_present_needs_the_gold_version(items):
    item = items[0]
    gold = item["gold_clauses"][0]
    other = "tariff-2027-07" if item["gold_version"] == "tariff-2027-01" else "tariff-2027-01"
    assert P.gold_present(item, [{"id": gold, "version": item["gold_version"]}])
    assert not P.gold_present(item, [{"id": gold, "version": other}])


def test_position_prompts_are_2048_tokens_with_the_gold_block_in_place(items, tk):
    item = next(i for i in items if len(i["gold_clauses"]) == 2)        # a comparison: two gold clauses, one block
    filler = P.filler_for(item, tk)
    gold_ids = {c for c, _ in P.gold_keys(item)}
    assert all(c["id"] not in gold_ids for c in filler)
    assert len({c["id"] for c in filler}) == len(filler)
    lines = {}
    for position in P.POSITIONS:
        messages = P.position_messages(item, position, tk, filler)
        assert tk.count_chat(messages) == P.POSITION_TOKENS, position
        clause_lines = messages[0]["content"].split("Tariff clauses:\n", 1)[1].split("\n")
        gold = [n for n, line in enumerate(clause_lines) if any(f"[{g}, {item['gold_version']}" in line for g in gold_ids)]
        assert gold == list(range(gold[0], gold[0] + 2)), "the gold block is contiguous"
        lines[position] = gold[0]
    n = len(filler)
    assert lines == {"first": 0, "middle": n // 2, "last": n}


def test_whole_tariff_prefix_is_shared_and_larger_than_the_small_window(items, tk):
    prefix = P.prefix_check(tk, items)        # asserts the shared prefix
    assert prefix > P.windows()["0.6b"]       # why the 0.6B has no whole-tariff arm
    assert tk.count_chat(P.whole_messages(items[0])) + P.OUTPUT_TOKENS <= P.windows()["4b"]


def test_whole_tariff_holds_one_version_in_clause_order(items):
    system = P.whole_messages(items[0])[0]["content"]
    lines = system.split("Tariff clauses:\n", 1)[1].split("\n")
    assert len(lines) == 160 and all(f", {P.whole_version()}, " in line for line in lines)


def test_stale_prompt_holds_both_versions_of_the_gold_clause_with_dates():
    item = P.stale_items()[0]
    system = P.stale_messages(item)[0]["content"]
    gold_id = item["gold_clauses"][0]
    lines = [line for line in system.split("\n") if line.startswith(f"[{gold_id}, ")]
    assert len(lines) == 2
    assert sorted(line.split(", ")[1] for line in lines) == ["tariff-2027-01", "tariff-2027-07"]
    assert all("in force from " in line for line in lines)


def test_whole_top_removes_near_duplicates_and_keeps_five(items):
    item = items[0]
    kept = P.whole_top(item)
    assert len(kept) == 5
    for a in kept:
        assert a in P.ranked(item)
    twin = dict(P.ranked(item)[0], id="99.9", version="tariff-2027-01")
    assert P._unique([P.ranked(item)[0], twin]) == [P.ranked(item)[0]]


def test_extracted_clauses_are_one_sentence_of_their_clause(items):
    item = items[0]
    question = context.question_of(item)
    for clause in P.ranked(item)[:5]:
        sentence = P.best_sentence(question, clause)
        assert sentence["text"] in clause["text"]          # a sentence of the clause, not an edit of it
        assert (sentence["id"], sentence["version"]) == (clause["id"], clause["version"])
    assert all(len(P.extracted_top(i)) == 5 for i in items[:3])


def test_budget_is_window_less_output_and_fixed_prompt(items, tk):
    item = items[0]
    fixed = P.fixed_tokens(item, tk)
    assert P.passage_budget(tk, "4b", item) == 32768 - P.OUTPUT_TOKENS - fixed
    assert P.prompt_room("4b") == 32768 - P.OUTPUT_TOKENS
    assert P.prompt_room("0.6b") == 16384 - P.OUTPUT_TOKENS


def test_clauses_that_fit_counts_the_full_prompt_once(items, tk):
    item = items[0]
    room = P.prompt_room("4b")
    assert P.clauses_that_fit(item, tk, 0) == 0
    assert P.clauses_that_fit(item, tk, 10 ** 9) == len(P.ranked(item))
    fits = P.clauses_that_fit(item, tk, room)
    question, order = context.question_of(item), P.ranked(item)
    assert tk.count_chat(P.messages(question, order[:fits])) <= room
    assert fits == len(order) or tk.count_chat(P.messages(question, order[:fits + 1])) > room


def test_gold_share_is_the_fraction_of_gold_clauses_present(items):
    item = next(i for i in items if len(i["gold_clauses"]) == 2)
    first, second = item["gold_clauses"]
    version = item["gold_version"]
    assert P.gold_share(item, [{"id": first, "version": version}]) == 0.5
    assert P.gold_share(item, [{"id": first, "version": version}, {"id": second, "version": version}]) == 1.0
    assert P.gold_share(item, [{"id": first, "version": "tariff-2027-07" if version == "tariff-2027-01" else "tariff-2027-01"}]) == 0.0
    assert P.gold_share(items[0], []) == 0.0


def test_answer_present_finds_the_value_not_a_longer_number():
    item = {"answer": "168"}
    assert P.answer_present(item, [{"text": "The fee is 168 pounds."}])
    assert P.answer_present(item, [{"text": "It is 168."}])
    assert not P.answer_present(item, [{"text": "The fee is 1,168 pounds."}])
    assert not P.answer_present(item, [{"text": "The reference is 12.168."}])
    assert not P.answer_present(item, [{"text": "The fee is 1680 pounds."}])


def test_reply_kind_separates_the_figures_the_clause_ID_and_the_decline():
    item = P.stale_items()[0]
    assert item["answer"] == "168" and P.superseded_answer(item) == "120"
    assert P.reply_kind(item, "168") == "current figure"
    assert P.reply_kind(item, "120") == "superseded figure"
    assert P.reply_kind(item, "12.8") == "clause ID"            # the recorded reply: the shared clause ID
    assert P.reply_kind(item, "NOT IN TARIFF") == "declined"
    assert P.reply_kind(item, "about the fare") == "other"


class _FakeLlm:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def tokenize(self, data, special=True):
        return list(data)

    def create_completion(self, prompt, max_tokens, temperature, top_k, stop):
        return {"usage": {"prompt_tokens": len(prompt.encode("utf-8")), "completion_tokens": 1},
                "choices": [{"text": "x", "finish_reason": "stop"}]}


class _Bytes:
    def encode(self, text):
        return list(text.encode("utf-8"))


def test_warm_jobs_keep_the_cache_and_cold_jobs_reset_it(tmp_path):
    spec = importlib.util.spec_from_file_location("queue_under_test", QUEUE)
    rq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rq)
    llm, tk = _FakeLlm(), _Bytes()
    cold = {"job_id": "q/a", "item_id": "a", "kind": "policy", "split": "dev", "setting": "s", "max_tokens": 32,
            "prompt": "one", "key": "k1"}
    warm = dict(cold, job_id="q/b", prompt="two", key="k2", warm=True)
    stderr = tmp_path / "stderr.txt"
    first = rq.run_call(llm, cold, tk, stderr)
    assert llm.resets == 1
    second = rq.run_call(llm, warm, tk, stderr)
    assert llm.resets == 1                      # the warm job did not reset
    assert rq.run_call(llm, dict(cold, job_id="q/c", key="k3"), tk, stderr)["job_id"] == "q/c"
    assert llm.resets == 2                      # a job with no warm field resets, as before
    expected = {"key", "job_id", "item_id", "kind", "split", "setting", "max_tokens", "reply", "finish_reason",
                "prompt_tokens", "completion_tokens", "reused_tokens", "evaluated_tokens"}
    assert set(first) == set(second) == expected   # the recorded fields did not change
