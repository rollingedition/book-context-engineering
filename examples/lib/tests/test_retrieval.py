from lib import context
from lib.retrieval import (TARIFF_STOP, ClauseIndex, bm25_tokens, content_words, derive_tariff_stop, keyword_filter,
                           top_k_picker)


def test_literal_tariff_stop_matches_the_derivation():
    # The list is written out in retrieval.py; this checks it still is every title word in more than 10% of clauses.
    assert TARIFF_STOP == derive_tariff_stop(context.load_clauses())


def test_content_words_drop_stopwords_and_tariff_vocabulary():
    assert content_words("How long is a single DAY ticket valid?") == {"long", "single", "valid"}


def test_bm25_tokens_drop_one_character_tokens_and_stopwords():
    # Tariff vocabulary stays in BM25 (its IDF weighs it down); only the keyword filter drops it.
    assert bm25_tokens("a dog on the x line") == ["dog", "line"]


def test_keyword_filter_keeps_clause_order_and_both_versions():
    clauses = [
        {"id": "1.1", "version": "v1", "subject": "validity of a single ticket", "effective": "x", "text": "a"},
        {"id": "1.1", "version": "v2", "subject": "validity of a single ticket", "effective": "y", "text": "b"},
        {"id": "2.1", "version": "v1", "subject": "large dogs", "effective": "z", "text": "c"},
    ]
    kept = keyword_filter("Is a single ticket valid?", clauses)
    assert [(c["id"], c["version"]) for c in kept] == [("1.1", "v1"), ("1.1", "v2")]


def test_bm25_ties_sort_by_clause_id_then_version():
    clauses = [
        {"id": "3.1", "version": "v", "subject": "dog", "effective": "x", "text": "dog policy"},
        {"id": "1.2", "version": "v", "subject": "dog", "effective": "x", "text": "dog policy"},
        {"id": "1.1", "version": "w", "subject": "dog", "effective": "x", "text": "dog policy"},
        {"id": "1.1", "version": "v", "subject": "dog", "effective": "x", "text": "dog policy"},
    ]
    index = ClauseIndex(clauses)
    order = [(c["id"], c["version"]) for c in index.top_k("dog", 10)]
    assert order == [("1.1", "v"), ("1.1", "w"), ("1.2", "v"), ("3.1", "v")]


def test_bm25_returns_only_clauses_sharing_a_token():
    clauses = [{"id": "1.1", "version": "v", "subject": "fare", "effective": "x", "text": "fare"},
               {"id": "2.1", "version": "v", "subject": "dog", "effective": "x", "text": "dog"}]
    assert [c["id"] for c in ClauseIndex(clauses).top_k("fare for a bicycle", 5)] == ["1.1"]


def test_top_k_picker_ignores_the_clause_list_it_is_given():
    index = ClauseIndex([{"id": "1.1", "version": "v", "subject": "fare", "effective": "x", "text": "fare"}])
    assert [c["id"] for c in top_k_picker(index, 1)("fare?", [])] == ["1.1"]


def test_history_items_come_only_from_conversations_within_8k():
    history = context.load_items("history", split="dev")
    kept = context.eligible(history)
    assert kept and len(kept) < len(history)
    flags = context._over_threshold()
    assert all(not flags[i["conversation_id"]] for i in kept)
    assert context.eligible(context.load_items("policy", split="dev")) == context.load_items("policy", split="dev")
