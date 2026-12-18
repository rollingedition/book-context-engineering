"""Checks on the generated railway: regeneration, stream independence, derivable answers, the planted pairs."""
import json
import os
import re
import tomllib
from pathlib import Path

import pytest

from lib import world  # the kit's __init__ runs first: threads and seeds are fixed

EXAMPLES = Path(__file__).resolve().parents[2]
TARIFF_IDS = ("tariff-2027-01", "tariff-2027-07")
FILES = world.build()


def rows(path):
    return [json.loads(line) for line in FILES[path].decode("ascii").splitlines()]


def clauses_by_version():
    out = {v: {} for v in TARIFF_IDS}
    for c in rows("tariff/clauses.jsonl"):
        out[c["version"]][c["id"]] = c
    return out


def test_regeneration_is_byte_identical_on_disk():
    for path, data in FILES.items():
        assert (world.DATA_DIR / path).read_bytes() == data, path


def test_each_table_has_its_own_stream():
    changed_tariff = world.build({"tariff": {"amended": 21}})
    for path, data in FILES.items():
        if path.startswith("tariff/") or path in ("tasks/policy.jsonl", "MANIFEST.json", "DATA_CARD.md", "LICENSE"):
            continue
        assert changed_tariff[path] == data, f"{path} moved when only the tariff changed"
    assert changed_tariff["tariff/clauses.jsonl"] != FILES["tariff/clauses.jsonl"]
    changed_items = world.build({"tools": {"tools": 60}})
    for path, data in FILES.items():
        if path in ("tasks/tools.jsonl", "MANIFEST.json"):
            continue
        assert changed_items[path] == data, f"{path} moved when only the tools items changed"


def test_policy_answers_come_from_gold_clauses_in_the_right_version():
    clauses = clauses_by_version()
    for item in rows("tasks/policy.jsonl"):
        if item["answer_type"] == "declined":
            assert item["gold_clauses"] == [] and item["gold_version"] is None
            continue
        version = world.TARIFF_VERSIONS[1][0] if item["asked_on"] >= "2027-07-05" else world.TARIFF_VERSIONS[0][0]
        assert item["gold_version"] == version, item["item_id"]
        gold = [clauses[version][cid] for cid in item["gold_clauses"]]
        assert gold, item["item_id"]
        if item["answer_type"] == "clause_id":
            assert item["answer"] == item["gold_clauses"][0]
        elif item["answer_type"] == "number":
            assert len(gold) == 1 and gold[0]["kind"] != "yesno"
            assert re.search(r"(?<![\d.])" + re.escape(item["answer"]) + r"(?!\d|\.\d)", gold[0]["text"]), item["item_id"]
            assert item["answer"] == gold[0]["answer"]
        elif item["answer_type"] == "yesno" and len(gold) == 1:
            assert item["answer"] == gold[0]["value"]
        else:
            a, b = gold
            if a["family"] == "rc_discount":
                expect = "yes" if a["value"] > b["value"] else "no"
            else:
                expect = "yes" if a["value"] < b["value"] else "no"
            assert item["answer"] == expect, item["item_id"]
        other = TARIFF_IDS[0] if version == TARIFF_IDS[1] else TARIFF_IDS[1]
        if item["answer_type"] in ("number", "yesno") and len(gold) == 1:
            differs = clauses[other][item["gold_clauses"][0]]["answer"] != item["answer"]
            assert differs == item["amendment_dependent"], item["item_id"]


def test_unanswerable_items_have_no_supporting_clause():
    text = " ".join(FILES[f"tariff/{v}.txt"].decode("ascii").lower() for v in TARIFF_IDS)
    declined = [r for r in rows("tasks/policy.jsonl") if r["answer_type"] == "declined"]
    assert len(declined) == 20
    for item in declined:
        assert item["gold_clauses"] == []
    for word in world.NON_CASE_WORDS:
        assert word not in text, word


def test_near_miss_pairs_are_planted():
    clauses = clauses_by_version()[TARIFF_IDS[0]].values()
    part11 = [c for c in clauses if c["part"] == 11]
    for line in world.LINES:
        day = [c for c in part11 if c["family"] == "delay_day" and f" {line} Line " in c["subject"] + " "]
        night = [c for c in part11 if c["family"] == "delay_night" and f" {line} Line " in c["subject"] + " "]
        assert len(day) == 1 and len(night) == 1, line
    part3 = [c for c in clauses if c["family"] == "rc_discount"]
    assert sorted(c["subject"].split("aged ")[1] for c in part3) == sorted(world.AGE_BANDS)
    part4 = [c for c in clauses if c["family"] == "refund_fee"]
    assert len(part4) == 6
    assert {c["subject"].split("requested ")[1] for c in part4} == {"before departure", "after departure"}


def test_clause_structure_and_amendments():
    clauses = clauses_by_version()
    for version in TARIFF_IDS:
        assert len(clauses[version]) == 160
        assert {c["part"] for c in clauses[version].values()} == set(range(1, 13))
        assert all(c["effective"] == ("2027-01-04" if version == TARIFF_IDS[0] else "2027-07-05")
                   for c in clauses[version].values())
        subjects = [c["subject"] for c in clauses[version].values()]
        assert len(set(subjects)) == len(subjects)
    changed = [cid for cid in clauses[TARIFF_IDS[0]] if clauses[TARIFF_IDS[0]][cid]["value"] != clauses[TARIFF_IDS[1]][cid]["value"]]
    assert len(changed) == world.AMENDED_COUNT


def test_tokens_in_the_tariff_within_the_plan_range():
    home = os.environ.get("HF_HOME")
    if not home:
        pytest.skip("HF_HOME not set: tokenizer not available offline")
    models = tomllib.loads((EXAMPLES / "models.toml").read_text())
    entry = next(m for m in models["model"] if m["repo"] == "Qwen/Qwen3-4B-Instruct-2507")
    path = Path(home) / "hub" / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / entry["revision"] / "tokenizer.json"
    if not path.exists():
        pytest.skip("pinned tokenizer not cached")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    for version in TARIFF_IDS:
        count = len(tok.encode(FILES[f"tariff/{version}.txt"].decode("ascii"), add_special_tokens=False).ids)
        assert 23000 <= count <= 27000, (version, count)


def test_text_is_ascii_names_are_listed_and_no_personal_details():
    for path, data in FILES.items():
        text = data.decode("ascii")
        assert not re.search(r"[\w.]+@[\w.]+", text), path
        if path == "MANIFEST.json":
            continue  # hexadecimal SHA-256 digests contain digit runs by chance
        assert not re.search(r"\d{9,}", text), path
        assert not re.search(r"\d(?:[ -]?\d){12,18}", text), path
        assert "/home/" not in text and "/root/" not in text, path
    names = {s["name"] for s in json.loads(FILES["network/stations.json"])}
    assert names <= set(world.STATION_NAMES)
    for path in ("tariff/tariff-2027-01.txt", "tariff/tariff-2027-07.txt"):
        for line in re.findall(r"the ([A-Z][a-z]+) Line", FILES[path].decode("ascii")):
            assert line in world.LINES, line


def test_task_splits_and_sizes_match_the_plan():
    expected = {"policy": (200, 50, 100, 50), "tools": (120, 30, 60, 30), "history": (100, 25, 50, 25),
                "memory": (60, 15, 30, 15)}
    for kind, (total, train, dev, held) in expected.items():
        items = rows(f"tasks/{kind}.jsonl")
        assert len(items) == total
        counts = {s: sum(1 for i in items if i["split"] == s) for s in ("train", "dev", "held-out")}
        assert counts == {"train": train, "dev": dev, "held-out": held}, kind
        assert all(i["item_id"].startswith(f"{kind}-") for i in items)


def test_declared_tool_items_use_listed_tools():
    listed = set(world.TOOL_CORE + world.TOOL_GROWTH + world.TOOL_SIBLING)
    for item in rows("tasks/tools.jsonl"):
        assert item["tool"] in listed
        assert set(item["arguments"]) == set(world.CASE_TOOL_ARGS[item["tool"]])


def test_policy_questions_do_not_let_bm25_win_by_wording():
    """BM25 ranks the gold clause first for at most 70% of dev single-clause policy items (the share is printed)."""
    import bm25s
    import numpy as np

    clauses = rows("tariff/clauses.jsonl")
    items = [i for i in rows("tasks/policy.jsonl")
             if i["split"] == "dev" and len(i["gold_clauses"]) == 1]
    ranks = []
    for version in sorted({i["gold_version"] for i in items}):
        docs = sorted([c for c in clauses if c["version"] == version], key=lambda c: c["id"])
        ids = [c["id"] for c in docs]
        tok = bm25s.tokenize([c["text"] for c in docs], stopwords="en", show_progress=False)
        ret = bm25s.BM25()
        ret.index(tok, show_progress=False)
        for it in [i for i in items if i["gold_version"] == version]:
            q = bm25s.tokenize([it["question"]], stopwords="en", return_ids=False, show_progress=False)[0]
            scores = np.asarray(ret.get_scores(q), dtype=float)
            order = sorted(range(len(ids)), key=lambda k: (-scores[k], ids[k]))
            ranks.append(order.index(ids.index(it["gold_clauses"][0])) + 1)
    share = sum(r == 1 for r in ranks) / len(ranks)
    print(f"\nBM25 rank-1 share over {len(ranks)} dev single-clause policy items: {share:.3f}")
    assert len(ranks) >= 50
    assert share <= 0.70, share


def test_long_conversations_are_flagged_with_the_pinned_tokenizer():
    flags = json.loads(FILES["conversations/token_counts.json"].decode("ascii"))
    convs = rows("conversations/history.jsonl")
    tok = world.pinned_tokenizer()
    assert len(flags["conversations"]) == len(convs) == 100
    for c, f in zip(convs, flags["conversations"]):
        text = "\n".join(f"{t['role']}: {t['text']}" for t in c["turns"])
        assert f["conversation_id"] == c["conversation_id"]
        assert f["tokens"] == len(tok.encode(text, add_special_tokens=False).ids), c["conversation_id"]
        assert f["over_threshold"] == (f["tokens"] >= world.LONG_CONVERSATION)
    assert flags["over_threshold"] == sum(f["over_threshold"] for f in flags["conversations"])
    assert 0 < flags["over_threshold"] < len(convs)
