"""Replay looks a call up by the SHA-256 of its prompt's token IDs; a changed prompt is a miss, never an answer."""
import json

import pytest

from lib import replay


def _write(folder, ids, reply):
    key = replay.key_of(ids)
    (folder / "calls").mkdir(parents=True, exist_ok=True)
    (folder / "calls" / f"{key}.json").write_text(json.dumps({"key": key, "reply": reply}), encoding="utf-8")
    return key


def test_key_changes_with_one_token():
    assert replay.key_of([1, 2, 3]) == replay.key_of([1, 2, 3])
    assert replay.key_of([1, 2, 3]) != replay.key_of([1, 2, 4])
    assert len(replay.key_of([1])) == 64


def test_recorded_call_is_answered_and_a_changed_prompt_is_a_miss(tmp_path):
    _write(tmp_path, [5, 6, 7], "1.4")
    rep = replay.Replay(folder=tmp_path)
    assert rep.answer([5, 6, 7]) == "1.4"
    assert len(rep) == 1
    with pytest.raises(replay.ReplayMiss):
        rep.answer([5, 6, 8])


def test_a_renamed_call_file_is_refused(tmp_path):
    key = _write(tmp_path, [9], "x")
    other = replay.key_of([10])
    (tmp_path / "calls" / f"{key}.json").rename(tmp_path / "calls" / f"{other}.json")
    with pytest.raises(ValueError):
        replay.Replay(folder=tmp_path).lookup([10])


def test_give_exactly_one_of_name_or_folder(tmp_path):
    with pytest.raises(ValueError):
        replay.Replay()
    with pytest.raises(ValueError):
        replay.Replay("a", folder=tmp_path)


def test_check_recording_counts_mismatches_and_unmatched_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "RECORDED", tmp_path)
    folder = tmp_path / "rec" / "calls"
    folder.mkdir(parents=True)
    # Two recorded calls: the first is rebuilt exactly; the second is rebuilt with one extra token.
    for ids, prompt_tokens in (([1, 2], 2), ([3], 1)):
        key = replay.key_of(ids)
        (folder / f"{key}.json").write_text(json.dumps({"key": key, "reply": "x", "prompt_tokens": prompt_tokens}),
                                            encoding="utf-8")
    rebuilt = {replay.key_of([1, 2]): [1, 2], replay.key_of([3]): [3, 4]}
    assert replay.check_recording("rec", lambda call: rebuilt[call["key"]]) == (2, 1, 1)
    assert replay.check_recording("rec", lambda call: [1, 2] if call["prompt_tokens"] == 2 else [3]) == (2, 0, 0)
