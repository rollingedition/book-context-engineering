"""The held-out log helper: rows, the refusal of a second read, and the fixed held-out draws. No model, no held-out
item text read beyond the draws' IDs."""
import pytest

from lib import heldout, optimise, replay


def test_items_key_is_order_free_and_refuses_no_items():
    assert heldout.items_key(["b", "a", "c"]) == heldout.items_key(["c", "a", "b"])
    assert heldout.items_key(["a"]) != heldout.items_key(["b"])
    with pytest.raises(ValueError):
        heldout.items_key([])


def test_log_read_writes_the_header_and_one_row_then_refuses_the_same_read(tmp_path):
    log = tmp_path / "heldout-log.md"
    assert heldout.rows(log) == []
    row = heldout.log_read("10", "optimised-on-held-out", "claim one", "4B", ["p-2", "p-1"], "diff +0.000",
                           date="2026-12-18", path=log)
    assert row.startswith("| 10 | optimised-on-held-out | claim one | 4B | 2 (")
    assert log.read_text(encoding="utf-8").splitlines()[0] == heldout.HEADER
    got = heldout.rows(log)
    assert len(got) == 1 and got[0]["result"] == "diff +0.000" and got[0]["date"] == "2026-12-18"
    with pytest.raises(heldout.SecondRead):
        heldout.log_read("10", "other-example", "claim one", "4B", ["p-1", "p-2"], "again", date="2026-12-18", path=log)
    # a different claim on the same items, and the same claim on other items, are both allowed
    heldout.log_read("10", "other-example", "claim two", "4B", ["p-1", "p-2"], "ok", date="2026-12-18", path=log)
    heldout.log_read("10", "other-example", "claim one", "4B", ["p-3"], "ok", date="2026-12-18", path=log)
    assert len(heldout.rows(log)) == 3


def test_check_read_passes_on_an_empty_log_and_a_bar_in_a_cell_is_refused(tmp_path):
    log = tmp_path / "heldout-log.md"
    heldout.check_read("claim", ["p-1"], path=log)  # no file: nothing read yet
    with pytest.raises(ValueError):
        heldout.log_read("10", "x", "claim", "4B", ["p-1"], "a | b", date="2026-12-18", path=log)
    assert not log.exists()


def test_a_damaged_row_is_refused(tmp_path):
    log = tmp_path / "heldout-log.md"
    log.write_text(heldout.HEADER + "\n" + heldout.RULE + "\n| 10 | only three |\n", encoding="utf-8")
    with pytest.raises(ValueError):
        heldout.rows(log)


def test_held_out_draws_are_fixed_answerable_and_nested():
    pool = optimise.heldout_pool()
    items = optimise.heldout_items(20)
    assert len(pool) == 40 and len(items) == 20
    assert all(i["split"] == "held-out" and i["kind"] == "policy" for i in pool)
    assert {i["item_id"] for i in items} <= {i["item_id"] for i in pool}
    assert [i["item_id"] for i in pool] == sorted(i["item_id"] for i in pool)  # item-ID order
    assert [i["item_id"] for i in optimise.heldout_items(20)] == [i["item_id"] for i in items]  # same draw each time


def test_a_recording_with_no_calls_is_a_clear_miss():
    with pytest.raises(replay.ReplayMiss, match="has no calls yet"):
        optimise.open_recording("no-such-run")
    with pytest.raises(replay.ReplayMiss, match="has no calls yet"):
        optimise.replay_gepa("no-such-run")
