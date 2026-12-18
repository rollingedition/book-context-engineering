"""The rebuilt prompts of the recordings match their calls: the same token count and the same key, for every call."""
from lib import rebuild, replay


def test_every_checked_recording_rebuilds_exactly():
    for name, ids_of in rebuild.recordings().items():
        calls, count_bad, key_bad = replay.check_recording(name, ids_of)
        assert calls > 0, name
        assert (count_bad, key_bad) == (0, 0), name


def test_the_budget_recording_is_among_the_checked_ones():
    assert "budget-v0-4b" in rebuild.recordings()
