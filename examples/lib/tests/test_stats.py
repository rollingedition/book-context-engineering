"""Named generators, intervals over items, paired differences and the printed forms."""
import numpy as np

from lib import stats


def test_named_generators_are_fixed_and_independent():
    a = stats.rng("build-a-context/dev").integers(0, 10**9, 5).tolist()
    assert a == stats.rng("build-a-context/dev").integers(0, 10**9, 5).tolist()
    assert a != stats.rng("build-a-context/other").integers(0, 10**9, 5).tolist()


def test_rate_interval_brackets_the_rate_and_is_fixed():
    correct = [1] * 29 + [0] * 11
    rate, lo, hi = stats.rate_interval(correct, "test/rate")
    assert rate == 29 / 40 and lo < rate < hi
    assert stats.rate_interval(correct, "test/rate") == (rate, lo, hi)


def test_all_correct_has_a_point_interval():
    assert stats.rate_interval([1, 1, 1], "test/point") == (1.0, 1.0, 1.0)


def test_paired_difference_of_identical_systems_shows_no_difference():
    same = [1, 0, 1, 1, 0]
    diff, lo, hi = stats.paired_difference(same, same, "test/same")
    assert diff == 0.0 and lo == 0.0 and hi == 0.0
    assert stats.fmt_diff(diff, lo, hi, 5, "recorded 0.6B", "dev") == \
        "no difference this run can detect at n = 5: +0.000 (95% interval 0.000 to 0.000; n = 5 paired; recorded 0.6B; dev)"


def test_printed_forms_match_the_plan_exactly():
    assert stats.fmt_rate(0.725, 0.650, 0.790, 40, "recorded 4B", "dev") == \
        "0.725 (95% interval 0.650 to 0.790; n = 40; recorded 4B; dev)"
    assert stats.fmt_diff(0.075, 0.2, 0.175 + 0.1, 40, "recorded 0.6B", "dev") == \
        "+0.075 (95% interval 0.200 to 0.275; n = 40 paired; recorded 0.6B; dev)"
    assert stats.fmt_diff(-0.1, -0.2, -0.05, 40, "recorded 0.6B", "dev").startswith("-0.100 (95% interval -0.200")


def test_empty_interval_is_an_error():
    try:
        stats.rate_interval([], "test/empty")
    except ValueError:
        return
    raise AssertionError("an empty interval must not be printed")
