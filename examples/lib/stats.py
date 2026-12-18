"""Intervals over items, paired differences, and the printed forms (plan 7.2 and 7.3).

Every random draw comes from a named generator: rng(label) is seeded by the SHA-256 of the label and lib.SEED, so
each example has its own fixed stream and the same resamples on every run. Bootstrap over items, 2,000
resamples, percentile 95% interval. Paired differences use the same resampled items for both systems.
"""
from __future__ import annotations

import hashlib

import numpy as np

from lib import SEED

RESAMPLES = 2000


def rng(label: str) -> np.random.Generator:
    """The named generator for one label. Two labels give two independent, fixed streams."""
    digest = hashlib.sha256(f"{SEED}/{label}".encode("utf-8")).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "big")))


def _resample_indexes(n: int, label: str) -> np.ndarray:
    if n < 1:
        raise ValueError("an interval needs at least one item")
    return rng(label).integers(0, n, size=(RESAMPLES, n))


def _percentile(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5], method="linear")
    return float(lo), float(hi)


def rate_interval(correct, label: str) -> tuple[float, float, float]:
    """The rate over items (0/1 values) with its 95% bootstrap interval: (rate, low, high)."""
    values = np.asarray(correct, dtype=float)
    idx = _resample_indexes(len(values), label)
    lo, hi = _percentile(values[idx].mean(axis=1))
    return float(values.mean()), lo, hi


def paired_difference(variant, baseline, label: str) -> tuple[float, float, float]:
    """Variant minus baseline over the same items, with the same resamples for both: (difference, low, high)."""
    a, b = np.asarray(variant, dtype=float), np.asarray(baseline, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired values need the same items in the same order")
    idx = _resample_indexes(len(a), label)
    lo, hi = _percentile((a[idx] - b[idx]).mean(axis=1))
    return float(a.mean() - b.mean()), lo, hi


def fmt_rate(rate: float, lo: float, hi: float, n: int, model: str, split: str) -> str:
    """0.725 (95% interval 0.650 to 0.790; n = 40; recorded 4B; dev)"""
    return f"{rate:.3f} (95% interval {lo:.3f} to {hi:.3f}; n = {n}; {model}; {split})"


def fmt_diff(diff: float, lo: float, hi: float, n: int, model: str, split: str) -> str:
    """+0.075 (95% interval -0.025 to 0.175; n = 40 paired; recorded 0.6B; dev).

    An interval that includes zero is printed as "no difference this run can detect at n = N", followed by the same
    figures (plan 7.2, as amended for chapter 2). The variant minus the baseline is printed; the prose names the baseline.
    """
    body = f"{diff:+.3f} (95% interval {lo:.3f} to {hi:.3f}; n = {n} paired; {model}; {split})"
    if lo <= 0.0 <= hi:
        return f"no difference this run can detect at n = {n}: {body}"
    return body
