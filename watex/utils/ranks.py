"""Rank tests that stay exact with few samples and equal values."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.special import gammaln

from ..api.typing import NDArray

# Above this number of samples, the normal law is close enough.
_EXACT = 60
_DRAWS = 4000


def compare_ranks(a: NDArray, b: NDArray) -> float:
    """Return the p-value of two groups, on both sides."""
    ranks = stats.rankdata(np.r_[a, b])
    n, total = len(a), len(ranks)
    seen = abs(ranks[:n].sum() - n * (total + 1) / 2)
    if total > _EXACT:
        spread = np.sqrt(n * len(b) * ranks.var() / (total - 1))
        return _normal(seen, spread)
    # Equal values share a rank that ends with .5, so all are doubled.
    ways = np.zeros((n + 1, int(2 * ranks.sum()) + 1))
    ways[0, 0] = 1.0
    for rank in (2 * ranks).astype(int):
        # The copy keeps each sample from being taken twice.
        ways[1:, rank:] += ways[:-1, : ways.shape[1] - rank].copy()
    sums = np.arange(ways.shape[1]) / 2
    far = np.abs(sums - n * (total + 1) / 2) >= seen - 1e-9
    return float(min(1.0, ways[n, far].sum() / ways[n].sum()))


def compare_pairs(change: NDArray) -> float:
    """Return the p-value of the changes of the same stations."""
    change = change[change != 0]
    if not len(change):
        return 1.0
    ranks = stats.rankdata(np.abs(change))
    middle = ranks.sum() / 2
    seen = abs(ranks[change > 0].sum() - middle)
    if len(change) > _EXACT:
        return _normal(seen, np.sqrt((ranks**2).sum() / 4))
    ways = np.ones(1)
    for rank in (2 * ranks).astype(int):
        ways = np.r_[ways, np.zeros(rank)]
        ways[rank:] += ways[: len(ways) - rank].copy()
    far = np.abs(np.arange(len(ways)) / 2 - middle) >= seen - 1e-9
    return float(min(1.0, ways[far].sum() / ways.sum()))


def _normal(seen: float, spread: float) -> float:
    if spread == 0:
        return 1.0
    z = max(seen - 0.5, 0) / spread
    return float(2 * stats.norm.sf(z))


@lru_cache(maxsize=512)
def _tail(n: int, m: int, paired: bool) -> NDArray:
    """Return the chance of a statistic of 0, up to 1, up to 2...

    It is the number of pairs in the wrong order, or the sum of the
    ranks on one side.
    """
    if paired:
        ways = np.ones(1)
        for rank in range(1, n + 1):
            ways = np.r_[ways, np.zeros(rank)]
            ways[rank:] += ways[: len(ways) - rank].copy()
    else:
        ways = np.zeros((n + 1, n * m + 1))
        ways[0, 0] = 1.0
        for place in range(n + m):
            # The k-th sample taken at this place passes place - k.
            for k in range(min(n - 1, place), -1, -1):
                step = place - k
                if step <= n * m:
                    ways[k + 1, step:] += ways[
                        k, : ways.shape[1] - step
                    ]
        ways = ways[n]
    return np.cumsum(ways / ways.sum())


def lowest_p(n: int, m: int, *, paired: bool = False) -> float:
    """Return the smallest p-value that these samples can give."""
    if paired:
        return float(2.0 ** (1 - n))
    log = gammaln(n + 1) + gammaln(m + 1) - gammaln(n + m + 1)
    return float(min(1.0, 2 * np.exp(log)))


def count_out(n: int, m: int, alpha: float, *, paired=False) -> int:
    """Return how many differences to leave out at each end.

    With 0, the samples are too few for an interval.
    """
    if n + (0 if paired else m) <= _EXACT:
        tail = _tail(n, m, paired)
        return int(np.searchsorted(tail, alpha / 2, side="right"))
    if paired:
        middle = n * (n + 1) / 4
        spread = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    else:
        middle = n * m / 2
        spread = np.sqrt(n * m * (n + m + 1) / 12)
    z = stats.norm.isf(alpha / 2)
    return max(int(np.floor(middle - z * spread)), 0)


def all_differences(
    a: NDArray, b: NDArray, *, paired: bool = False
) -> NDArray:
    """Return the sorted differences whose middle is the estimate."""
    if not paired:
        return np.sort(np.subtract.outer(a, b), axis=None)
    change = a - b
    first, second = np.triu_indices(len(change))
    return np.sort((change[first] + change[second]) / 2)


def chance_to_see(
    size: float, n: int, m: int, alpha: float, *, paired: bool = False
) -> float:
    """Return the chance that the test finds a difference.

    ``size`` is in standard deviations, of each group or of the
    changes of the stations.
    """
    if lowest_p(n, m, paired=paired) > alpha:
        return 0.0
    if n + (0 if paired else m) > _EXACT:
        return _far_chance(size, n, m, alpha, paired)
    out = count_out(n, m, alpha, paired=paired)
    statistic = _draw(n, m, paired)(size)
    top = n * (n + 1) / 2 if paired else n * m
    return float(np.mean((statistic < out) | (statistic > top - out)))


@lru_cache(maxsize=64)
def _draw(n: int, m: int, paired: bool) -> Callable:
    """Draw samples once, so that the chance grows with the size."""
    random = np.random.default_rng(0)
    first = random.normal(size=(_DRAWS, n))
    if paired:

        def ranks_above(size: float) -> NDArray:
            moved = first + size
            ranks = np.abs(moved).argsort(1).argsort(1) + 1
            return (ranks * (moved > 0)).sum(1)

        return ranks_above
    second = random.normal(size=(_DRAWS, m))

    def pairs_above(size: float) -> NDArray:
        both = np.concatenate([first + size, second], axis=1)
        ranks = both.argsort(1).argsort(1) + 1
        return ranks[:, :n].sum(1) - n * (n + 1) / 2

    return pairs_above


def _far_chance(size, n, m, alpha, paired) -> float:
    """Noether (1987): the normal law, for many samples."""
    if paired:
        gain = stats.norm.cdf(size * np.sqrt(2)) - 0.5
        scale = np.sqrt(3 * n)
    else:
        gain = stats.norm.cdf(size / np.sqrt(2)) - 0.5
        scale = np.sqrt(12 * n * m / (n + m))
    z = stats.norm.isf(alpha / 2)
    return float(stats.norm.cdf(scale * gain - z))


@lru_cache(maxsize=512)
def smallest_seen(
    n: int, m: int, alpha: float, power: float, *, paired: bool
) -> float:
    """Return the size that the test finds with this chance."""
    if lowest_p(n, m, paired=paired) > alpha:
        return float("nan")
    low, high = 0.0, 8.0
    if chance_to_see(high, n, m, alpha, paired=paired) < power:
        return float("nan")
    for _ in range(12):
        size = (low + high) / 2
        if chance_to_see(size, n, m, alpha, paired=paired) < power:
            low = size
        else:
            high = size
    return high


def samples_needed(
    size: float, alpha: float, power: float, *, paired: bool
) -> int:
    """Return the number of samples of each of two equal groups."""

    def enough(n: int) -> bool:
        found = chance_to_see(size, n, n, alpha, paired=paired)
        return found >= power

    high = 2
    while not enough(high):
        high *= 2
        if high > 1_000_000:
            return high
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


def correct(p_values: NDArray, correction: str) -> NDArray:
    """Correct the p-values for their number. NaN are not counted."""
    out = np.full(len(p_values), np.nan)
    known = np.flatnonzero(np.isfinite(p_values))
    if not len(known):
        return out
    order = known[np.argsort(p_values[known], kind="stable")]
    sorted_p, count = p_values[order], len(order)
    rank = np.arange(count)
    if correction == "holm":
        found = np.maximum.accumulate(sorted_p * (count - rank))
    else:
        found = sorted_p * count / (rank + 1)
        found = np.minimum.accumulate(found[::-1])[::-1]
    out[order] = np.minimum(found, 1.0)
    return out
