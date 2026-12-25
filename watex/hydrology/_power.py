"""Power laws with errors that grow with the value."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from ..api.typing import NDArray

# Part of the values inside the intervals.
LEVEL = 0.90
TAILS = (0.5 - LEVEL / 2, 0.5 + LEVEL / 2)


@dataclass(frozen=True)
class PowerLaw:
    """``y = a * x**b``, with another power above a limit.

    ``slopes`` has one value, or two if ``limit`` is finite. The two
    parts meet at the limit. In the last part, ``shift`` is taken off
    ``x`` before the power, which bends it on logarithmic axes.
    """

    level: float
    slopes: tuple[float, ...]
    limit: float
    residuals: NDArray
    shift: float = 0.0

    def log_predict(self, x: NDArray) -> NDArray:
        """Return ln(y), without the correction of the mean."""
        parts = _parts(x, self.limit, self.shift)
        return self.level + sum(
            slope * part
            for slope, part in zip(self.slopes, parts, strict=True)
        )

    @property
    def last_factor(self) -> float:
        """``a`` of the last part, for the mean of y."""
        out = self.level
        if len(self.slopes) > 1:
            out += self.slopes[0] * np.log(self.limit)
            out -= self.slopes[1] * np.log(self.limit - self.shift)
        return float(np.exp(out)) * self.smearing

    @property
    def smearing(self) -> float:
        """Mean of the errors, as a factor (Duan, 1983)."""
        return float(np.mean(np.exp(self.residuals)))

    def predict(self, x: NDArray) -> NDArray:
        """Return the mean of y, which a flux needs."""
        return np.exp(self.log_predict(x)) * self.smearing

    def interval(self, x: NDArray) -> tuple[NDArray, NDArray]:
        """Return the 90 percent interval of one new value."""
        middle = np.exp(self.log_predict(x))
        low, high = np.exp(np.quantile(self.residuals, TAILS))
        return middle * low, middle * high

    @property
    def error_factor(self) -> float:
        """Usual error, as a factor: 1.5 is 50 percent more or less."""
        return float(np.exp(np.sqrt(np.mean(self.residuals**2))))


def _parts(x: NDArray, limit: float, shift: float) -> list[NDArray]:
    """Return what each slope multiplies."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(limit):
        with np.errstate(divide="ignore"):
            return [np.log(np.where(x < shift, shift, x) - shift)]
    # A missing value stays missing in both.
    return [
        np.log(np.minimum(x, limit)),
        np.log((np.maximum(x, limit) - shift) / (limit - shift)),
    ]


def fit_power(
    x: NDArray,
    y: NDArray,
    *,
    slope: float | None = None,
    limit: float | None = None,
    shift: float = 0.0,
) -> PowerLaw:
    """Fit a power law with least squares on the logarithms."""
    lx, ly = np.log(x), np.log(y)
    end = np.inf if limit is None else limit
    if slope is not None:
        level = float(np.mean(ly - slope * lx))
        law = PowerLaw(level, (slope,), np.inf, ly[:0])
    else:
        table = [np.ones_like(lx), *_parts(x, end, shift)]
        found = np.linalg.lstsq(np.column_stack(table), ly, rcond=None)
        level, *slopes = (float(c) for c in found[0])
        law = PowerLaw(level, tuple(slopes), end, ly[:0], shift)
    residuals = ly - law.log_predict(x)
    return replace(law, residuals=residuals)


def fit_limit(x: NDArray, y: NDArray) -> PowerLaw:
    """Fit two parts, with the limit that fits the data best."""
    limits = np.unique(np.quantile(x, np.linspace(0.1, 0.95, 35)))
    limits = limits[(limits > x.min()) & (limits < x.max())]
    return _best(fit_power(x, y, limit=float(k)) for k in limits)


def fit_shift(x: NDArray, y: NDArray, law: PowerLaw) -> PowerLaw:
    """Bend the last part of a law, if this fits the data better."""
    parts = np.linspace(0, 0.95, 20)
    if len(law.slopes) == 1:
        shifts = float(np.min(x)) * parts
        return _best(fit_power(x, y, shift=float(s)) for s in shifts)
    near = np.unique(np.quantile(x, np.linspace(0.1, 0.95, 18)))
    near = np.append(near, law.limit)
    near = near[(near > np.min(x)) & (near < np.max(x))]
    best = _best(_bent(x, y, near, parts))
    # Look again, closer.
    around = best.limit * np.linspace(0.92, 1.08, 9)
    around = around[(around > np.min(x)) & (around < np.max(x))]
    part = best.shift / best.limit + np.linspace(-0.05, 0.05, 9)
    return _best([best, *_bent(x, y, around, part.clip(0, 0.95))])


def _bent(
    x: NDArray, y: NDArray, limits: NDArray, parts: NDArray
) -> list[PowerLaw]:
    """Try each limit with each shift, as a part of the limit."""
    return [
        fit_power(x, y, limit=float(k), shift=float(k * p))
        for k in limits
        for p in parts
    ]


def gain(simple: PowerLaw, better: PowerLaw, x: NDArray) -> float:
    """Say how much better a law fits, with the memory of a river.

    Values that follow each other are alike, so a long series says
    less than its length. This counts only the independent values.
    """
    both = _memory(better.residuals) * _memory(np.log(x))
    count = len(x) * (1 - both) / (1 + both)
    errors = [np.sum(m.residuals**2) for m in (simple, better)]
    return float(count * np.log(errors[0] / max(errors[1], 1e-300)))


def _memory(values: NDArray) -> float:
    """Return the likeness of each value with the next one."""
    v = values - values.mean()
    total = float(v @ v)
    return max(0.0, float(v[1:] @ v[:-1]) / total) if total else 0.0


def _best(laws: Iterable[PowerLaw]) -> PowerLaw:
    return min(laws, key=lambda law: float(np.sum(law.residuals**2)))
