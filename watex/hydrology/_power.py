"""Power laws with errors that grow with the value."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..api.typing import NDArray

# Part of the values inside the intervals.
LEVEL = 0.90
TAILS = (0.5 - LEVEL / 2, 0.5 + LEVEL / 2)


@dataclass(frozen=True)
class PowerLaw:
    """``y = a * x**b``, with another power above a limit.

    ``slopes`` has one value, or two if ``limit`` is finite. The two
    parts meet at the limit.
    """

    level: float
    slopes: tuple[float, ...]
    limit: float
    residuals: NDArray

    def log_predict(self, x: NDArray) -> NDArray:
        """Return ln(y), without the correction of the mean."""
        lx = np.log(x)
        out = self.level + self.slopes[0] * lx
        if len(self.slopes) > 1:
            more = self.slopes[1] - self.slopes[0]
            out = out + more * np.maximum(lx - np.log(self.limit), 0)
        return out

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


def fit_power(
    x: NDArray,
    y: NDArray,
    *,
    slope: float | None = None,
    limit: float | None = None,
) -> PowerLaw:
    """Fit a power law with least squares on the logarithms."""
    lx, ly = np.log(x), np.log(y)
    if slope is not None:
        level = float(np.mean(ly - slope * lx))
        law = PowerLaw(level, (slope,), np.inf, ly[:0])
    else:
        parts = [np.ones_like(lx), lx]
        if limit is not None:
            parts.append(np.maximum(lx - np.log(limit), 0))
        found = np.linalg.lstsq(np.column_stack(parts), ly, rcond=None)
        c = found[0]
        slopes = (float(c[1]),)
        if limit is not None:
            slopes += (float(c[1] + c[2]),)
        law = PowerLaw(float(c[0]), slopes, limit or np.inf, ly[:0])
    residuals = ly - law.log_predict(x)
    return PowerLaw(law.level, law.slopes, law.limit, residuals)


def fit_limit(x: NDArray, y: NDArray) -> PowerLaw:
    """Fit two parts, with the limit that fits the data best."""
    limits = np.unique(np.quantile(x, np.linspace(0.1, 0.95, 35)))
    limits = limits[(limits > x.min()) & (limits < x.max())]
    laws = [fit_power(x, y, limit=float(k)) for k in limits]
    return min(laws, key=lambda law: float(np.sum(law.residuals**2)))
