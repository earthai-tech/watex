"""Ohmic area: how far the ground is from fresh, unfractured rock."""

from __future__ import annotations

import numpy as np

from ...api.typing import NDArray


def ohmic_area(
    ab2: NDArray, resistivity: NDArray, start: float
) -> tuple[float, float]:
    """Return the ohmic area and its ratio, from 0 to 1.

    The basement line goes up at 45 degrees from the curve at
    ``start``, on logarithmic axes. The area is between this line and
    the curve, where the curve is lower. The curve is straight between
    two spacings on these axes, so the integral is exact.

    Parameters
    ----------
    ab2 : ndarray
        Increasing half spacings (m).
    resistivity : ndarray
        Apparent resistivity (ohm.m).
    start : float
        Spacing where the line starts, between two values of ``ab2``.
    """
    log_x, log_y = np.log(ab2), np.log(resistivity)
    after = ab2 > start
    first = np.interp(np.log(start), log_x, log_y)
    x = np.append(np.log(start), log_x[after])
    # Height of the curve over the line, on logarithmic axes.
    gap = np.append(first, log_y[after]) - x
    gap -= gap[0]
    slope = np.exp(first) / start

    area = 0.0
    for i in range(len(x) - 1):
        (a, b), (low, high) = x[i : i + 2], gap[i : i + 2]
        if low >= 0 and high >= 0:
            continue
        rate = (high - low) / (b - a)
        if low > 0:
            a, low = a - low / rate, 0.0
        elif high > 0:
            b = a - low / rate
        # Integral of the line minus the curve, both powers of l.
        area += (np.exp(2 * b) - np.exp(2 * a)) / 2
        area -= _power(rate, a, b, low)
    line = (ab2[-1] ** 2 - start**2) / 2
    return float(max(slope * area, 0.0)), float(max(area / line, 0.0))


def _power(rate: float, a: float, b: float, low: float) -> float:
    """Integrate ``l * exp(low + rate * (log(l) - a))``."""
    power = rate + 2
    if abs(power) * (b - a) < 1e-9:
        return float(np.exp(low + 2 * a) * (b - a))
    return float(
        np.exp(low + 2 * a) * np.expm1(power * (b - a)) / power
    )
