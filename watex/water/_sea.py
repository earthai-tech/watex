"""Composition of sea water, and salinity from the conductivity.

Main ions: reference composition of standard sea water, for a
practical salinity of 35 (Millero et al., 2008). Traces: mean of the
oceans, from the periodic table of elements in the ocean of the
Monterey Bay Aquarium Research Institute (MBARI). Coastal water has
more metals than the open ocean.
"""

from __future__ import annotations

import numpy as np

from ..api.typing import ArrayLike, NDArray

# From mg/kg to mg/L, at 25 °C.
_DENSITY = 1.0233
_MAIN = {
    "sodium": 10781.45,
    "magnesium": 1283.72,
    "calcium": 412.08,
    "potassium": 399.10,
    "chloride": 19352.71,
    "sulfate": 2712.35,
    "bicarbonate": 104.81,
    "carbonate": 14.34,
    "fluoride": 1.30,
    "boron": 4.5,
}
_TRACES = {
    "aluminium": 30e-6,
    "antimony": 200e-6,
    "arsenic": 1200e-6,
    "barium": 15000e-6,
    "cadmium": 70e-6,
    "chromium": 210e-6,
    "copper": 150e-6,
    "iron": 30e-6,
    "lead": 2.7e-6,
    "manganese": 20e-6,
    "mercury": 0.14e-6,
    "nickel": 480e-6,
    "selenium": 155e-6,
    "uranium": 3200e-6,
    "zinc": 350e-6,
}
SEA = {n: v * _DENSITY for n, v in {**_MAIN, **_TRACES}.items()}
SEA_SALINITY = 35.0

# Practical salinity scale of 1978 (UNESCO).
_A = (0.0080, -0.1692, 25.3851, 14.0941, -7.0261, 2.7081)
_B = (0.0005, -0.0056, -0.0066, -0.0375, 0.0636, -0.0144)
_C = (0.6766097, 2.00564e-2, 1.104259e-4, -6.9698e-7, 1.0031e-9)
_STANDARD = 42914.0  # µS/cm, salinity of 35 at 15 °C


def salinity(conductivity: ArrayLike) -> NDArray[np.float64]:
    """Return the practical salinity from µS/cm at 25 °C.

    Below 2, it uses the extension of Hill et al. (1986).
    """
    warm = 25.0
    ratio = np.asarray(conductivity, dtype=float) / _STANDARD
    ratio = ratio / np.polynomial.polynomial.polyval(warm, _C)
    root = np.sqrt(ratio)
    change = (warm - 15) / (1 + 0.0162 * (warm - 15))
    first = np.polynomial.polynomial.polyval(root, _A)
    second = np.polynomial.polynomial.polyval(root, _B)
    found = first + change * second
    x, y = 400 * ratio, 100 * ratio
    low = _A[0] / (1 + 1.5 * x + x**2)
    low = low + _B[0] * change / (1 + np.sqrt(y) + y + y**1.5)
    return np.maximum(np.where(found < 2, found - low, found), 0.0)
