"""Limits for drinking and for irrigation.

Drinking: World Health Organization, Guidelines for drinking-water
quality, fourth edition incorporating the first, second and third
addenda (2026), chapters 7, 8 and 10. Irrigation: Ayers and Westcot,
Water quality for agriculture, FAO Irrigation and Drainage Paper 29
(1985), tables 1, 21, 28 and 30.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..api.typing import NDArray

# Guideline values for health (mg/L).
HEALTH = {
    "antimony": 0.02,
    "arsenic": 0.01,
    "barium": 1.3,
    "boron": 2.4,
    "cadmium": 0.003,
    "chromium": 0.05,
    "copper": 2.0,
    "fluoride": 1.5,
    "lead": 0.01,
    "manganese": 0.08,
    "mercury": 0.006,
    "nickel": 0.07,
    "nitrate": 50.0,
    "nitrite": 3.0,
    "selenium": 0.04,
    "uranium": 0.03,
}
# WHO sets no health limit here: above these values people may refuse
# the water, or it leaves stains and scale (mg/L, NTU for turbidity).
ACCEPTABILITY = {
    "aluminium": 0.2,
    "ammonium": 1.5,
    "chloride": 250.0,
    "hardness": 200.0,
    "iron": 0.3,
    "sodium": 200.0,
    "sulfate": 250.0,
    "tds": 1000.0,
    "turbidity": 4.0,
    "zinc": 3.0,
}
PH_RANGE = (6.5, 8.5)
# Trace elements for a water used all the time on the same field, with
# 10,000 m3 for each hectare and each year (mg/L).
IRRIGATION = {
    "aluminium": 5.0,
    "arsenic": 0.1,
    "beryllium": 0.1,
    "cadmium": 0.01,
    "chromium": 0.1,
    "cobalt": 0.05,
    "copper": 0.2,
    "fluoride": 1.0,
    "iron": 5.0,
    "lead": 5.0,
    "lithium": 2.5,
    "manganese": 0.2,
    "molybdenum": 0.01,
    "nickel": 0.2,
    "selenium": 0.02,
    "vanadium": 0.1,
    "zinc": 2.0,
}
#: Water that the limits above suppose (mm/year).
IRRIGATION_DEPTH = 1000.0
# What cattle can drink (mg/L, µS/cm for the conductivity). The paper
# gives nitrate and nitrite as nitrogen: 100 and 10 mg/L.
LIVESTOCK = {
    "aluminium": 5.0,
    "arsenic": 0.2,
    "beryllium": 0.1,
    "boron": 5.0,
    "cadmium": 0.05,
    "chromium": 1.0,
    "cobalt": 1.0,
    "conductivity": 8000.0,
    "copper": 0.5,
    "fluoride": 2.0,
    "lead": 0.1,
    "manganese": 0.05,
    "mercury": 0.01,
    "nitrate": 100.0 * 62.004 / 14.007,
    "nitrite": 10.0 * 46.005 / 14.007,
    "selenium": 0.05,
    "vanadium": 0.1,
    "zinc": 24.0,
}
USES = ("drinking", "irrigation", "livestock", "discharge")

_LEVELS = np.array(["none", "moderate", "severe"], dtype=object)
# Limits of the SAR, and conductivity (dS/m) under which the soil
# takes the water badly: moderate, then severe.
_SAR = (3, 6, 12, 20)
_MODERATE = np.array([0.7, 1.2, 1.9, 2.9, 5.0])
_SEVERE = np.array([0.2, 0.3, 0.5, 1.3, 2.9])


def irrigation_table(
    conductivity: NDArray[np.float64],
    tds: NDArray[np.float64],
    sar: NDArray[np.float64],
    chloride: NDArray[np.float64],
    boron: NDArray[np.float64],
) -> pd.DataFrame:
    """Return the restriction on use of each sample, by problem.

    ``conductivity`` is in dS/m, ``chloride`` in meq/L and the others
    in mg/L.
    """
    salinity = _grade(conductivity, 0.7, 3.0)
    by_solids = _grade(tds, 450, 2000)
    unknown = np.isnan(conductivity)
    salinity[unknown] = by_solids[unknown]
    band = np.searchsorted(_SAR, sar, side="left").clip(max=4)
    soil = np.where(
        conductivity < _SEVERE[band],
        2,
        np.where(conductivity < _MODERATE[band], 1, 0),
    )
    infiltration = _LEVELS[soil]
    infiltration[np.isnan(sar) | unknown] = ""
    return pd.DataFrame(
        {
            "salinity": salinity,
            "infiltration": infiltration,
            "sodium": _grade(sar, 3, 9),
            "chloride": _grade(chloride, 4, 10),
            "boron": _grade(boron, 0.7, 3.0),
        }
    )


def _grade(
    values: NDArray[np.float64], moderate: float, severe: float
) -> NDArray[np.object_]:
    grade = (values >= moderate).astype(int) + (values > severe)
    out = _LEVELS[grade]
    out[np.isnan(values)] = ""
    return out
