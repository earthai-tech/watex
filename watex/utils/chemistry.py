"""Dissolved ions: equivalent weights and units of analyses."""

from __future__ import annotations

__all__ = ["ANIONS", "CATIONS", "EQUIVALENT", "MOLAR"]

# Mass of one equivalent (mg/meq): molar mass over the charge.
CATIONS = {
    "calcium": 40.078 / 2,
    "magnesium": 24.305 / 2,
    "sodium": 22.990,
    "potassium": 39.098,
    "ammonium": 18.039,
}
ANIONS = {
    "bicarbonate": 61.016,
    "carbonate": 60.008 / 2,
    "chloride": 35.453,
    "sulfate": 96.06 / 2,
    "nitrate": 62.004,
    "nitrite": 46.005,
    "fluoride": 18.998,
}
EQUIVALENT = {**CATIONS, **ANIONS}
_CHARGES = {"calcium": 2, "magnesium": 2, "carbonate": 2, "sulfate": 2}
MOLAR = {n: w * _CHARGES.get(n, 1) for n, w in EQUIVALENT.items()}
