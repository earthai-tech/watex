"""Limits of toxicity for sediment and suspended matter.

MacDonald, D. D., Ingersoll, C. G., Berger, T. A. (2000). Development
and evaluation of consensus-based sediment quality guidelines for
freshwater ecosystems. Archives of Environmental Contamination and
Toxicology, 39, 20-31. https://doi.org/10.1007/s002440010075
"""

from __future__ import annotations

from ..utils.validation import normalize_name

# Below the first value (TEC) harmful effects are not expected; above
# the second one (PEC) they are frequent. In mg/kg of dry matter.
LIMITS: dict[str, tuple[float, float]] = {
    "arsenic": (9.79, 33.0),
    "cadmium": (0.99, 4.98),
    "chromium": (43.4, 111.0),
    "copper": (31.6, 149.0),
    "lead": (35.8, 128.0),
    "mercury": (0.18, 1.06),
    "nickel": (22.7, 48.6),
    "zinc": (121.0, 459.0),
    "anthracene": (0.0572, 0.845),
    "fluorene": (0.0774, 0.536),
    "naphthalene": (0.176, 0.561),
    "phenanthrene": (0.204, 1.17),
    "benzo[a]anthracene": (0.108, 1.05),
    "benzo[a]pyrene": (0.150, 1.45),
    "chrysene": (0.166, 1.29),
    "fluoranthene": (0.423, 2.23),
    "pyrene": (0.195, 1.52),
    "total PAH": (1.61, 22.8),
    "total PCB": (0.0598, 0.676),
    "chlordane": (0.00324, 0.0176),
    "dieldrin": (0.0019, 0.0618),
    "endrin": (0.00222, 0.207),
    "lindane": (0.00237, 0.00499),
    "heptachlor epoxide": (0.00247, 0.016),
    "total DDT": (0.00528, 0.572),
}
_OTHER_NAMES = {
    "total PAH": ("pah", "pahs", "totalpahs", "sumpah", "hap"),
    "total PCB": ("pcb", "pcbs", "totalpcbs", "sumpcb"),
    "benzo[a]anthracene": ("benzoaanthracene", "benzaanthracene"),
    "benzo[a]pyrene": ("benzoapyrene", "bap"),
}


def _key(name: str) -> str:
    return "".join(c for c in normalize_name(name) if c.isalnum())


_BY_KEY = {_key(n): n for n in LIMITS} | {
    key: name for name, keys in _OTHER_NAMES.items() for key in keys
}


def limits_of(name: str) -> tuple[float, float] | None:
    """Return the two limits of a substance, or None."""
    known = _BY_KEY.get(_key(name))
    return None if known is None else LIMITS[known]
