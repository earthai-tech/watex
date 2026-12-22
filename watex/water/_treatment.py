"""Treatments for each substance, and how far they usually go.

Most values come from the World Health Organization, Guidelines for
drinking-water quality (2026), annex 5 and chapter 12: "more than 80%"
is taken as 80 and "more than 50%" as 50. The reachable value is for a
good water and a well run plant. Fluoride with bone char comes from
Feenstra et al. (2007), IGRAC report SP 2007-1.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

SCALES = ("home", "village", "plant")
_NAN = float("nan")


class _Method(NamedTuple):
    #: Smallest supply where it is usual.
    scale: str
    #: 1 is the easiest to run.
    effort: int
    caution: str


_RO = "reverse osmosis"
_ALUMINA = "activated alumina"
_ANION = "anion exchange"
_CATION = "cation exchange"
_LIME = "lime softening"
_COAGULATION = "coagulation and filtration"
_OXIDATION = "aeration and filtration"
_BLEND = "mixing with a better water"
_PIPES = "less corrosion, better pipes"
_CLOG = "Remove iron, manganese and turbidity first. "

METHODS = {
    "boiling": _Method(
        "home", 1, "It does not remove chemicals; nitrate rises."
    ),
    "chlorination": _Method(
        "home", 1, "Clear water only: below 1 NTU, or at most 5."
    ),
    "ultraviolet light": _Method(
        "home", 2, "Clear water only. It protects no stored water."
    ),
    "ceramic filter": _Method(
        "home", 1, "Weak against viruses. Clean it often."
    ),
    _OXIDATION: _Method(
        "home", 1, "Slow below pH 7, above all for manganese."
    ),
    "limestone filter": _Method(
        "home", 1, "It also makes the water a little harder."
    ),
    "bone char filter": _Method(
        "home", 2, "Replace it in time. Ask the users first."
    ),
    "settling and filtration": _Method(
        "home", 1, "Very fine clay needs coagulation."
    ),
    _BLEND: _Method(
        "village", 1, "It needs a second source, analysed too."
    ),
    _PIPES: _Method(
        "home", 2, "Sample at the tap and at the borehole to be sure."
    ),
    _ALUMINA: _Method(
        "home",
        2,
        "Best near pH 5.5. The waste of its regeneration is toxic.",
    ),
    _COAGULATION: _Method(
        "village", 2, "It needs a steady dose and leaves a sludge."
    ),
    _ANION: _Method(
        "village", 3, _CLOG + "Sulfate takes the place of others."
    ),
    _CATION: _Method("home", 2, _CLOG + "It adds sodium."),
    _LIME: _Method(
        "plant", 3, "It leaves a sludge and a high pH to correct."
    ),
    "biological treatment": _Method(
        "plant", 3, "Disinfect after it, and follow nitrite."
    ),
    _RO: _Method(
        "home", 3, _CLOG + "It needs power and wastes salty water."
    ),
    "acid or carbon dioxide": _Method(
        "plant", 2, "It needs a trained operator."
    ),
    "better control of coagulation": _Method(
        "plant", 2, "Usual where aluminium salts are used."
    ),
}

# Substance: {method: (usual removal in %, value reached in mg/L)}.
# NaN where the sources give no figure.
_SALTS = {_RO: (_NAN, _NAN), _BLEND: (_NAN, _NAN)}
_NITRATE = {
    _ANION: (80, 13),
    _RO: (80, 13),
    "biological treatment": (80, 13),
    _BLEND: (_NAN, _NAN),
}
_METAL = {_PIPES: (_NAN, _NAN)}
OPTIONS: dict[str, dict[str, tuple[float, float]]] = {
    "aluminium": {"better control of coagulation": (_NAN, _NAN)},
    "ammonium": {
        "biological treatment": (_NAN, _NAN),
        "chlorination": (_NAN, _NAN),
    },
    "antimony": _METAL,
    "arsenic": {
        _ALUMINA: (80, 0.005),
        _COAGULATION: (50, 0.005),
        _ANION: (80, 0.005),
        _LIME: (50, 0.005),
        _RO: (80, 0.005),
    },
    "barium": {_CATION: (_NAN, 1.0), _LIME: (_NAN, 1.0)},
    "boron": {_BLEND: (_NAN, _NAN), _RO: (_NAN, _NAN)},
    "cadmium": {_COAGULATION: (80, 0.002), _LIME: (80, 0.002)},
    "chloride": _SALTS,
    "chromium": {_COAGULATION: (_NAN, 0.015)},
    "copper": _METAL,
    "e_coli": {
        "boiling": (99.9999, 0),
        "chlorination": (99.9, 0),
        "ultraviolet light": (99.9, 0),
        "ceramic filter": (99, 0),
    },
    "fluoride": {
        "bone char filter": (_NAN, 1.0),
        _ALUMINA: (80, 1.0),
        _COAGULATION: (50, _NAN),
        _RO: (80, 1.0),
    },
    "hardness": {_CATION: (_NAN, _NAN), _LIME: (_NAN, _NAN)},
    "iron": {_OXIDATION: (_NAN, _NAN)},
    "lead": _METAL,
    "manganese": {
        _OXIDATION: (_NAN, 0.05),
        _CATION: (_NAN, _NAN),
        _RO: (80, 0.01),
    },
    "mercury": {_COAGULATION: (80, 0.001)},
    "nickel": {
        _PIPES: (_NAN, _NAN),
        _COAGULATION: (_NAN, 0.02),
        _CATION: (_NAN, _NAN),
    },
    "nitrate": _NITRATE,
    "nitrate + nitrite": _NITRATE,
    "nitrite": {"chlorination": (80, 0.1)},
    "selenium": {
        _ALUMINA: (80, 0.01),
        _ANION: (80, 0.01),
        _RO: (80, 0.01),
    },
    "sodium": _SALTS,
    "sulfate": _SALTS,
    "tds": _SALTS,
    "turbidity": {
        "settling and filtration": (_NAN, _NAN),
        _COAGULATION: (_NAN, _NAN),
    },
    "uranium": {
        _ANION: (80, 0.001),
        _ALUMINA: (80, 0.001),
        _COAGULATION: (50, _NAN),
        _LIME: (50, _NAN),
        _RO: (80, _NAN),
    },
    "zinc": _METAL,
}
_ACID = {"limestone filter": (_NAN, _NAN)}
_BASIC = {"acid or carbon dioxide": (_NAN, _NAN)}
COLUMNS = (
    "site",
    "substance",
    "kind",
    "needed",
    "treatment",
    "removes",
    "enough",
    "also_treats",
    "caution",
)
# (treatment, limit passed in the same sample): why it does harm.
_NITRATE_RISES = "Avoid here: boiling concentrates the nitrate. "
_WORSE = {
    ("boiling", "nitrate"): _NITRATE_RISES,
    ("boiling", "nitrate + nitrite"): _NITRATE_RISES,
    (_CATION, "sodium"): "Avoid here: sodium is already too high. ",
}


def suggest(passed: pd.DataFrame, scale: str) -> pd.DataFrame:
    """Return the treatments of each limit passed, the best first.

    ``passed`` has one row for each limit passed. Its index is the
    number of the sample.
    """
    allowed = SCALES[: SCALES.index(scale) + 1]
    rows = []
    for sample, group in passed.groupby(level=0, sort=True):
        options = {
            line.substance: _options(line, allowed)
            for line in group.itertuples()
        }
        rows += [
            {"sample": sample, **_row(line, method, options)}
            for line in group.itertuples()
            for method in options[line.substance]
        ]
    table = pd.DataFrame(
        rows, columns=["sample", *COLUMNS, "others", "effort"]
    )
    # Keep the order of the limits passed: health first, the worst up.
    rank = {
        key: i
        for i, key in enumerate(
            zip(passed.index, passed["substance"], strict=True)
        )
    }
    table["rank"] = [
        rank[key]
        for key in zip(
            table["sample"], table["substance"], strict=True
        )
    ]
    # "to test" is not worse than "yes": no figure was published.
    table["grade"] = table["enough"].isin(["no", "avoid"])
    table = table.sort_values(
        ["sample", "rank", "grade", "others", "effort"], kind="stable"
    )
    return table[list(COLUMNS)].reset_index(drop=True)


def _row(line, method: str, options: dict[str, dict]) -> dict:
    """Return one treatment of one limit passed."""
    usual = options[line.substance][method]
    also = [
        other
        for other, known in options.items()
        if other != line.substance and method in known
    ]
    harm = [_WORSE.get((method, other), "") for other in options]
    harm = max(harm, key=len)
    return {
        "site": line.site,
        "substance": line.substance,
        "kind": line.kind,
        "needed": _needed(line),
        "treatment": method,
        "removes": usual[0],
        "enough": "avoid" if harm else _enough(line, usual),
        "also_treats": ", ".join(also),
        "caution": harm + METHODS[method].caution,
        "others": -len(also),
        "effort": METHODS[method].effort,
    }


def _options(line, allowed: tuple[str, ...]) -> dict:
    if line.substance == "ph":
        known = _ACID if line.value < line.limit else _BASIC
    else:
        known = OPTIONS[line.substance]
    return {
        m: v for m, v in known.items() if METHODS[m].scale in allowed
    }


def _needed(line) -> float:
    """Return the part to remove (%)."""
    if line.substance == "ph":
        return _NAN
    return 100 * (1 - line.limit / line.value)


def _enough(line, usual: tuple[float, float]) -> str:
    """Say if the usual performance brings the water to its limit."""
    removes, reached = usual
    if line.substance == "e_coli":
        # A count left below 1 in 100 mL is none.
        left = line.value * (1 - removes / 100)
        return "yes" if left < 1 else "no"
    if reached > line.limit and line.substance != "nitrate + nitrite":
        return "no"
    if np.isnan(removes):
        return "to test"
    return "yes" if removes >= _needed(line) else "no"
