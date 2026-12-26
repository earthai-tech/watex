"""How far the rocks of a blast can fly."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from ..api.typing import NDArray
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import find_columns

#: Constant that A. Moore gives as careful for hard rock.
CAREFUL = 27.0
# What is known before a record, in natural logarithms: the farthest
# rock against the careful formula, the difference between sites, and
# from one blast to another. See docs/scripts/check_blast_zones.py.
_LEVEL, _SITE, _SCATTER, _WORTH = -0.6, 0.75, 0.45, 20
# Density of the explosive, when it is not given: the heavy one.
_DENSITY = 1.2
_DESIGN = ["burden", "stemming"]
_HOLE = ["charge_per_metre", "diameter", "density", "charge"]


class Throw(NamedTuple):
    """Law of the farthest rock, against the careful formula."""

    level: float
    error: float
    freedom: float

    def reach(self, far: Any, chance: float) -> Any:
        """Return the distance that one rock in ``1/chance`` passes."""
        times = stats.t.isf(chance, self.freedom)
        return far * np.exp(self.level + times * self.error)

    def chance(self, far: float, distance: Any) -> NDArray:
        """Return the chance that a rock goes farther than this."""
        away = np.log(np.maximum(np.asarray(distance, float), 1e-3))
        away = (away - np.log(far) - self.level) / self.error
        return stats.t.sf(away, self.freedom)


def careful_throw(design: pd.DataFrame) -> NDArray:
    """Return the farthest throw of the careful formula (m).

    The rock leaves by the shortest way: the burden to the front, or
    the stemming to the top.
    """
    least = design[_DESIGN].min(axis=1).to_numpy()
    scaled = np.sqrt(design["charge_per_metre"].to_numpy()) / least
    return CAREFUL**2 / 9.8 * scaled**2.6


def learn_throw(throws: pd.DataFrame | None) -> Throw:
    """Correct what is known with the records of the site."""
    y = np.empty(0)
    if throws is not None:
        y = np.log(
            throws["distance"].to_numpy() / careful_throw(throws)
        )
    weight = (_SCATTER / _SITE) ** 2
    total = weight + len(y)
    level = (weight * _LEVEL + y.sum()) / total
    squares = (
        _WORTH * _SCATTER**2
        + ((y - level) ** 2).sum()
        + weight * (level - _LEVEL) ** 2
    )
    freedom = _WORTH + len(y)
    error = np.sqrt(squares / freedom * (1 + 1 / total))
    return Throw(float(level), float(error), freedom)


def read_design(
    name: str, design: Any, log: list[str], *, extra: list[str]
) -> pd.DataFrame:
    """Return the holes of each blast, checked."""
    if isinstance(design, dict):
        try:
            design = pd.DataFrame(design)
        except ValueError:
            design = pd.DataFrame([design])
    if not isinstance(design, pd.DataFrame):
        raise ValidationError(
            f"`{name}` must be a table or a dict. Got "
            f"{type(design).__name__}."
        )
    found, notes = find_columns(design, [*_DESIGN, *extra], _HOLE)
    log.extend(notes)
    table = pd.DataFrame(
        {n: pd.to_numeric(design[c]) for n, c in found.items()}
    ).reset_index(drop=True)
    if not len(table):
        raise SurveyError(f"`{name}` is empty.")
    if "charge_per_metre" not in table:
        if "diameter" not in table:
            raise SurveyError(
                f"`{name}` needs `charge_per_metre` (kg/m), or the "
                "`diameter` of the holes (mm)."
            )
        if "density" not in table:
            table["density"] = _DENSITY
            log.append(
                f"The density of the explosive is not in `{name}`. "
                f"{_DENSITY:g} is used, a heavy one. ANFO has about "
                "0.85."
            )
        table["charge_per_metre"] = (
            np.pi / 4 * table["diameter"] ** 2 * table["density"] / 1e3
        )
    if "diameter" in table and (table["diameter"] < 20).any():
        raise ValidationError(
            f"The `diameter` of `{name}` must be in mm. Got "
            f"{table['diameter'].min():g}."
        )
    if not (table > 0).all(axis=None):
        raise ValidationError(
            f"Each value of `{name}` must be over 0. Look for an "
            "empty one."
        )
    return table
