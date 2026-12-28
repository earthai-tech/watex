"""Hide some measurements, and predict them from the others."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from ...exceptions import SurveyError
from ...forward import make_solver

if TYPE_CHECKING:
    from ._section import ERT

# Fewer hidden measurements than this say little.
_LEAST = 5


def predict_hidden(
    ert: ERT, part: float, random_state: Any
) -> pd.DataFrame:
    """Return the measurements hidden, and what the others expect."""
    from ._section import ERT

    survey = ert.survey_
    count = round(part * len(survey))
    if count < _LEAST:
        raise SurveyError(
            f"{count} hidden measurements say nothing. Hide a larger "
            "`part`, or use a line with more measurements."
        )
    rng = check_random_state(random_state)
    hidden = np.zeros(len(survey), dtype=bool)
    hidden[rng.permutation(len(survey))[:count]] = True
    # IP and SIP find the resistivity in the same way.
    names = inspect.signature(ERT).parameters
    rest = ERT(**{name: getattr(ert, name) for name in names})
    rest.fit(survey.select(~hidden))

    survey = survey.select(hidden)
    solver = make_solver(ert.solver, rest.mesh_, survey)
    expected = solver.response(
        rest.section_["resistivity"].to_numpy()[rest.blocks_.cell]
    )
    measured = (
        survey.data["resistance"].to_numpy() * solver.geometric_factor
    )
    place = survey.pseudo_position()
    return pd.DataFrame(
        {
            "x": place["x"].to_numpy(),
            "depth": place["depth"].to_numpy(),
            "measured": measured,
            "expected": expected,
            "difference": 100 * np.abs(expected / measured - 1),
        }
    )
