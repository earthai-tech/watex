"""Leave out the measurements that no ground explains."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import clone

from ...exceptions import SurveyError

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._section import ERT

# The usual limit is this many median differences, never under 10 %.
_TIMES, _FLOOR = 5, 10.0
# Two measurements are neighbors under this many spacings.
_NEAR = 1.1
# A line that loses more than this has another problem.
_MOST = 0.3


def find_far(
    ert: ERT, most: float | None, keep_neighbors: bool
) -> tuple[NDArray[np.bool_], float]:
    """Return the measurements over the limit, and the limit (%)."""
    away = np.abs(ert.differences_)
    if most is None:
        most = max(_FLOOR, _TIMES * float(np.median(away)))
    far = away > most
    if not keep_neighbors:
        return far, most
    # A bad contact spoils one measurement. If a neighbor is as far
    # on the same side, the ground can be the cause.
    survey = ert.survey_
    place = survey.pseudo_position()[["x", "depth"]].to_numpy()
    pairs = cKDTree(place).query_pairs(
        _NEAR * survey.spacing, output_type="ndarray"
    )
    side = far * np.sign(ert.measured_ - ert.predicted_)
    one, other = pairs[side[pairs].prod(axis=1) > 0].T
    far[one] = far[other] = False
    return far, most


def trim_section(
    ert: ERT, most: float | None, keep_neighbors: bool, rounds: int
) -> ERT:
    """Return a new inversion without the far measurements."""
    out: Any = ert
    # SIP keeps all its frequencies apart.
    survey, total = ert._source(), ert.n_data_
    notes: list[str] = []
    left: list[Any] = []
    row = np.arange(total)
    for _ in range(rounds):
        far, limit = find_far(out, most, keep_neighbors)
        if not far.any():
            break
        if total - len(row) + far.sum() > _MOST * total:
            raise SurveyError(
                f"More than {_MOST:.0%} of the measurements are over "
                f"the limit of {limit:.3g}%. Look at them with "
                "plot('misfit') before you leave them out: the "
                "positions or the settings of the line can be wrong."
            )
        table = out.survey_.to_frame().loc[far]
        table = table.assign(
            row=row[far],
            difference=100
            * (out.measured_[far] / out.predicted_[far] - 1),
        )
        left.append(table)
        notes.append(f"{far.sum()} over {limit:.3g}%")
        survey, row = survey.select(~far), row[~far]
        out = clone(ert).fit(survey)
    if out is ert:
        out = clone(ert).fit(survey)
    return _tell(ert, out, left, notes)


def _tell(ert: ERT, out: ERT, left: list, notes: list[str]) -> ERT:
    """Write what was left out in the new model."""
    out._name = ert._name
    empty = (
        ert.survey_.to_frame()
        .iloc[:0]
        .assign(row=np.empty(0, dtype=int), difference=np.empty(0))
    )
    out.left_out_ = (
        pd.concat(left).set_index("row").sort_index()
        if left
        else empty.set_index("row")
    )
    count = len(out.left_out_)
    out.fit_log_.append(
        f"{count} of {ert.n_data_} measurements left out"
        + (f" ({', then '.join(notes)})" if notes else "")
        + f". The RMS was {_rms(ert):.1f}% with them, and is "
        f"{_rms(out):.1f}% without them, all counted alike."
    )
    return out


def _rms(ert: ERT) -> float:
    """Return the RMS (%) without less weight for the doubtful."""
    return float(np.sqrt(np.mean(ert.differences_**2)))
