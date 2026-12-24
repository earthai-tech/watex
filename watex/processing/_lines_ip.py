"""Steps for the polarization of a line: phase or chargeability."""

from __future__ import annotations

import numpy as np

from ..api.typing import NDArray
from ..exceptions import ValidationError
from ..survey._operation import find_windows
from ._lines_tools import IP_COLUMNS, LINES, gaps
from ._work import Option, Work, step

_COLUMN = Option(
    "column",
    "Value",
    "auto",
    "choice",
    choices={
        "auto": "The one that the inversion reads",
        "chargeability": "Chargeability (mV/V)",
        "phase": "Phase (mrad)",
    },
)
_SIZE = "mV/V or mrad"


def _find(work: Work, column: str) -> tuple[str, int]:
    """Return the column, and its sign for a polarized ground."""
    if column == "auto":
        column = next(c for c in IP_COLUMNS if c in work.table)
    if column not in work.table:
        raise ValidationError(f"These data have no {column}.")
    return column, IP_COLUMNS[column]


def _size(work: Work, column: str) -> NDArray:
    """Return a value that is positive for a polarized ground."""
    column, sign = _find(work, column)
    return sign * work.table[column].to_numpy(dtype=float)


@step(
    "ip_spikes",
    "Spikes of the polarization",
    group="Reject",
    kinds=LINES,
    options=(
        _COLUMN,
        Option(
            "times",
            "Limit",
            5.0,
            low=1,
            unit="times the usual gap",
            tip="Lower rejects more. The usual gap is measured on the "
            "line itself, and near each value.",
        ),
        Option(
            "least",
            "Smallest gap",
            2.0,
            low=0,
            unit=_SIZE,
            tip="A value that is closer than this to its neighbours "
            "is always kept.",
        ),
        Option("neighbours", "Neighbours", 8, "whole", low=5, high=50),
    ),
    needs=tuple(IP_COLUMNS),
)
def ip_spikes(
    work: Work,
    *,
    column: str,
    times: float,
    least: float,
    neighbours: int,
) -> str:
    """Reject a phase or a chargeability that is far from its
    neighbours on the pseudosection. Its resistivity goes too.
    """
    rows = np.flatnonzero(work.use)
    if len(rows) <= neighbours:
        return "Too few values to compare. Nothing changed."
    values = _size(work, column)[rows]
    gap, usual = gaps(work, rows, values, neighbours)
    limit = np.maximum(times * usual, least)
    count = work.reject(rows[np.abs(gap) > limit])
    return f"{count} spike(s) of {len(rows)} values rejected."


@step(
    "ip_limits",
    "Limits of the polarization",
    group="Reject",
    kinds=LINES,
    options=(
        _COLUMN,
        Option("low", "Least", None, unit=_SIZE, empty="no limit"),
        Option("high", "Most", None, unit=_SIZE, empty="no limit"),
    ),
    needs=tuple(IP_COLUMNS),
)
def ip_limits(
    work: Work, *, column: str, low: float | None, high: float | None
) -> str:
    """Reject a polarization that is too weak or too strong. The
    limits are positive for a polarized ground, also for the phase.
    """
    if low is None and high is None:
        raise ValidationError("Give `low`, `high` or both.")
    size = _size(work, column)
    outside = np.zeros(len(size), dtype=bool)
    if low is not None:
        outside |= size < low
    if high is not None:
        outside |= size > high
    return f"{work.reject(outside)} value(s) outside of the limits."


@step(
    "ip_sign",
    "Sign of the polarization",
    group="Correct",
    kinds=("line",),
    options=(
        _COLUMN,
        Option(
            "when",
            "Change it",
            "needed",
            "choice",
            choices={
                "needed": "If most values have the wrong sign",
                "always": "Always",
            },
        ),
    ),
    needs=tuple(IP_COLUMNS),
)
def ip_sign(work: Work, *, column: str, when: str) -> str:
    """Exchange the sign of the phase or the chargeability. In WATex, a
    polarized ground has a negative phase and a positive chargeability.
    """
    size = _size(work, column)[work.use]
    column, _ = _find(work, column)
    wrong = float((size < 0).mean())
    note = f"{wrong:.0%} of the {column} values had the wrong sign."
    # Noise alone gives half of them.
    if when == "needed" and wrong < 0.75:
        return f"{note} Nothing changed."
    work.table[column] *= -1
    if column == "chargeability":
        work.table[find_windows(work.table).index] *= -1
    return f"{note} All the signs were exchanged."


@step(
    "ip_shift",
    "Constant shift of the polarization",
    group="Correct",
    kinds=("line",),
    options=(
        _COLUMN,
        Option(
            "by",
            "Add",
            0.0,
            unit=_SIZE,
            tip="For example, minus the phase that the instrument "
            "gives on a pure resistor.",
        ),
    ),
    needs=tuple(IP_COLUMNS),
)
def ip_shift(work: Work, *, column: str, by: float) -> str:
    """Add the same number to all the phases or the chargeabilities, to
    remove a constant error of the instrument.
    """
    column, _ = _find(work, column)
    work.table[column] = work.table[column] + by
    middle = work.table.loc[work.use, column].median()
    return f"The middle {column} is now {middle:.3g}."
