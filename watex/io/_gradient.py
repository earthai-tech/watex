from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import PathLike, SurveyLike
from ..compat.sklearn import POSITIVE, StrOptions, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError, WatexWarning
from ..survey import gradient_factor
from ..utils.validation import check_series, match_columns
from ._table import read_table

_VOLT = {"V": 1.0, "mV": 1e-3}
_AMPERE = {"A": 1.0, "mA": 1e-3}
_OTHERS = (
    "chargeability",
    "potential",
    "voltage",
    "current",
    "easting",
    "northing",
    "longitude",
    "latitude",
)


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "ab": [*POSITIVE, None],
        "mn": [*POSITIVE, None],
        "voltage_unit": [StrOptions(_VOLT)],
        "current_unit": [StrOptions(_AMPERE)],
    }
)
def read_gradient(
    data: SurveyLike | Sequence[PathLike],
    *,
    ab: float | None = None,
    mn: float | None = None,
    voltage_unit: str = "mV",
    current_unit: str = "A",
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read a map measured with the rectangle gradient array.

    A and B stay at their places, and M and N move on parallel lines.
    The file has one row for each station of each line.

    Parameters
    ----------
    %(data_survey)s
        It needs the columns ``line`` and ``station``, and either
        ``resistivity`` or ``voltage`` and ``current``. French names
        such as ``Profils`` and usual ones such as ``Vp``, ``I``,
        ``Chg`` and ``ResCalc`` are found too. With a Syscal, give
        the list of its files (``.bin``), one for each line.
    ab, mn : float, optional
        Distances AB and MN (m). With both, the resistivity is
        computed again from the voltage and the current. Lines and
        stations must then be distances from the middle of AB.
    voltage_unit : {"mV", "V"}, default="mV"
        Unit of the voltage.
    current_unit : {"A", "mA"}, default="A"
        Unit of the current.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``line``, ``station`` (m) and ``resistivity`` (ohm.m), then
        the columns found among ``chargeability``, ``potential``,
        ``voltage``, ``current`` and the coordinates. What WATex
        decided is listed in ``frame.attrs["log"]``.

    Warns
    -----
    WatexWarning
        If a station has several different readings. The first one is
        kept.

    See Also
    --------
    read_profiles : Give each line to ``ResistivityProfiling``.
    watex.plot_map : Draw the map, with ``surface=True``.
    watex.survey.gradient_factor : The geometric factor.

    Examples
    --------
    >>> import pandas as pd
    >>> from watex.io import read_gradient
    >>> field = pd.DataFrame(
    ...     {
    ...         "Profils": [0, 0, 100],
    ...         "Stations": [-10, 10, 10],
    ...         "Vp": [12.0, -8.0, 9.5],
    ...         "I": [0.5, 0.5, 0.5],
    ...     }
    ... )
    >>> survey = read_gradient(field, ab=2000, mn=20)
    >>> survey["resistivity"].round().tolist()
    [3768.0, 2512.0, 3028.0]
    """
    table, log = _read_files(data, sheet)
    frame, renamed = match_columns(
        table,
        ["line", "station"],
        ["resistivity", *_OTHERS],
        columns=columns,
    )
    if {"potential", "voltage"} <= set(frame) and frame[
        "potential"
    ].equals(frame["voltage"]):
        # One column, that both names fit.
        frame = frame.drop(columns="potential")
        renamed = [r for r in renamed if "'potential'" not in r]
    log += renamed
    if (ab is None) != (mn is None):
        raise SurveyError("Give `ab` and `mn` together, or neither.")
    same = frame.duplicated()
    if same.any():
        frame = frame[~same]
        log.append(f"{same.sum()} row(s) written twice were removed.")
    frame = _keep_first(frame.reset_index(drop=True), log)
    out = pd.DataFrame(
        {
            "line": frame["line"],
            "station": check_series(frame["station"], "station"),
        }
    )
    if ab is not None:
        out["resistivity"] = _compute(
            frame,
            ab,
            mn,
            _VOLT[voltage_unit] / _AMPERE[current_unit],
            log,
        )
    elif "resistivity" in frame:
        out["resistivity"] = check_series(
            frame["resistivity"], "resistivity", positive=True
        )
    else:
        raise SurveyError(
            "Column 'resistivity' not found. Give `ab` and `mn` to "
            "compute it from the voltage and the current. Columns "
            f"are: {', '.join(map(str, table.columns))}."
        )
    for name in _OTHERS:
        if name in frame:
            out[name] = pd.to_numeric(frame[name], errors="coerce")
    out.attrs["log"] = log
    return out


def _read_files(
    data: SurveyLike | Sequence[PathLike], sheet: str | int | None
) -> tuple[pd.DataFrame, list[str]]:
    if not isinstance(data, (list, tuple)):
        return read_table(data, sheet=sheet, wanted="map")
    if not data:
        raise SurveyError("The list of files is empty.")
    tables, log = [], []
    for path in data:
        table, notes = read_table(path, sheet=sheet, wanted="map")
        tables.append(table)
        log += [f"{Path(path).name}: {note}" for note in notes]
    return pd.concat(tables, ignore_index=True), log


def _keep_first(frame: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    again = frame.duplicated(["line", "station"])
    if not again.any():
        return frame
    some = [
        f"{line}, {station}"
        for line, station in frame.loc[
            again, ["line", "station"]
        ].to_numpy()[:3]
    ]
    text = (
        f"{again.sum()} station(s) have several different readings, "
        "and the first one was kept. Line and station: "
        f"{'; '.join(some)}{'...' if again.sum() > 3 else ''}."
    )
    log.append(text)
    warnings.warn(text, WatexWarning, stacklevel=4)
    return frame[~again].reset_index(drop=True)


def _compute(
    frame: pd.DataFrame,
    ab: float,
    mn: float,
    unit: float,
    log: list[str],
) -> np.ndarray:
    for name in ("voltage", "current"):
        if name not in frame:
            raise SurveyError(
                f"`ab` and `mn` are given, but the column {name!r} "
                "was not found. Name it with "
                f"columns={{'your column': {name!r}}}."
            )
    voltage = check_series(frame["voltage"], "voltage")
    negative = int((voltage < 0).sum())
    if negative:
        log.append(
            f"{negative} voltage(s) are negative. Their size was "
            "used, as if M and N were exchanged."
        )
    line = check_series(frame["line"], "line")
    factor = gradient_factor(
        check_series(frame["station"], "station"),
        line,
        ab=ab,
        mn=mn,
    )
    current = check_series(frame["current"], "current", positive=True)
    out = factor * np.abs(voltage) * unit / current
    if "resistivity" in frame:
        given = check_series(
            frame["resistivity"], "resistivity", positive=True
        )
        change = float(np.median(out / given))
        log.append(
            "The resistivity was computed again. It is "
            f"{change:.3g} times the one of the file, in the median."
        )
    if _voltage_ignores(factor, line, np.abs(voltage) / current):
        log.append(
            "The voltage does not grow towards the ends of the lines "
            f"as AB = {ab:g} m needs, so the resistivity falls there. "
            "This can be the ground, or a real AB that is longer. "
            "Check `ab` before you trust a low at the ends."
        )
    return check_series(out, "resistivity", positive=True)


def _voltage_ignores(
    factor: np.ndarray, line: np.ndarray, voltage: np.ndarray
) -> bool:
    """Say if the voltage does not follow the geometric factor.

    Over an even ground, the logarithm of the voltage changes along a
    line as that of 1 / factor, with a slope of 1. With an AB that is
    too short, the slope is lower on most of the lines.
    """
    slopes = []
    with np.errstate(divide="ignore"):
        x, y = -np.log(factor), np.log(voltage)
    for name in np.unique(line):
        here = (line == name) & np.isfinite(y)
        # A line where the factor changes by less than 30 percent
        # says nothing.
        if here.sum() < 10 or np.ptp(x[here]) < np.log(1.3):
            continue
        a, b = x[here] - x[here].mean(), y[here] - y[here].mean()
        slopes.append((a @ b) / (a @ a))
    if len(slopes) < 5:
        return False
    error = np.std(slopes, ddof=1) / np.sqrt(len(slopes))
    return bool(np.mean(slopes) + 2 * error < 0.6)
