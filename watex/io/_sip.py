from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import PathLike, SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..survey import ElectricalSurvey, SpectralSurvey
from ..utils.validation import find_columns
from ._ert import read_ert
from ._table import read_table

_TEXT = {".dat", ".wda"}


@with_docs(SHARED_DOCS)
def read_sip(
    data: SurveyLike | Sequence[PathLike] | Mapping[float, PathLike],
    *,
    topography: SurveyLike | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> SpectralSurvey:
    """Read a section measured at several frequencies.

    Parameters
    ----------
    data : str, list, mapping or DataFrame
        One of these:

        - a name with a star for files with one frequency each, such
          as ``"L22_F*.dat"``, or a list of these files. Res2dinv
          files with a phase hold their frequency;
        - a mapping such as ``{0.1: "a.dat", 1: "b.dat"}``, to give
          the frequencies (Hz) yourself;
        - one table with a column ``frequency``, and the columns that
          :func:`~watex.read_ert` reads.
    topography : str, path-like or DataFrame, optional
        A table with ``x`` and ``elevation`` (m).
    %(columns)s
    %(sheet)s

    Returns
    -------
    SpectralSurvey
        What WATex decided is listed in ``survey.log``.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> field = pd.DataFrame(
    ...     {
    ...         "frequency": [0.1, 1, 10],
    ...         "a": 0, "m": 10, "n": 20,
    ...         "resistance": [1.0, 0.99, 0.98],
    ...         "phase": [-5, -6, -5],
    ...     }
    ... )
    >>> wx.read_sip(field)
    SpectralSurvey(1 measurements, 3 frequencies from 0.1 to 10 Hz)
    """
    options = {
        "topography": topography,
        "columns": columns,
        "sheet": sheet,
    }
    if isinstance(data, (str, Path)):
        path = Path(data)
        if "*" in path.name:
            files = sorted(path.parent.glob(path.name))
            if not files:
                raise SurveyError(f"No file matches {str(data)!r}.")
            return _join(files, options)
        if path.suffix.lower() in _TEXT:
            raise SurveyError(
                f"{path.name!r} has one frequency. Give all the files "
                "of the line, for example with a star: 'L22_F*.dat'."
            )
        return _split(data, options)
    if isinstance(data, pd.DataFrame):
        return _split(data, options)
    if isinstance(data, Mapping):
        return SpectralSurvey(
            {
                float(f): read_ert(file, **options)
                for f, file in data.items()
            }
        )
    return _join(list(data), options)


def _join(files: list[PathLike], options: dict) -> SpectralSurvey:
    """Read files that hold their own frequency."""
    out: dict[float, ElectricalSurvey] = {}
    for file in files:
        survey = read_ert(file, **options)
        name = Path(file).name
        if survey.frequency is None:
            raise SurveyError(
                f"{name!r} does not hold its frequency. Give them "
                "with {0.1: 'first.dat', 1: 'second.dat'}."
            )
        if survey.frequency in out:
            raise SurveyError(
                f"{name!r} has the same frequency as another file, "
                f"{survey.frequency:g} Hz. Give the files of one line "
                "and one processing only."
            )
        out[survey.frequency] = survey
    return SpectralSurvey(out)


def _split(data: SurveyLike, options: dict) -> SpectralSurvey:
    """Read a table with all the frequencies."""
    frame, log = read_table(data, sheet=options["sheet"])
    found, renamed = find_columns(
        frame, ["frequency"], [], columns=options["columns"]
    )
    name = found["frequency"]
    columns = {
        key: value
        for key, value in (options["columns"] or {}).items()
        if name not in (key, value)
    }
    values = pd.to_numeric(frame[name], errors="coerce")
    if values.isna().any():
        row = int(np.flatnonzero(values.isna())[0])
        raise SurveyError(f"Row {row} has no frequency.")
    survey = SpectralSurvey(
        {
            float(f): read_ert(
                part.drop(columns=name).reset_index(drop=True),
                topography=options["topography"],
                columns=columns or None,
            )
            for f, part in frame.groupby(values)
        }
    )
    survey.log[:0] = log + renamed
    return survey
